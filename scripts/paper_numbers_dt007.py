#!/usr/bin/env python3
r"""The paper's numbers for DT-007's evidence reads (ICLR 2027 discussion revision): do the heads that carry the student's chapter
decision attend to the evidence a human coder marks for each code, and does the decision depend on it? Two corpora with
human-annotated evidence: CodiEsp-X (the Spanish case reports of DT-006, read zero-shot; the 250 official test documents) and MDACE
(MIMIC-III discharge summaries with coder-annotated ICD-10-CM evidence, rendered in the students' training format; the students' own
domain). Called by paper_numbers.main() after paper_numbers_dt006; never run on its own.

Macro families: \NEa... the attention reads (B2 on CodiEsp-X, E-B2 on MDACE; Stage B on conf / b1 and its post-hoc decomposition;
the per-head read), \NEd... the deletion test (D1 on CodiEsp-X, E-D1 on MDACE), \NEs... Stage A (evidence quoted in the students' own
generations), \NEm... the MDACE data card. Tables: tab_evattn.tex (the attention contrasts), tab_evattn_levels.tex (the per-arm
levels behind them), tab_evdel.tex and tab_evdel_levels.tex (the deletion test: contrasts, levels).

What is in the paper (the author's decision 2026-11-03): EVERY DT-007 read, the positive and the not-detected ones; the main text
carries the two positive attention reads and one sentence on the deletion test. Two kinds of check:
  - the guard: the two attention primaries (B2, E-B2) must be POSITIVE by their frozen readers (detected, with the teacher's
    validity met), or the run fails;
  - wording checks: the prose that describes every other read is fixed text, so each frozen decision must equal that wording, or
    the run fails rather than print numbers beside a sentence they contradict. Stage B: the primary's interval lies below zero.
    D1: detected, not meaningful. E-D1: not detected. Stage A: not detected on either batch. The teacher's validity is met in
    every read.
Completeness checks, outcome-independent: every three-seed contrast carries seeds 0, 1, 2; every reported contrast has a non-empty
support and finite statistics; every arm whose level is reported is present; every arm read every input of its batch; every arm
read the same number of deletion events, all of them `ok`; the decision blocks equal the contrasts they summarise.

No statistic is re-implemented: every value is read from the frozen readers' JSON (each pre-registered in PLAN/DT-007-EXPLAIN.md
before its outputs existed). Statistic: per document the mean over its evidenced events; seed-paired contrasts average the
per-document differences over the three seed pairs (codiesp_transfer_read.mean_contrast); the mean over documents with a 10,000-draw
percentile bootstrap over documents (seed 0), the median, the exact two-sided sign test; levels are each arm's mean over its
evaluable documents. Lift = within-note share of the gold windows (the loss's 32-word note buckets that overlap the code's
evidence) over their token share (1 = attention in proportion to length); absolute share = the gold windows' share of all the
pool's attention; both in the W = 8 trace tokens before each chapter letter (the P1 window). Deletion: d_v = (m_ident - m_v) /
max(|m_ident|, 1 nat) for the evidence (v = ev) or a matched control run (v = ct), Delta = d_ev - d_ct at the code's P1 event.

Sources (under artifacts/DT-007/ unless noted):
  B2_RESULT_test250.json, B2_PERHEAD_test250.json            CodiEsp-X test250: own-heads attention (B2), the per-head read
  B_RESULT_{conf,b1}.json, B_POSTHOC_{conf,b1}.json          Stage B: the supervised pool on conf / b1, the post-hoc shares
  D1_RESULT_test250.json                                     CodiEsp-X test250: the deletion test (D1)
  E/E_RESULT_mdace.json                                      MDACE: E-B2 (`b2`) and E-D1 (`d1`)
  A_RESULT_{conf,test250}.json                               Stage A: evidence quoted in the students' own generations
  E/teacher/GEN-mdace/PACK_SUMMARY.json                      the teacher's MDACE traces (counts)
  data/mimic3/mdace/k/BUILD.json                             the MDACE data card (counts only; no per-note data is read)
  data/codiesp/screen/test250/manifest.jsonl                 the CodiEsp-X batch size
"""
from __future__ import annotations

import math
from pathlib import Path

SEEDS = (0, 1, 2)
FAMS = (("Mistill", "Qwen3-4B__mech__s{}", r"\mistill{} (bf16)"),
        ("CotKd", "Qwen3-4B__vanilla_bf16__s{}", r"\vanillakd{} (bf16)"),
        ("RandHeads", "Qwen3-4B__mech_randheads_pool0_l0.3__s{}", r"\randheads{}"),
        ("MistillFp", "Qwen3-4B__mech_fp32_l0.01__s{}", r"\mistill{} (fp32, $\lambda$ 0.01)"),
        ("CotKdFp", "Qwen3-4B__vanilla__s{}", r"\vanillakd{} (fp32)"))
ONES = (("NoWin", "Qwen3-4B__mech_nowindow_t1__s0", r"\mistill{} without the window term (one seed)"),
        ("Base", "base-Qwen3-4B", r"untrained \qwenfour{}"))
TEACHER = "teacher"
GROUPS = (("Mc", "bf16_mistill_minus_cotkd", "bf16 MISTILL - bf16 CoT-KD (three seed pairs)"),
          ("Mr", "mistill_minus_randheads", "bf16 MISTILL - matched-selection RandHeads (three seed pairs)"),
          ("Mf", "fp32_mistill_minus_cotkd", "fp32 MISTILL (lambda 0.01) - fp32 CoT-KD (three seed pairs)"))
NOWIN = (("Mw", "mistill_s0_minus_nowindow_s0", "MISTILL s0 - no-window MISTILL s0 (one pair)"),
         ("Mwt", "mistill_3seeds_minus_nowindow", "MISTILL (three seeds) - no-window MISTILL s0 (unpaired)"))
# token, reader cell, decimals (contrast, level), what
ATT = (("Lift", "own|window|L_gwin", 2, 2, "own chapter-decision heads, P1 window, within-note lift of the gold windows"),
       ("Abs", "own|window|a_gwin", 4, 3, "own chapter-decision heads, P1 window, share of all attention on the gold windows"),
       ("Note", "own|window|s_note", 3, 3, "own chapter-decision heads, P1 window, share of all attention on the note"),
       ("Pc", "own|P2C|L_gwin", 2, 2, "own heads at the contrastive (P2C) events, within-note lift of the gold windows"),
       ("Sup", "sup|window|L_gwin", 2, 2, "the supervised pool, P1 window, within-note lift of the gold windows"),
       ("SupNote", "sup|window|s_note", 3, 3, "the supervised pool, P1 window, share of all attention on the note"),
       ("SupAbs", "sup|window|a_gwin", 4, 3, "the supervised pool, P1 window, share of all attention on the gold windows"),
       ("Rand", "random|window|L_gwin", 2, 2, "a fixed random 40-head pool, P1 window, within-note lift of the gold windows"))
ATT_MD = (("Cxh", "own_cx|window|L_gwin", 2, 2, "the CodiEsp-ranked own heads (B2's), P1 window, within-note lift of the gold windows"),
          ("CxhAbs", "own_cx|window|a_gwin", 4, 3, "the CodiEsp-ranked own heads (B2's), P1 window, share of all attention on the gold windows"))
TEACH = (("Lift", "teacher|window|L_gwin", 2), ("Abs", "teacher|window|a_gwin", 3), ("Note", "teacher|window|s_note", 3))
DEL = (("Delta", "P1|delta", "Delta at the chapter decision (evidence drop minus control drop, share of the clean margin)"),
       ("Dev", "P1|d_evidence", "the evidence drop alone at the chapter decision"),
       ("Mediated", "P1|mediated", "Delta minus Delta with the own P1 heads ablated at the window and the decision (descriptive)"),
       ("Abl", "P1|delta_abl", "Delta with the own P1 heads ablated at the window and the decision (teacher: its prose-time set)"),
       ("PcDelta", "P2C|delta", "Delta at the contrastive (P2C) events"))
ROOMS = (("Quote", "q", "a gold code the answer emits has its evidence quoted in the reasoning"),
         ("QuotePara", "qp", "the evidence quoted or paraphrased"),
         ("Trace", "t", "an emitted code is named in the reasoning (traceability)"))
SPW = ("Zero", "One", "Two")


def finite(*v):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


def run(pn, A: Path, out: Path, T: dict, F: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, jload, head_tex = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.jload, pn.head_tex
    sec = "App. EV (DT-007): evidence attention on the students' own decision heads and the deletion test (CodiEsp-X, MDACE); artifacts/DT-007/"
    E7 = A / "DT-007"
    DATA = A.parent / "data"

    def need(j, what):
        if j is None:
            raise RuntimeError(f"EV: {what} absent or unreadable")
        return j

    def check(tag, c, three=True):
        """outcome-independent completeness of one reported contrast; never looks at a sign."""
        if not c or not c.get("n_inputs"):
            raise RuntimeError(f"EV {tag}: the contrast is absent or has an empty support")
        ci = c.get("ci95") or [None, None]
        if not finite(c.get("mean"), c.get("median"), *ci):
            raise RuntimeError(f"EV {tag}: a non-finite statistic (mean {c.get('mean')}, median {c.get('median')}, ci95 {ci})")
        if three and c.get("seeds") != list(SEEDS):
            raise RuntimeError(f"EV {tag}: seed pairs {c.get('seeds')}, expected all three {list(SEEDS)}")

    def contrast(P, c, what, src, d):
        s = c.get("sign", {}) or {}
        R.add(P + ("Mean",), c["mean"], fsgn(c["mean"], d), stat=f"{what}: mean over documents of the per-document difference", src=src, section=sec)
        R.add(P + ("Lo",), c["ci95"][0], fsgn(c["ci95"][0], d), stat="95 % percentile bootstrap over documents (10,000 draws, seed 0), low", src=src, section=sec)
        R.add(P + ("Hi",), c["ci95"][1], fsgn(c["ci95"][1], d), stat="the same, high", src=src, section=sec)
        R.add(P + ("Median",), c["median"], fsgn(c["median"], d), stat="median over documents of the per-document difference", src=src, section=sec)
        R.add(P + ("Above",), s.get("pos"), fint(s["pos"]) if s.get("pos") is not None else None, stat="documents with a positive difference", src=src, section=sec)
        R.add(P + ("Below",), s.get("neg"), fint(s["neg"]) if s.get("neg") is not None else None, stat="documents with a negative difference", src=src, section=sec)
        R.add(P + ("N",), c["n_inputs"], fint(c["n_inputs"]), stat="documents on the common support (evaluable in every arm used)", src=src, section=sec)
        R.add(P + ("SignP",), s.get("p_two_sided"), fp(s.get("p_two_sided")) if s.get("p_two_sided") is not None else None,
              stat="exact two-sided sign test (zeros dropped)", src=src, section=sec)

    def level_one(P, lv, what, src, d):
        if not lv or not lv.get("n_inputs") or not finite(lv.get("mean")):
            raise RuntimeError(f"EV {'.'.join(P)}: the level is absent or empty")
        R.add(P, lv["mean"], fnum(lv["mean"], d), stat=f"{what}: mean over the arm's {lv['n_inputs']} evaluable documents", src=src, section=sec)

    def level_fam(P, vals, what, src, d):
        """three seeds: Lo / Hi / Range (one value when both ends round alike) / Avg (the mean of the three seed means)."""
        if len(vals) != 3 or not all(finite(v) for v in vals):
            raise RuntimeError(f"EV {'.'.join(P)}: expected three finite seed levels, got {vals}")
        lo, hi = fnum(min(vals), d), fnum(max(vals), d)
        R.add(P + ("Lo",), min(vals), lo, stat=f"{what}: lowest of the three seeds' means over documents", src=src, section=sec)
        R.add(P + ("Hi",), max(vals), hi, stat=f"{what}: highest of the three seeds' means over documents", src=src, section=sec)
        R.add(P + ("Range",), min(vals), lo if lo == hi else f"{lo}--{hi}", stat=f"{what}: the seed means as a range", src=src, section=sec)
        avg = sum(vals) / 3
        R.add(P + ("Avg",), avg, fnum(avg, d), stat=f"{what}: the mean of the three seeds' means over documents", src=src, section=sec)

    def levels_block(P, lvs, cell, what, src, d, with_teacher=False):
        L = lvs.get(cell) or {}
        for tok, pat, _ in FAMS:
            level_fam(P + (tok,), [(L.get(pat.format(s)) or {}).get("mean") for s in SEEDS], f"{what}, {tok}", src, d)
        for tok, name, _ in ONES:
            level_one(P + (tok,), L.get(name), f"{what}, {tok}", src, d)
        if with_teacher:
            level_one(P + ("Teacher",), L.get(TEACHER), f"{what}, the teacher", src, d)

    def nman(p):
        return sum(1 for l in p.read_text().splitlines() if l.strip()) if p.exists() else None

    # ------------------------------------------------------------------ data: batch sizes and the MDACE data card (counts only)
    n_cx = nman(DATA / "codiesp/screen/test250/manifest.jsonl")
    R.add(("Ea", "Cx", "Docs"), n_cx, fint(n_cx) if n_cx is not None else None, stat="CodiEsp test documents (the official test split)",
          src="data/codiesp/screen/test250/manifest.jsonl", section=sec)
    card = need(jload(DATA / "mimic3/mdace/k/BUILD.json"), "data/mimic3/mdace/k/BUILD.json")
    cnt, gpi, words = card.get("counts", {}), card.get("gold_per_input", {}), card.get("note_words", {})
    for tok, v, what in (("Charts", cnt.get("charts"), "MDACE Inpatient ICD-10 v1.0 charts"),
                         ("Inputs", card.get("eligible"), "charts with at least one gold code (the inputs)"),
                         ("NoGold", cnt.get("no_gold"), "charts with no gold code (not inputs)"),
                         ("Gold", cnt.get("codes_gold"), "gold codes (ICD-10-CM codes with a kept evidence span, in the students' inventory)"),
                         ("GoldMedian", gpi.get("median"), "gold codes per input, median"),
                         ("GoldMin", gpi.get("min"), "gold codes per input, minimum"),
                         ("GoldMax", gpi.get("max"), "gold codes per input, maximum"),
                         ("Spans", cnt.get("spans_cm"), "ICD-10-CM evidence spans in the inputs' discharge summaries"),
                         ("SpansKept", cnt.get("spans_kept"), "spans kept (inside the cut text, code in the inventory)"),
                         ("SpansCut", cnt.get("spans_dropped_dx_cut"), "spans after the training cut at 'discharge diagnosis'"),
                         ("SpansOut", cnt.get("spans_out_of_inventory"), "spans whose code is not in the students' inventory"),
                         ("WordsMedian", words.get("median"), "note words, median"),
                         ("WordsPten", words.get("p10"), "note words, 10th percentile"),
                         ("WordsPninety", words.get("p90"), "note words, 90th percentile")):
        if not isinstance(v, int):
            raise RuntimeError(f"EV data card: {tok} is {v!r}")
        R.add(("Em", tok), v, fint(v), stat=what, src="data/mimic3/mdace/k/BUILD.json (mdace_build.py)", section=sec)
    pack = need(jload(E7 / "E" / "teacher" / "GEN-mdace" / "PACK_SUMMARY.json"), "E/teacher/GEN-mdace/PACK_SUMMARY.json")
    if not (pack.get("packed") == pack.get("manifest") == pack.get("think_closed") == pack.get("answer_valid") == card["eligible"]):
        raise RuntimeError(f"EV: the teacher's MDACE traces are incomplete ({pack})")
    R.add(("Em", "Traces"), pack["answer_valid"], fint(pack["answer_valid"]), stat="the teacher's MDACE traces: closed and valid",
          src="DT-007/E/teacher/GEN-mdace/PACK_SUMMARY.json", section=sec)
    R.add(("Em", "TeacherMicroF"), pack["teacher_micro_f1_vs_mdace_gold"], fnum(pack["teacher_micro_f1_vs_mdace_gold"], 3),
          stat="the teacher's micro-F1 against the MDACE gold (descriptive: the gold is the evidenced in-inventory codes)",
          src="DT-007/E/teacher/GEN-mdace/PACK_SUMMARY.json", section=sec)

    # ------------------------------------------------------------------ the attention reads: B2 (CodiEsp-X) and E-B2 (MDACE)
    b2 = need(jload(E7 / "B2_RESULT_test250.json"), "B2_RESULT_test250.json")
    ee = need(jload(E7 / "E" / "E_RESULT_mdace.json"), "E/E_RESULT_mdace.json")
    attn = (("Cx", b2, b2.get("decision", {}), n_cx, "DT-007/B2_RESULT_test250.json (evidence_heads_b2_read.py)", ATT),
            ("Md", ee.get("b2", {}), ee.get("decision", {}).get("E-B2", {}), card["eligible"], "DT-007/E/E_RESULT_mdace.json b2 (mdace_read.py)", ATT + ATT_MD))
    for C, blk, dec, nin, src, cells in attn:
        # the guard: the main text states these two reads as POSITIVE
        if not (dec.get("positive") is True and dec.get("detected") is True and dec.get("teacher_valid") is True):
            raise RuntimeError(f"EV {C}: the attention primary is not POSITIVE ({dec.get('label')}) -- the main text states it as positive")
        val = blk.get("validity", {}).get("teacher_window_L_gwin") or {}
        if not (val.get("n_inputs") and val["ci95"][0] > 1.0):
            raise RuntimeError(f"EV {C}: the teacher's validity is not met ({val})")
        bad = [a for a, n in (blk.get("inputs") or {}).items() if n != nin]
        if bad or len(blk.get("inputs") or {}) != 18:
            raise RuntimeError(f"EV {C}: arms with an incomplete batch {bad} (or not 18 arms: {len(blk.get('inputs') or {})})")
        P = ("Ea", C)
        R.add(P + ("Teach",), val["mean"], fnum(val["mean"], 2), stat="validity: the teacher's prose-time heads, P1 window, lift, mean over documents", src=src, section=sec)
        R.add(P + ("TeachLo",), val["ci95"][0], fnum(val["ci95"][0], 2), stat="the same, 95 % bootstrap low", src=src, section=sec)
        R.add(P + ("TeachHi",), val["ci95"][1], fnum(val["ci95"][1], 2), stat="the same, high", src=src, section=sec)
        R.add(P + ("TeachN",), val["n_inputs"], fint(val["n_inputs"]), stat="the same, documents", src=src, section=sec)
        for tok, cell, d_c, d_l, what in cells:
            cs = blk.get("contrasts", {}).get(cell) or {}
            for g, key, gw in GROUPS:
                check(f"{C} {tok} {g}", cs.get(key))
                contrast(P + (tok, g), cs[key], f"{what}; {gw}", src, d_c)
            nw = blk.get("nowindow", {}).get(cell) or {}
            for g, key, gw in NOWIN:
                check(f"{C} {tok} {g}", nw.get(key), three=False)
                contrast(P + (tok, g), nw[key], f"{what}; {gw}", src, d_c)
            levels_block(P + (tok, "Lvl"), blk.get("levels", {}), cell, what, src, d_l)
        for tok, cell, d in TEACH:
            level_one(P + ("Lvl", "Teacher", tok), (blk.get("levels", {}).get(cell) or {}).get(TEACHER), f"the teacher's prose-time heads, {cell}", src, d)
        pc = blk["contrasts"]["own|window|L_gwin"]["bf16_mistill_minus_cotkd"]
        if not (abs(pc["mean"] - dec["mean"]) < 1e-12 and pc["ci95"] == dec["ci95"]):
            raise RuntimeError(f"EV {C}: the decision block differs from the primary contrast it summarises")
        LOG(f"EV {C}: own-heads lift MISTILL - CoT-KD {pc['mean']:+.3f} {pc['ci95']} ({dec.get('label')})")

    # ------------------------------------------------------------------ Stage B (conf, b1): the supervised pool, and the post-hoc shares
    for C, fb, fpost in (("Conf", "B_RESULT_conf.json", "B_POSTHOC_conf.json"), ("Bone", "B_RESULT_b1.json", "B_POSTHOC_b1.json")):
        jb, jp = need(jload(E7 / fb), fb), need(jload(E7 / fpost), fpost)
        src, srcp = f"DT-007/{fb} (evidence_heads_read.py)", f"DT-007/{fpost} (evidence_heads_posthoc.py; registered after the read, descriptive)"
        dec, val = jb.get("decision", {}), jb.get("validity", {}).get("teacher_window_L_gwin") or {}
        if not (dec.get("teacher_valid") is True and val.get("n_inputs") and val["ci95"][0] > 1.0):
            raise RuntimeError(f"EV B {C}: the teacher's validity is not met")
        if dec.get("detected") is not False or not dec["ci95"][1] < 0:      # the wording: 'the interval lies below zero'
            raise RuntimeError(f"EV B {C}: the supervised-pool primary is not 'not detected, interval below zero' ({dec})")
        P = ("Eb", C)
        R.add(P + ("Teach",), val["mean"], fnum(val["mean"], 2), stat="validity: the teacher's prose-time heads, P1 window, lift", src=src, section=sec)
        R.add(P + ("TeachN",), val["n_inputs"], fint(val["n_inputs"]), stat="the same, documents", src=src, section=sec)
        for tok, cell, d_c, d_l in (("Sup", "sup|window|L_gwin", 2, 2), ("SupNote", "sup|window|s_note", 3, 3), ("Lift", "own|window|L_gwin", 2, 2)):
            c = (jb.get("contrasts", {}).get(cell) or {}).get("bf16_mistill_minus_cotkd")
            check(f"B {C} {tok}", c)
            contrast(P + (tok, "Mc"), c, f"Stage B, {cell}; bf16 MISTILL - bf16 CoT-KD", src, d_c)
            L = jb.get("levels", {}).get(cell) or {}
            for ftok, pat, _ in FAMS[:2]:
                level_fam(P + (tok, "Lvl", ftok), [(L.get(pat.format(s)) or {}).get("mean") for s in SEEDS], f"Stage B {cell}, {ftok}", src, d_l)
        c = (jb.get("nowindow", {}).get("sup|window|L_gwin") or {}).get("mistill_s0_minus_nowindow_s0")
        check(f"B {C} Sup Mw", c, three=False)
        contrast(P + ("Sup", "Mw"), c, "Stage B, the supervised pool's lift; MISTILL s0 - no-window s0", src, 2)
        for tok, cell in (("SupAbs", "sup|window|a_gwin"), ("Abs", "own|window|a_gwin")):
            c = (jp.get("contrasts", {}).get(cell) or {}).get("bf16_mistill_minus_cotkd")
            check(f"B {C} {tok}", c)
            contrast(P + (tok, "Mc"), c, f"Stage B post-hoc, {cell}; bf16 MISTILL - bf16 CoT-KD", srcp, 4)
        L = jp.get("levels", {}).get("sup|window|a_gwin") or {}                 # the post-hoc reader stores each arm's mean as a float
        for ftok, pat, _ in FAMS[:2]:
            level_fam(P + ("SupAbs", "Lvl", ftok), [L.get(pat.format(s)) for s in SEEDS], f"Stage B post-hoc sup a_gwin, {ftok}", srcp, 4)
        t = (jp.get("levels", {}).get("teacher|window|a_gwin") or {}).get(TEACHER)
        if not finite(t):
            raise RuntimeError(f"EV B {C}: the teacher's post-hoc a_gwin is {t!r}")
        R.add(P + ("Abs", "Lvl", "Teacher"), t, fnum(t, 3), stat="Stage B post-hoc, the teacher's prose-time heads, share of all attention on the gold windows", src=srcp, section=sec)

    # ------------------------------------------------------------------ the per-head read (CodiEsp-X test250, descriptive)
    ph = need(jload(E7 / "B2_PERHEAD_test250.json"), "B2_PERHEAD_test250.json")
    s, src = ph.get("summary", {}), "DT-007/B2_PERHEAD_test250.json (perhead_read.py)"
    for tok, key, what in (("Read", "n_focus_read", "heads read (the shared own chapter heads plus the supervised pool)"),
                           ("Shared", "n_shared", "own chapter heads shared by every MISTILL and CoT-KD seed"),
                           ("Up", "up", "heads more evidence-specific in MISTILL (point estimate)"), ("Down", "down", "heads less specific"),
                           ("UpCi", "up_ci", "heads more specific with the interval above zero"), ("DownCi", "down_ci", "heads less specific with the interval below zero")):
        if not isinstance(s.get(key), int):
            raise RuntimeError(f"EV per-head: {key} is {s.get(key)!r}")
        R.add(("Ea", "Ph", tok), s[key], fint(s[key]), stat=what, src=src, section=sec)
    if s["up"] + s["down"] != s["n_focus_read"]:
        raise RuntimeError("EV per-head: up + down differs from the heads read")
    for tok, key, what in (("Unweighted", "unweighted_mean", "mean per-head lift difference, unweighted"),
                           ("Wsup", "wavg_sup", "mean per-head lift difference, weighted as the supervised pool"),
                           ("Wmistill", "wavg_own_mistill", "weighted as MISTILL's own ranking"), ("Wcotkd", "wavg_own_cotkd", "weighted as CoT-KD's own ranking")):
        R.add(("Ea", "Ph", tok), s[key], fsgn(s[key], 3), stat=what, src=src, section=sec)
    top, h = max(ph["heads"].items(), key=lambda kv: kv[1]["w_sup"])
    R.add(("Ea", "Ph", "TopHead"), top, head_tex(top), stat="the supervised pool's heaviest head", src=src, section=sec)
    R.add(("Ea", "Ph", "TopW"), h["w_sup"], fnum(h["w_sup"], 2), stat="its weight in the supervised pool", src=src, section=sec)
    R.add(("Ea", "Ph", "TopDelta"), h["mistill_minus_cotkd"]["mean"], fsgn(h["mistill_minus_cotkd"]["mean"], 3), stat="its own lift difference, MISTILL - CoT-KD", src=src, section=sec)

    # ------------------------------------------------------------------ the deletion test: D1 (CodiEsp-X) and E-D1 (MDACE)
    d1 = need(jload(E7 / "D1_RESULT_test250.json"), "D1_RESULT_test250.json")
    thr = d1.get("thresholds", {}).get("meaningful", {})
    if not (finite(thr.get("min_mean")) and thr.get("every_seed_pair_median_positive") is True):
        raise RuntimeError(f"EV D: the thresholds file is incomplete ({thr})")
    if ee.get("d1", {}).get("thresholds", {}).get("meaningful") != thr:
        raise RuntimeError("EV D: E-D1 was read under different thresholds from D1's")
    R.add(("Ed", "ThrMin"), thr["min_mean"], fsgn(thr["min_mean"], 2), stat="the author's meaningful bar (fixed before any D1 output)", src="DT-007/D1/THRESHOLDS.json", section=sec)
    dels = (("Cx", d1, d1.get("decision", {}), "detected, not meaningful", "DT-007/D1_RESULT_test250.json (evidence_delete_read.py)"),
            ("Md", ee.get("d1", {}), ee.get("decision", {}).get("E-D1", {}), "not detected", "DT-007/E/E_RESULT_mdace.json d1 (mdace_read.py)"))
    for C, blk, dec, wording, src in dels:
        if dec.get("teacher_valid") is not True or dec.get("label") != wording:
            raise RuntimeError(f"EV D {C}: the decision is '{dec.get('label')}' (teacher valid {dec.get('teacher_valid')}), the paper says '{wording}'")
        st = blk.get("event_status", {})
        ok = {a: v.get("ok") for a, v in st.items()}
        if len(ok) != 18 or len(set(ok.values())) != 1 or any(set(v) != {"ok"} for v in st.values()):
            raise RuntimeError(f"EV D {C}: the arms did not read the same events, all ok ({st})")
        P = ("Ed", C)
        R.add(P + ("Events",), next(iter(ok.values())), fint(next(iter(ok.values()))), stat="deletion events read per arm (all ok)", src=src, section=sec)
        val = blk.get("validity", {}).get("teacher_P1_delta") or {}
        R.add(P + ("Teach",), val["mean"], fsgn(val["mean"], 3), stat="validity: the teacher's Delta at P1", src=src, section=sec)
        R.add(P + ("TeachLo",), val["ci95"][0], fsgn(val["ci95"][0], 3), stat="the same, low", src=src, section=sec)
        R.add(P + ("TeachHi",), val["ci95"][1], fsgn(val["ci95"][1], 3), stat="the same, high", src=src, section=sec)
        R.add(P + ("TeachN",), val["n_inputs"], fint(val["n_inputs"]), stat="the same, documents", src=src, section=sec)
        for tok, cell, what in DEL:
            cs = blk.get("contrasts", {}).get(cell) or {}
            for g, key, gw in GROUPS:
                check(f"D {C} {tok} {g}", cs.get(key))
                contrast(P + (tok, g), cs[key], f"{what}; {gw}", src, 3)
            nw = (blk.get("nowindow", {}).get(cell) or {}).get("mistill_s0_minus_nowindow_s0")
            check(f"D {C} {tok} Mw", nw, three=False)
            contrast(P + (tok, "Mw"), nw, f"{what}; MISTILL s0 - no-window s0", src, 3)
            levels_block(P + (tok, "Lvl"), blk.get("levels", {}), cell, what, src, 3, with_teacher=True)
        pc = blk["contrasts"]["P1|delta"]["bf16_mistill_minus_cotkd"]
        if not (abs(pc["mean"] - dec["mean"]) < 1e-12 and pc["ci95"] == dec["ci95"]):
            raise RuntimeError(f"EV D {C}: the decision block differs from the primary contrast it summarises")
        for i, w in enumerate(SPW):
            v = (dec.get("per_seed_pair_median") or {}).get(str(i))
            if not finite(v):
                raise RuntimeError(f"EV D {C}: seed pair {i}'s median is {v!r}")
            R.add(P + ("Delta", "Mc", "Pair", w), v, fsgn(v, 3), stat=f"the primary's per-document median within seed pair {i}", src=src, section=sec)
        LOG(f"EV D {C}: Delta MISTILL - CoT-KD {pc['mean']:+.4f} {pc['ci95']} ({dec.get('label')})")

    # ------------------------------------------------------------------ Stage A: evidence quoted in the students' own generations
    for C, fa in (("Conf", "A_RESULT_conf.json"), ("Test", "A_RESULT_test250.json")):
        ja, src = need(jload(E7 / fa), fa), f"DT-007/{fa} (a_read.py)"
        # a_read.py refuses to write any output when its self-check fails; the passed check is recorded as this sentence
        if ja.get("self_check") != "every arm's pooled counts equal the frozen reader's" or ja.get("missing"):
            raise RuntimeError(f"EV A {C}: the reader's self-check is not recorded as passed, or arms are missing ({ja.get('self_check')}; {ja.get('missing')})")
        for tok, room, what in ROOMS:
            c = (ja.get("contrasts", {}).get("bf16_mistill_minus_cotkd") or {}).get(room)
            check(f"A {C} {tok}", c)
            if c.get("detected") is not False:
                raise RuntimeError(f"EV A {C} {tok}: detected -- the paper says no difference was detected")
            contrast(("Es", C, tok, "Mc"), c, f"Stage A, {what}; bf16 MISTILL - bf16 CoT-KD", src, 3)
        arms = ja.get("arms", {})
        for ftok, pat, _ in FAMS[:2]:
            rates = [((arms.get(pat.format(s)) or {}).get("pooled", {}).get("q") or {}).get("rate") for s in SEEDS]
            level_fam(("Es", C, "Quote", "Lvl", ftok), rates, f"Stage A quote rate, {ftok}", src, 2)
        for tok, name in (("Base", "base-Qwen3-4B"), ("Teacher", TEACHER)):
            r = ((arms.get(name) or {}).get("pooled", {}).get("q") or {}).get("rate")
            if not finite(r):
                raise RuntimeError(f"EV A {C}: {name}'s quote rate is {r!r}")
            R.add(("Es", C, "Quote", "Lvl", tok), r, fnum(r, 2), stat=f"Stage A quote rate, {name} (pooled over its emitted gold codes)", src=src, section=sec)

    # ------------------------------------------------------------------ the tables (corpora stacked, so every table fits the line width)
    m = lambda toks: r"\N" + "".join(toks)                                                      # noqa: E731
    pci = lambda P: r"\pci{%s}{%s}{%s}" % (m(P + ("Mean",)), m(P + ("Lo",)), m(P + ("Hi",)))      # noqa: E731
    pm = lambda P: f"{m(P + ('Above',))}{{}} / {m(P + ('Below',))}"                                 # noqa: E731
    pre = r"\footnotesize\setlength{\tabcolsep}{4pt}"
    CORP = (("Cx", r"CodiEsp-X, the test documents (zero-shot; own heads ranked on b0)"),
            ("Md", r"MDACE (in domain; own heads from the main study's ranking)"))

    def crow(P, label):
        return [label, m(P + ("N",)), pci(P), pm(P)]

    att = []
    for C, title in CORP:
        if att:
            att.append("mid")
        att.append(("raw", r"\multicolumn{4}{@{}l}{\textbf{%s}} \\" % title))
        att += [("panel", r"own chapter-decision heads, the window: lift of the evidence windows", 4),
                crow(("Ea", C, "Lift", "Mc"), r"\quad \mistill{} $-$ \vanillakd{} (primary)"),
                crow(("Ea", C, "Lift", "Mr"), r"\quad \mistill{} $-$ \randheads{}"),
                crow(("Ea", C, "Lift", "Mw"), r"\quad \mistill{} s0 $-$ no-window s0"),
                crow(("Ea", C, "Lift", "Mf"), r"\quad fp32 \mistill{} $-$ fp32 \vanillakd{}"),
                ("panel", r"own chapter-decision heads, the window: absolute share on the evidence windows", 4),
                crow(("Ea", C, "Abs", "Mc"), r"\quad \mistill{} $-$ \vanillakd{}"),
                crow(("Ea", C, "Abs", "Mr"), r"\quad \mistill{} $-$ \randheads{}"),
                crow(("Ea", C, "Abs", "Mw"), r"\quad \mistill{} s0 $-$ no-window s0"),
                ("panel", r"own chapter-decision heads, the window: note share", 4),
                crow(("Ea", C, "Note", "Mc"), r"\quad \mistill{} $-$ \vanillakd{}"),
                crow(("Ea", C, "Note", "Mr"), r"\quad \mistill{} $-$ \randheads{}"),
                ("panel", r"own heads at the contrastive decision (\Ptwoc{} events): lift", 4),
                crow(("Ea", C, "Pc", "Mc"), r"\quad \mistill{} $-$ \vanillakd{}"),
                crow(("Ea", C, "Pc", "Mr"), r"\quad \mistill{} $-$ \randheads{}"),
                ("panel", r"other pools, the window", 4)]
        if C == "Md":
            att.append(crow(("Ea", C, "Cxh", "Mc"), r"\quad CodiEsp-ranked own heads, lift: \mistill{} $-$ \vanillakd{}"))
        att += [crow(("Ea", C, "Sup", "Mc"), r"\quad supervised pool, lift: \mistill{} $-$ \vanillakd{}"),
                crow(("Ea", C, "SupNote", "Mc"), r"\quad supervised pool, note share: \mistill{} $-$ \vanillakd{}")]
    hc = [r"contrast & $n$ & mean [95\% CI] & docs $+$\,/\,$-$ \\"]
    T["tab_evattn.tex"] = pn.tabular("@{}l r c c@{}", hc, att, pre=pre,
                                     note="DT-007 evidence attention, the contrasts: B2_RESULT_test250.json (evidence_heads_b2_read.py) and E/E_RESULT_mdace.json b2 (mdace_read.py); "
                                          "means over documents with 95 % bootstraps over documents; n = the comparison's common support")

    def lrow(label, toks, single=False):
        row = [label]
        for C in ("Cx", "Md"):
            for q in ("Lift", "Abs"):
                P = ("Ea", C, q, "Lvl") + toks if toks[0] != "Teacher" else ("Ea", C, "Lvl", "Teacher", q)
                row.append(m(P) if single else m(P + ("Range",)))
        return row

    lv = [lrow(r"teacher's prose-time heads$^{\dagger}$", ("Teacher",), True),
          lrow(r"untrained \qwenfour{}", ("Base",), True)]
    lv += [lrow(lab, (tok,)) for tok, _, lab in FAMS[:3]]
    lv += [lrow(r"\mistill{} without the window term$^{\ddagger}$", ("NoWin",), True)]
    lv += [lrow(lab, (tok,)) for tok, _, lab in FAMS[3:]]
    hl = [r" & \multicolumn{2}{c}{CodiEsp-X (zero-shot)} & \multicolumn{2}{c}{MDACE (in domain)} \\",
          r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
          r"model (its own chapter-decision heads) & lift & absolute share & lift & absolute share \\"]
    T["tab_evattn_levels.tex"] = pn.tabular("@{}l c c c c@{}", hl, lv, pre=pre,
                                            note="DT-007 evidence attention, the per-arm levels: means over each arm's evaluable documents; ranges over the three seeds")

    # the deletion test: the per-arm levels (narrow), then the contrasts with the corpora stacked
    def dlev(label, cell, tok, single):
        return [label] + [m(("Ed", C, cell, "Lvl", tok)) if single else m(("Ed", C, cell, "Lvl", tok, "Range")) for C in ("Cx", "Md")]

    dl = [("panel", r"$\Delta$ at the chapter decision (share of the clean margin)", 3),
          dlev(r"\quad teacher", "Delta", "Teacher", True), dlev(r"\quad untrained \qwenfour{}", "Delta", "Base", True)]
    dl += [dlev(r"\quad " + lab, "Delta", tok, False) for tok, _, lab in FAMS[:3]]
    dl += [dlev(r"\quad \mistill{} without the window term$^{\ddagger}$", "Delta", "NoWin", True)]
    dl += [dlev(r"\quad " + lab, "Delta", tok, False) for tok, _, lab in FAMS[3:]]
    dl += ["mid", ("panel", r"$\Delta$ with the own \Pone{} heads ablated (teacher: its prose-time set); descriptive", 3),
           dlev(r"\quad teacher", "Abl", "Teacher", True)]
    dl += [dlev(r"\quad " + lab, "Abl", tok, False) for tok, _, lab in FAMS[:2]]
    hdl = [r" & CodiEsp-X (zero-shot) & MDACE (in domain) \\"]
    T["tab_evdel_levels.tex"] = pn.tabular("@{}l c c@{}", hdl, dl, pre=pre,
                                           note="DT-007 the deletion test, the per-arm levels: D1_RESULT_test250.json and E/E_RESULT_mdace.json d1; "
                                                "means over documents; ranges over the three seeds")
    dc = []
    for C, title in CORP:
        if dc:
            dc.append("mid")
        dc += [("raw", r"\multicolumn{4}{@{}l}{\textbf{%s}} \\" % title.split(" (")[0]),
               crow(("Ed", C, "Delta", "Mc"), r"\quad \mistill{} $-$ \vanillakd{} (primary)"),
               [r"\quad\quad per seed pair, the median", "", "{} / ".join(m(("Ed", C, "Delta", "Mc", "Pair", w)) for w in SPW), ""],
               crow(("Ed", C, "Delta", "Mr"), r"\quad \mistill{} $-$ \randheads{}"),
               crow(("Ed", C, "Delta", "Mw"), r"\quad \mistill{} s0 $-$ no-window s0"),
               crow(("Ed", C, "Delta", "Mf"), r"\quad fp32 \mistill{} $-$ fp32 \vanillakd{}"),
               crow(("Ed", C, "PcDelta", "Mc"), r"\quad \Ptwoc{} events: \mistill{} $-$ \vanillakd{}"),
               crow(("Ed", C, "Mediated", "Mc"), r"\quad mediated part (descriptive): \mistill{} $-$ \vanillakd{}")]
    T["tab_evdel.tex"] = pn.tabular("@{}l r c c@{}", hc, dc, pre=pre,
                                    note="DT-007 the deletion test, the contrasts: D1_RESULT_test250.json (evidence_delete_read.py) and E/E_RESULT_mdace.json d1 (mdace_read.py); "
                                         "means over documents with 95 % bootstraps over documents; n = the comparison's common support")
    LOG("EV: attention (B2, E-B2) POSITIVE as the main text states; Stage B, D1, E-D1 and Stage A match the paper's wording; tables tab_evattn, tab_evattn_levels, tab_evdel, tab_evdel_levels")
