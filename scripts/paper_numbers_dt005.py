#!/usr/bin/env python3
r"""The paper's numbers for the DT-005 cross-task screen (ICLR 2027 discussion revision): the structural first-mention
characterization of the teacher on EURLEX57K and BigCodeBench (development batch b1 and the fresh `conf` inputs), the
earlier-naming read-back controls, native task performance, the r1 extraction audits, the Wikipedia coverage sentence, and the
locked programming distillation pilot (PILOT_RESULT.json). Called by paper_numbers.main() after paper_numbers_rebuttal; never run
on its own. Macro family \NXT...; tables tab_xt_char.tex / tab_xt_pilot.tex.

No statistic is re-implemented: every value is read from the readers' JSON (screen_causal_read.py, screen_readback.py, the
native-competence readers, pilot_compare.py). Separate fields are kept for median, mean / interval, per-seed summaries, counts,
normalization and bootstrap unit, as the author's review requires. Self-checks: the pilot decision flags are recomputed from the
unrounded JSON values against THRESHOLDS.json; the pilot's common support (40 inputs) is re-derived from the six evaluations and
must equal the JSON's; the confirmation verdict's k = 40 contrast must equal the CAUSAL reader's.

Sources (under artifacts/):
  DT-005/<task>/CAUSAL_{b1,conf}_P2C.json            per-stage recovery / necessity at k = 8, 40 (bootstrap over inputs)
  DT-005/<task>/CAUSAL_conf_P2C_allk.json, CONF_VERDICT.json   k = 100 sufficiency, the frozen verdict
  DT-005/<task>/READBACK_{b1,conf}_PAIRED.json       earlier-naming read-back, P2C top-40 minus each control panel
  DT-005/eurlex_to_r1/NATIVE_conf.json, DT-005/bigcodebench/TR-conf/EXEC.json   native micro-F1 / pass@1
  DT-005/<task>/audit_a1r_trace/audit_sheet.codex_review.csv  completed r1 annotations adopted by the author; checked against the blank sheet
  DT-005/wikiseealso/EVENTS_b0.json, DT-005/wikiseealso_v2/EVENTS_b2.json   coverage of the original and revised configurations
  DT-005/pilot/{PILOT_RESULT.json, THRESHOLDS.json, ARTIFACTS.lock.json, R1_GAP.json, pools/, targets_mech_train2k/no_events.json}
  data/bigcodebench/{screen/b*/manifest.jsonl, split_v1/split.json}   the near-duplicate groups of the pilot's bootstrap
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

TASKS = (("Eur", "eurlex_to_r1", "EURLEX57K"), ("Bcb", "bigcodebench_tci_r1", "BigCodeBench"))
STAGES = (("Dev", "b1", "development (b1)"), ("Conf", "conf", "fresh (conf)"))
CONTRASTS = (("Mc", "mistill_minus_cotkd", r"\mistill{} $-$ \vanillakd{}"),
             ("Mr", "mistill_minus_random", r"\mistill{} $-$ \randheads{}"),
             ("Rc", "random_minus_cotkd", r"\randheads{} $-$ \vanillakd{}"))
KS = (("Kforty", "P2C@40", "$k=40$"), ("Ktwonine", "P2C@29", "$k=29$"))
RUNS = {"CotKd": "Qwen3-4B__vanilla_bcb__s{}", "Mistill": "Qwen3-4B__mech_bcb_l0.01__s{}",
        "RandHeads": "Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s{}"}

def load_adjudicated_audit(path):
    """Read completed annotations; fail if missing, incomplete, or detached from the sampled rows."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with path.with_name("audit_sheet.csv").open(newline="") as f:
        originals = list(csv.DictReader(f))
    annotations = {"extraction_correct", "extraction_failure", "semantic_status", "note"}
    semantics = {"verified_rejection", "enumeration", "co_valid", "different_purpose", "unclear"}
    if len(rows) != 40 or len(originals) != 40 or len({r["row"] for r in rows}) != 40:
        raise ValueError(f"{path}: expected the 40 distinct sampled rows")
    for r, original in zip(rows, originals):
        if {k:v for k,v in r.items() if k not in annotations} != {k:v for k,v in original.items() if k not in annotations}:
            raise ValueError(f"{path}: sampled evidence or identity changed at row {r.get('row')}")
        if r.get("extraction_correct") not in {"y", "n", "unsure"} or r.get("semantic_status") not in semantics:
            raise ValueError(f"{path}: incomplete or invalid labels at row {r.get('row')}")
        if r["extraction_correct"] == "n" and not r.get("extraction_failure", "").strip():
            raise ValueError(f"{path}: failed extraction lacks a reason at row {r['row']}")
    return rows


RESIDUAL = (("Aonr", 4, 219, "a1r audit inputs"), ("Bzero", 3, 79, "b0"), ("Bone", 1, 196, "b1"))   # doctest-copy residual of r1
WIKI_THRESHOLD = 20


def wilson(k, n, z=1.959964):
    if not n:
        return None, None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run(pn, A: Path, out: Path, T: dict, F: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, jload, dig = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.jload, pn.dig
    sec = "App. XT (DT-005): the cross-task structural characterization (EURLEX57K, BigCodeBench) and the programming pilot; artifacts/DT-005/"
    D5 = A / "DT-005"
    DATA = A.parent / "data" / "bigcodebench"

    def ci3(toks, v, what, src, d=3, signed=True):
        f = fsgn if signed else fnum
        if v is None:
            for x in ("Mean", "Lo", "Hi"):
                R.add(toks + (x,), None, desc=f"{what} {x}", section=sec)
            return
        R.add(toks + ("Mean",), v[0], f(v[0], d), stat=f"{what}: mean", src=src, section=sec)
        R.add(toks + ("Lo",), v[1], f(v[1], d), stat="95 % percentile bootstrap, low", src=src, section=sec)
        R.add(toks + ("Hi",), v[2], f(v[2], d), stat="the same, high", src=src, section=sec)

    def cnt(toks, v, what, src):
        R.add(toks, v, fint(v) if v is not None else None, stat=what, src=src, desc=what, section=sec)

    # ------------------------------------------------------------------ characterization, both tasks, both stages
    char_rows = []
    for tt, tdir, tname in TASKS:
        for st, sfile, sname in STAGES:
            c = jload(D5 / tdir / f"CAUSAL_{sfile}_P2C.json") or {}
            s = c.get("summary", {}); k40 = dig(s, "by_k", "40") or {}
            rb = jload(D5 / tdir / f"READBACK_{sfile}_PAIRED.json") or {}
            src = f"DT-005/{tdir}/CAUSAL_{sfile}_P2C.json (screen_causal_read.py: R = (m_patched - m_corrupt) / (m_all - m_corrupt) per event, range >= 1 nat; per-input mean, then mean over inputs with a 10,000-draw bootstrap over inputs)"
            P = ("XT", tt, st)
            cnt(P + ("Screened",), s.get("inputs_run"), f"{tname} {sname}: inputs screened (traced and scored)", src)
            cnt(P + ("WithEvents",), rb.get("n_inputs_with_P2C"), "inputs carrying a P2C first-mention event", f"DT-005/{tdir}/READBACK_{sfile}_PAIRED.json")
            cnt(P + ("Evaluable",), s.get("inputs_evaluable"), "inputs evaluable (an event above the range gate with a donor)", src)
            cnt(P + ("Events",), s.get("events"), "P2C events", src)
            cnt(P + ("EventsEvaluable",), s.get("events_evaluable"), "evaluable P2C events", src)
            R.add(P + ("RangeMedian",), s.get("range_median"), fnum(s.get("range_median"), 1) if s.get("range_median") is not None else None,
                  stat="median over inputs of the all-heads-minus-corrupt margin range (nats): the normalizing denominator", src=src, section=sec)
            rec, nec = k40.get("rec", {}), k40.get("nec", {})
            ci3(P + ("Rec",), rec.get("global"), "ranked top-40 knock-in recovery at k=40 (fraction of the all-heads-minus-corrupt range)", src, signed=False)
            ci3(P + ("RecRand",), rec.get("random"), "count-matched random heads, the same", src, signed=False)
            ci3(P + ("RecBottom",), rec.get("bottom"), "bottom-40 of the ranking, the same", src, signed=False)
            ci3(P + ("Delta",), rec.get("global_minus_random"), "ranked minus random recovery at k=40, paired per input", src)
            cnt(P + ("Above",), rec.get("global_beats_random_inputs"), "inputs on which the ranked set recovers more than the random set (k=40)", src)
            hv = rec.get("split_half_diff")
            R.add(P + ("HalfA",), hv[0] if hv else None, fsgn(hv[0]) if hv else None, stat="ranked minus random on the first half of the inputs", src=src, section=sec)
            R.add(P + ("HalfB",), hv[1] if hv else None, fsgn(hv[1]) if hv else None, stat="the second half", src=src, section=sec)
            ci3(P + ("Nec",), nec.get("global"), "necessity: normalized margin loss when the ranked top-40 is ablated (k=40)", src, signed=False)
            ci3(P + ("NecRand",), nec.get("random"), "the same for count-matched random heads", src)
            # k = 100 sufficiency on the fresh inputs (the all-k reader)
            if st == "Conf":
                allk = jload(D5 / tdir / "CAUSAL_conf_P2C_allk.json") or {}
                v100 = (dig(allk, "summary", "by_k", "100", "rec", "global") or dig(allk, "by_k", "100", "rec", "global")
                        or dig(allk, "by_k", "100", "ranked") or dig(allk, "100", "rec", "global"))
                if v100 is None:
                    vd = jload(D5 / tdir / "CONF_VERDICT.json") or {}
                    v100 = dig(vd, "by_k", "100", "ranked")
                ci3(P + ("RecHundred",), v100, "ranked top-100 knock-in recovery at k=100", f"DT-005/{tdir}/CAUSAL_conf_P2C_allk.json", signed=False)
                vd = jload(D5 / tdir / "CONF_VERDICT.json") or {}
                vr = vd.get("ranked_minus_random")
                if vr and rec.get("global_minus_random") and any(abs(a - b) > 1e-9 for a, b in zip(vr, rec["global_minus_random"])):
                    raise RuntimeError(f"XT {tt}: CONF_VERDICT's k=40 contrast differs from CAUSAL_conf_P2C's: {vr} vs {rec['global_minus_random']}")
                R.add(P + ("Verdict",), vd.get("verdict"), vd.get("verdict"), stat="the frozen confirmation verdict (four bands)", src=f"DT-005/{tdir}/CONF_VERDICT.json", section=sec)
                LOG(f"self-check XT {tt} conf: verdict {vd.get('verdict')}, k=40 contrast json == verdict")
            # read-back: P2C top-40 minus each control panel, attention mass on the alternative's earlier namings
            rsrc = f"DT-005/{tdir}/READBACK_{sfile}_PAIRED.json (screen_readback.py: per-input paired difference, mean with a bootstrap over inputs)"
            for ctok, ckey, cname in (("Rand", "trace_alt:random", "random heads"), ("Bottom", "trace_alt:P2C_bottom", "the P2C bottom-40"), ("PTwo", "trace_alt:P2_top", "the P2 top-40")):
                cc = dig(rb, "contrasts", ckey) or {}
                ci3(P + ("Rb" + ctok,), cc.get("mean_ci"), f"read-back: P2C top-40 minus {cname}, attention mass on the alternative's earlier namings", rsrc)
                cnt(P + ("Rb" + ctok, "Higher"), cc.get("inputs_higher"), "inputs on which the P2C top-40 is higher", rsrc)
                cnt(P + ("Rb" + ctok, "N"), cc.get("n"), "inputs with a P2C event (the read-back unit)", rsrc)
            char_rows.append(P)
    # transposed: one column per task / stage, one row per quantity (the author's review: no indiscriminate shrinking)
    m = lambda toks: r"\N" + "".join(toks)                                # noqa: E731
    def col(P, what):
        if what == "cov":
            return f"{m(P + ('Screened',))} / {m(P + ('WithEvents',))} / {m(P + ('Evaluable',))}"
        if what == "ev":
            return f"{m(P + ('EventsEvaluable',))} / {m(P + ('Events',))}"
        if what == "rec":
            return r"\pci{%s}{%s}{%s}" % (m(P + ("Rec", "Mean")), m(P + ("Rec", "Lo")), m(P + ("Rec", "Hi")))
        if what == "delta":
            return r"\pci{%s}{%s}{%s}" % (m(P + ("Delta", "Mean")), m(P + ("Delta", "Lo")), m(P + ("Delta", "Hi")))
        if what == "above":
            return f"{m(P + ('Above',))} / {m(P + ('Evaluable',))}"
        if what == "nec":
            return f"{m(P + ('Nec', 'Mean'))} / {m(P + ('NecRand', 'Mean'))}"
        if what == "hundred":
            return m(P + ("RecHundred", "Mean")) if P[2] == "Conf" else "---"
        if what == "rbrand":
            return r"\pci{%s}{%s}{%s}" % (m(P + ("RbRand", "Mean")), m(P + ("RbRand", "Lo")), m(P + ("RbRand", "Hi")))
        if what == "rbrandn":
            return f"{m(P + ('RbRand', 'Higher'))} / {m(P + ('RbRand', 'N'))}"
        if what == "rbbottom":
            return r"\pci{%s}{%s}{%s}" % (m(P + ("RbBottom", "Mean")), m(P + ("RbBottom", "Lo")), m(P + ("RbBottom", "Hi")))
        if what == "rbbottomn":
            return f"{m(P + ('RbBottom', 'Higher'))} / {m(P + ('RbBottom', 'N'))}"
    quantities = [("inputs: screened / with P2C / evaluable", "cov"), ("P2C events: evaluable / all", "ev"), ("ranked top-40 recovery", "rec"),
                  ("ranked $-$ random (paired per input)", "delta"), ("inputs ranked $>$ random / evaluable", "above"),
                  ("necessity: ranked / random", "nec"), ("ranked top-100 recovery, $k=100$", "hundred"),
                  ("read-back: top-40 $-$ random", "rbrand"), (r"\quad inputs higher / $n$", "rbrandn"),
                  ("read-back: top-40 $-$ bottom-40", "rbbottom"), (r"\quad inputs higher / $n$", "rbbottomn")]
    body = [[q] + [col(P, w) for P in char_rows] for q, w in quantities]
    hdr = [r" & \genhead{EURLEX57K}{development} & \genhead{EURLEX57K}{fresh} & \genhead{BigCodeBench}{development} & \genhead{BigCodeBench}{fresh} \\"]
    T["tab_xt_char.tex"] = pn.tabular("@{}l c c c c@{}", hdr, body, pre=r"\footnotesize\setlength{\tabcolsep}{3pt}", wrap=True,
                                      note="DT-005 cross-task characterization: CAUSAL_{b1,conf}_P2C.json and READBACK_{b1,conf}_PAIRED.json per task; means with 95 % bootstraps over inputs")

    # ------------------------------------------------------------------ native task performance on the fresh inputs
    n = jload(D5 / "eurlex_to_r1" / "NATIVE_conf.json") or {}
    nsrc = "DT-005/eurlex_to_r1/NATIVE_conf.json (micro-F1 over the 100 conf acts, bootstrap over acts; the reference is the top-n of the retrieval ranking with n chosen on ret_val)"
    ci3(("XT", "Eur", "Native", "Teacher"), n.get("teacher_microF1"), "the teacher's native EuroVoc micro-F1 on the fresh acts", nsrc, signed=False)
    ci3(("XT", "Eur", "Native", "Ref"), n.get("reference_microF1"), "the retrieval reference's micro-F1 on the same acts", nsrc, signed=False)
    ci3(("XT", "Eur", "Native", "Delta"), n.get("teacher_minus_reference"), "teacher minus reference", nsrc)
    cnt(("XT", "Eur", "Native", "RefN"), n.get("ret_val_n_best"), "the reference's n (labels per act), chosen on ret_val", nsrc)
    cnt(("XT", "Eur", "Native", "Inputs"), n.get("n_inputs"), "acts scored", nsrc)
    e = jload(D5 / "bigcodebench" / "TR-conf" / "EXEC.json") or {}
    esrc = "DT-005/bigcodebench/TR-conf/EXEC.json (the teacher's conf generations executed in the AICR sandbox; Wilson 95 % interval)"
    sc = e.get("status_counts", {}); lo, hi = wilson(sc.get("pass", 0), e.get("n", 0)) if e else (None, None)
    R.add(("XT", "Bcb", "Native", "Pass"), e.get("pass_at_1"), fnum(e.get("pass_at_1"), 2) if e else None, stat="the teacher's pass@1 on the 100 fresh tasks", src=esrc, section=sec)
    R.add(("XT", "Bcb", "Native", "PassLo"), lo, fnum(lo, 2) if lo is not None else None, stat="Wilson 95 % low", src=esrc, section=sec)
    R.add(("XT", "Bcb", "Native", "PassHi"), hi, fnum(hi, 2) if hi is not None else None, stat="Wilson 95 % high", src=esrc, section=sec)
    for k, tok, lab in (("pass", "PassCount", "passed"), ("fail", "FailCount", "failed"), ("no_code", "NoCodeCount", "produced no code")):
        cnt(("XT", "Bcb", "Native", tok), sc.get(k), f"tasks that {lab}", esrc)
    cnt(("XT", "Bcb", "Native", "Inputs"), e.get("n"), "tasks executed", esrc)

    # ------------------------------------------------------------------ the r1 extraction audits
    for tt, tdir, tname in TASKS:
        p = D5 / tdir / "audit_a1r_trace" / "audit_sheet.codex_review.csv"
        rows = load_adjudicated_audit(p)
        asrc = f"DT-005/{tdir}/audit_a1r_trace/audit_sheet.codex_review.csv (completed Codex annotations adopted through the author's 2026-10-28 adjudication; original evidence fields checked against audit_sheet.csv)"
        cnt(("XT", tt, "Audit", "Rows"), len(rows), f"{tname} r1 audit: sampled first-mention events", asrc)
        cnt(("XT", tt, "Audit", "Inputs"), len({r["example_id"] for r in rows}), "distinct inputs they come from", asrc)
        cnt(("XT", tt, "Audit", "Extraction"), sum(r["extraction_correct"] == "y" for r in rows), "extractions adjudicated correct (unsure is not correct)", asrc)
        cnt(("XT", tt, "Audit", "VerifiedRej"), sum(r["semantic_status"] == "verified_rejection" for r in rows), "sampled events adjudicated as a verified rejection of the earlier item", asrc)
    for tok, num, den, what in RESIDUAL:
        cnt(("XT", "Bcb", "Residual", tok, "Num"), num, f"r1 doctest-copy residual on {what}: first-mention events on a doctest line copied without its prompt marker", "record §6.5 (AICR CPU job 1558476; constant)")
        cnt(("XT", "Bcb", "Residual", tok, "Den"), den, "P2C events in that population", "record §6.5 (constant)")

    # ------------------------------------------------------------------ Wikipedia coverage (the screen's third task)
    w1 = dig(jload(D5 / "wikiseealso" / "EVENTS_b0.json"), "table") or {}
    w2 = dig(jload(D5 / "wikiseealso_v2" / "EVENTS_b2.json"), "table") or {}
    cnt(("XT", "Wiki", "CovOrig"), w1.get("inputs_with_P2C"), "Wikipedia see-also, original screening configuration: inputs with a P2C event", "DT-005/wikiseealso/EVENTS_b0.json")
    cnt(("XT", "Wiki", "CovOrigN"), w1.get("n_inputs"), "inputs screened", "DT-005/wikiseealso/EVENTS_b0.json")
    cnt(("XT", "Wiki", "CovRev"), w2.get("inputs_with_P2C"), "the revised configuration: inputs with a P2C event", "DT-005/wikiseealso_v2/EVENTS_b2.json")
    cnt(("XT", "Wiki", "CovRevN"), w2.get("n_inputs"), "inputs screened", "DT-005/wikiseealso_v2/EVENTS_b2.json")
    cnt(("XT", "Wiki", "CovMin"), WIKI_THRESHOLD, "the prespecified event-coverage threshold (inputs with a P2C event, of 50)", "the screen's frozen criteria (record §1; constant)")

    # ------------------------------------------------------------------ the programming pilot
    PL = D5 / "pilot"
    pr = jload(PL / "PILOT_RESULT.json") or {}
    th = jload(PL / "THRESHOLDS.json") or {}
    lk = jload(PL / "ARTIFACTS.lock.json") or {}
    psrc = "DT-005/pilot/PILOT_RESULT.json (pilot_compare.py: per-input paired differences on the common support; median; mean with a 10,000-draw bootstrap resampling near-duplicate groups, each input carrying all its runs and both seeds; sign test; Wilcoxon)"
    for ktok, kkey, _ in KS:
        for ctok, ckey, _ in CONTRASTS:
            v = dig(pr, "recovery", kkey, ckey) or {}; sa = v.get("seed_averaged", {})
            P = ("XT", "Pilot", "Ptwoc", ktok, ctok)
            R.add(P + ("Med",), sa.get("median"), fsgn(sa.get("median")) if sa else None, stat=f"own-heads P2C recovery {kkey}, {ckey}: seed-averaged median over the common-support inputs", src=psrc, section=sec)
            ci3(P, sa.get("mean_ci"), f"the same, mean", psrc)
            cnt(P + ("N",), sa.get("n"), "inputs in common support (evaluable in both arms of both seed pairs)", psrc)
            cnt(P + ("Above",), sa.get("inputs_above"), "inputs with a positive seed-averaged difference", psrc)
            R.add(P + ("SignP",), dig(sa, "sign", "p_two_sided"), fp(dig(sa, "sign", "p_two_sided")), stat="two-sided sign test", src=psrc, section=sec)
            R.add(P + ("WilcoxonP",), sa.get("wilcoxon_p"), fp(sa.get("wilcoxon_p")), stat="Wilcoxon signed-rank", src=psrc, section=sec)
            for s, stok in (("0", "SZero"), ("1", "SOne")):
                ps = dig(v, "per_seed_common", s) or {}
                R.add(P + (stok, "Med"), ps.get("median"), fsgn(ps.get("median"), 4) if ps else None, stat=f"seed pair {s}: median over the common-support inputs (4 decimals)", src=psrc, section=sec)
                R.add(P + (stok, "Mean"), dig(ps, "mean_ci", 0), fsgn(dig(ps, "mean_ci", 0)) if ps else None, stat=f"seed pair {s}: mean", src=psrc, section=sec)
    for ctok, ckey, _ in CONTRASTS:
        v = dig(pr, "raw_gain_nats", "P2C@40", ckey) or {}; sa = v.get("seed_averaged", {})
        P = ("XT", "Pilot", "Raw", "Kforty", ctok)
        R.add(P + ("Med",), sa.get("median"), fsgn(sa.get("median"), 2) if sa else None, stat=f"raw knock-in gain (nats, patched minus corrupt) at k=40, {ckey}: seed-averaged median", src=psrc, section=sec)
        ci3(P, sa.get("mean_ci"), "the same, mean", psrc, d=2)
        for s, stok in (("0", "SZero"), ("1", "SOne")):
            ps = dig(v, "per_seed_common", s) or {}
            R.add(P + (stok, "Med"), ps.get("median"), fsgn(ps.get("median"), 2) if ps else None, stat=f"seed pair {s}: median", src=psrc, section=sec)
    # native pass@1
    nsrc2 = "DT-005/pilot/PILOT_RESULT.json native (pass@1 over the 180 development tasks b0 + b1 + b2, executed in the AICR sandbox; paired per task; the group bootstrap)"
    p1 = dig(pr, "native", "pass1") or {}
    for arm, pat in RUNS.items():
        for s, stok in (("0", "SZero"), ("1", "SOne")):
            R.add(("XT", "Pilot", "PassOne", arm, stok), p1.get(pat.format(s)), fnum(p1.get(pat.format(s))) if p1 else None, stat=f"{arm} seed {s}: pass@1", src=nsrc2, section=sec)
    for ctok, ckey, _ in CONTRASTS:
        v = dig(pr, "native", ckey) or {}; sa = v.get("seed_averaged", {})
        P = ("XT", "Pilot", "Pass", ctok)
        ci3(P, sa.get("mean_ci"), f"pass@1 change, {ckey}: seed-averaged mean over tasks", nsrc2)
        R.add(P + ("Med",), sa.get("median"), fsgn(sa.get("median")) if sa else None, stat="median (uninformative: most tasks tie)", src=nsrc2, section=sec)
        cnt(P + ("N",), sa.get("n"), "tasks", nsrc2)
        for s, stok in (("0", "SZero"), ("1", "SOne")):
            ps = dig(v, "per_seed_common", s) or {}
            R.add(P + (stok, "Mean"), dig(ps, "mean_ci", 0), fsgn(dig(ps, "mean_ci", 0)) if ps else None, stat=f"seed pair {s}: mean pass-rate change (a mean, not a median)", src=nsrc2, section=sec)
    # thresholds and the decision, recomputed from the unrounded values
    dec = pr.get("decision", {}); mg = th.get("meaningful", {}); ac = th.get("acceptable", {})
    tsrc = f"DT-005/pilot/THRESHOLDS.json (fixed by the author {th.get('fixed_at')}, before any pilot outcome was inspected)"
    R.add(("XT", "Pilot", "PrimaryMin"), mg.get("mistill_minus_cotkd_median_min"), fsgn(mg.get("mistill_minus_cotkd_median_min")), stat="advancement threshold: MISTILL - CoT-KD seed-averaged median at k=40", src=tsrc, section=sec)
    R.add(("XT", "Pilot", "VsRandomMin"), mg.get("mistill_minus_random_median_min"), fsgn(mg.get("mistill_minus_random_median_min")), stat="advancement threshold: MISTILL - random-head", src=tsrc, section=sec)
    R.add(("XT", "Pilot", "PassFloor"), ac.get("pass1_change_min"), fsgn(ac.get("pass1_change_min")), stat="advancement floor: seed-averaged pass@1 change", src=tsrc, section=sec)
    R.add(("XT", "Pilot", "ThresholdsAt"), th.get("fixed_at"), (th.get("fixed_at") or "")[:16].replace("T", " "), stat="when the thresholds were fixed", src=tsrc, section=sec)
    R.add(("XT", "Pilot", "LockAt"), lk.get("fixed_at"), (lk.get("fixed_at") or "")[:16].replace("T", " "), stat="when the pilot was locked (before comparative training)", src="DT-005/pilot/ARTIFACTS.lock.json", section=sec)
    if pr and th:
        pm = dig(pr, "recovery", "P2C@40", "mistill_minus_cotkd", "seed_averaged", "median"); vm = dig(pr, "recovery", "P2C@40", "mistill_minus_random", "seed_averaged", "median")
        s0 = [dig(pr, "recovery", "P2C@40", c, "per_seed_common", s, "median") for c in ("mistill_minus_cotkd", "mistill_minus_random") for s in ("0", "1")]
        meaningful = pm >= mg["mistill_minus_cotkd_median_min"] and vm >= mg["mistill_minus_random_median_min"] and all(x > 0 for x in s0)
        pc = dig(pr, "native", "mistill_minus_cotkd", "seed_averaged", "mean_ci", 0); acceptable = pc >= ac["pass1_change_min"]
        if meaningful != dec.get("meaningful") or acceptable != dec.get("acceptable") or abs(pc - dec.get("pass1_change", 9)) > 1e-12:
            raise RuntimeError(f"XT pilot: recomputed decision differs from PILOT_RESULT.json: meaningful {meaningful} vs {dec.get('meaningful')}, acceptable {acceptable} vs {dec.get('acceptable')}")
        LOG(f"self-check XT pilot: decision recomputed from unrounded values == JSON (meaningful {meaningful}, acceptable {acceptable})")
        R.add(("XT", "Pilot", "Meaningful"), meaningful, "met" if meaningful else "not met", stat="the 'meaningful' gate", src=psrc, section=sec)
        R.add(("XT", "Pilot", "Acceptable"), acceptable, "met" if acceptable else "not met", stat="the 'acceptable' gate (point estimate)", src=psrc, section=sec)
    # the pre-pilot gap, counts, pools, groups
    g = jload(PL / "R1_GAP.json") or {}
    for ktok, kkey in (("Kforty", "P2C@40"), ("Ktwonine", "P2C@29")):
        gv = g.get(kkey, {}); P = ("XT", "Pilot", "Gap", ktok)
        R.add(P + ("Med",), gv.get("median_diff"), fsgn(gv.get("median_diff")) if gv else None, stat=f"untrained student minus teacher, own-heads P2C recovery {kkey} on the development assessment inputs: median difference", src="DT-005/pilot/R1_GAP.json", section=sec)
        ci3(P, gv.get("mean_ci"), "the same, mean (bootstrap over inputs)", "DT-005/pilot/R1_GAP.json")
        cnt(P + ("N",), gv.get("n"), "inputs", "DT-005/pilot/R1_GAP.json")
    ne = jload(PL / "targets_mech_train2k" / "no_events.json") or {}
    cnt(("XT", "Pilot", "TrainSplit"), ne.get("n_split"), "KodCode training items in the locked split", "DT-005/pilot/targets_mech_train2k/no_events.json")
    cnt(("XT", "Pilot", "TrainUsable"), ne.get("n_usable"), "usable items (a scoreable teacher trace)", "DT-005/pilot/targets_mech_train2k/no_events.json")
    cnt(("XT", "Pilot", "NoEvents"), len(ne.get("ids", [])) or None, "usable items without a first-mention event (CoT loss only in the mechanism arms)", "DT-005/pilot/targets_mech_train2k/no_events.json")
    cnt(("XT", "Pilot", "WithTargets"), ne.get("n_with_targets"), "items with attention targets", "DT-005/pilot/targets_mech_train2k/no_events.json")
    pm_ = jload(PL / "pools" / "mistill_hd.json") or {}; pr_ = jload(PL / "pools" / "randheads_pool0.json") or {}
    for kind, ktok in (("P2", "Ptwo"), ("P2C", "Ptwoc")):
        a, b = set(dig(pm_, "pools", kind) or {}), set(dig(pr_, "pools", kind) or {})
        cnt(("XT", "Pilot", "Pool", ktok), len(a) or None, f"heads in the MISTILL {kind} pool", "DT-005/pilot/pools/mistill_hd.json")
        cnt(("XT", "Pilot", "PoolOverlap", ktok), len(a & b) if a and b else None, f"heads shared by the MISTILL and the frozen random {kind} pools", "DT-005/pilot/pools/*.json")
    # the pilot's common support and its groups, re-derived from the six evaluations
    try:
        sup = None
        for arm, pat in RUNS.items():
            for s in ("0", "1"):
                ids = {r["input"] for r in (jload(PL / "eval" / pat.format(s) / "CAUSAL-b1_P2C.json") or {}).get("per_input", [])}
                sup = ids if sup is None else sup & ids
        man = {json.loads(l)["example_id"]: json.loads(l)["gold"]["task_id"] for l in open(DATA / "screen" / "b1" / "manifest.jsonl")}
        gof = json.loads((DATA / "split_v1" / "split.json").read_text())["group_of"]
        groups = {gof[man[i]] for i in sup}
        n_json = dig(pr, "recovery", "P2C@40", "mistill_minus_cotkd", "seed_averaged", "n")
        if len(sup) != n_json:
            raise RuntimeError(f"XT pilot: re-derived common support {len(sup)} != JSON n {n_json}")
        LOG(f"self-check XT pilot: common support re-derived from the six evaluations = {len(sup)} inputs in {len(groups)} groups == JSON")
        cnt(("XT", "Pilot", "RecGroups"), len(groups), "near-duplicate groups among the common-support inputs (the bootstrap's resampling unit)", "data/bigcodebench/split_v1/split.json over the six evaluations' per_input")
        allm = {}
        for b in ("b0", "b1", "b2"):
            for l in open(DATA / "screen" / b / "manifest.jsonl"):
                j = json.loads(l); allm[j["example_id"]] = j["gold"]["task_id"]
        cnt(("XT", "Pilot", "PassGroups"), len({gof[t] for t in allm.values()}), "near-duplicate groups among the 180 development tasks", "data/bigcodebench/split_v1/split.json")
    except (OSError, KeyError) as ex:
        LOG.warn(f"XT pilot groups: not computed ({ex})")
        cnt(("XT", "Pilot", "RecGroups"), None, "near-duplicate groups among the common-support inputs", "")
        cnt(("XT", "Pilot", "PassGroups"), None, "near-duplicate groups among the 180 development tasks", "")

    # ------------------------------------------------------------------ the pilot table
    m = lambda *toks: r"\N" + "".join(toks)                              # noqa: E731
    body = []
    for ktok, _, klab in KS:
        for ctok, _, clab in CONTRASTS:
            P = ("XT", "Pilot", "Ptwoc", ktok, ctok)
            thr = {("Kforty", "Mc"): r"$\ge$ \NXTPilotPrimaryMin: \NXTPilotMeaningful", ("Kforty", "Mr"): r"$\ge$ \NXTPilotVsRandomMin"}.get((ktok, ctok), "---" if ktok == "Kforty" else "sensitivity")
            body.append([f"\\Ptwoc{{}} {klab}", clab, m(*P, "Med"), r"\pci{%s}{%s}{%s}" % (m(*P, "Mean"), m(*P, "Lo"), m(*P, "Hi")),
                         f"{m(*P, 'SZero', 'Med')} / {m(*P, 'SOne', 'Med')}", f"{m(*P, 'Above')} / {m(*P, 'N')}", thr])
    body.append("mid")
    P = ("XT", "Pilot", "Raw", "Kforty", "Mc")
    body.append([r"raw gain (nats), $k=40$", r"\mistill{} $-$ \vanillakd{}", m(*P, "Med"), r"\pci{%s}{%s}{%s}" % (m(*P, "Mean"), m(*P, "Lo"), m(*P, "Hi")),
                 f"{m(*P, 'SZero', 'Med')} / {m(*P, 'SOne', 'Med')}", "---", "---"])
    body.append("mid")
    body.append(("panel", r"\emph{pass@1 on the \NXTPilotPassMcN{} development tasks (\NXTPilotPassGroups{} groups); seed columns: mean pass-rate changes}", 7))
    for ctok, _, clab in CONTRASTS[:2]:
        P = ("XT", "Pilot", "Pass", ctok)
        body.append(["pass@1", clab, "---", r"\pci{%s}{%s}{%s}" % (m(*P, "Mean"), m(*P, "Lo"), m(*P, "Hi")), f"{m(*P, 'SZero', 'Mean')} / {m(*P, 'SOne', 'Mean')}", "---",
                     r"$\ge$ \NXTPilotPassFloor: \NXTPilotAcceptable{} (point)" if ctok == "Mc" else "---"])
    hdr = [r"Readout & Contrast & \genhead{seed-averaged}{median} & \genhead{mean}{95\,\% group bootstrap} & \genhead{seed 0 / seed 1}{medians} & \genhead{inputs}{above / $n$} & Threshold \\"]
    T["tab_xt_pilot.tex"] = pn.tabular("@{}l l c c c c l@{}", hdr, body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                       note="DT-005 programming pilot: PILOT_RESULT.json (pilot_compare.py); the author's thresholds from THRESHOLDS.json")
    LOG("DT-005 cross-task numbers registered (family XT); tables tab_xt_char.tex, tab_xt_pilot.tex")
