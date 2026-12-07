#!/usr/bin/env python3
r"""The rebuttal-phase numbers of the MISTILL paper (ICLR 2027 revision): every result added after the submission,
read from the readers' JSON under artifacts/REBUTTAL/ and from the new per-arm cells, registered as macros and
generated tables through paper_numbers.py's registry. Called by paper_numbers.main() after the submission-era tables;
never run on its own. No statistic is re-implemented beyond what the readers print: where a reader stores per-note
values this module mirrors m4_paired.py --cluster-notes (per-note mean of seed-pair differences, sign test, Wilcoxon,
bootstrap over notes), and that mirror is checked against the CLI at every run.

Items (memo ids of reviews/results/ in the paper repo):
  W0.1 corpus-level micro-F1 bootstrap      REBUTTAL/W0.1/boot_corpus_f1.json            Corpus.*     tab_paired (column)
  W0.2 note-clustered tests                 M6-<arm>/ (mirror of m4_paired --cluster-notes) Pool.*.Cluster*
  W0.3 patient-level collapse of HD-001     REBUTTAL/W0.3/collapse.json                  Faith.Patients*
  W0.4 event coverage per tokenizer         REBUTTAL/W0.4/coverage_*.json, M6-*/faithfulness2.json (range gate), aligned M4  Cov.* Gate.* Aligned.*  tab_coverage
  W0.7 contribution-proxy faithfulness      REBUTTAL/W0.7/proxy_faithfulness.json        Proxy.*
  W0.8 retriever-only reference rows        REBUTTAL/W0.8/retriever_rows.json            Retriever.*  tab_retriever
  W0.9 split-half stability of the ranking  REBUTTAL/W0.9/split_half_HD-00{1,2}.json     SplitHalf.*  tab_splithalf
  W1.1/W1.2 fp32 own heads, lambda re-selection  DT-001/eval/<fp32 lambda arms>, M6-<arm>, M6probe-*, REBUTTAL/W1.2/paired_test_*.json  Sweep.* Pool.Qwen.MistillFp*  tab_fpsweep
  W2.1/W2.3/S2-F/W2.2 training controls     M6-<arm>/ pairs (k = 40 and 8), four-pair MISTILL - RandHeads  Pair.* Pool.Qwen.MistillVsRandHeadsAll.*
  W2.4 third SmolLM3-3B seed                M6-SmolLM3-3B__mech__s2 (three-seed mean, bootstrap over notes)  Own.Smol.Mistill.ThreeSeed*
  W3.1 P2C audit                            REBUTTAL/W3.1/audit_readout.json             Audit.*      tab_audit, tab_audit_reads
  W3.2 near-miss / evidence edits           REBUTTAL/W3.2/*_readout.json, seeded_transfer_*.json, evidence_readout.json  NearMiss.* Evidence.*  tab_nearmiss, tab_nearmiss_students, tab_evidence
  W3.3 forcing-probe follow-through         REBUTTAL/W3.3/teacher_readout.json           Follow.*     tab_follow
  W3.4 intact-hook P2 ranking               REBUTTAL/W3.4/compare_intact_vs_cut_50notes.json  PTwoIntact.*  tab_p2intact
  W3.5 own-trace knock-in                   REBUTTAL/W3.5/w35_read.json                  OwnTrace.*   tab_owntrace
  W3.6 instruction control                  REBUTTAL/W3.6/{w36a_read.json, KI-A-orig, HD-A, HD-001-view30}  Neutral.*  tab_neutral
  S2-A key-side intervention                REBUTTAL/S2-A/teacher_readout.json           KeyAbl.*     tab_keyabl
  S2-B residual swap                        REBUTTAL/S2-B/teacher_readout.json           Resid.*      fig_data["resid"] (scripts/fig_resid.py)
  S2-C second teacher (QwQ-32B)             REBUTTAL/S2-C/HD-QWQ/*, TR-QWQ/events_vs_teacher.json  Second.*  tab_second, tab_second_locus
  S2-E suffix sensitivity of the locus      REBUTTAL/S2-E/HD-001-suffix{D,A}/, HD-001/<note>/locus.jsonl  LocusSuffix.*  tab_suffix
"""
from __future__ import annotations

import json
import os, re
from pathlib import Path

import numpy as np

try:
    from scipy.stats import wilcoxon as _wilcoxon
except Exception:                                  # pragma: no cover
    _wilcoxon = None

LAM = [("0.01", "LPointZeroOne"), ("0.03", "LPointZeroThree"), ("0.1", "LPointOne"), ("0.3", "LPointThree"), ("1", "LOne")]
LAM_ARM = {"0.01": "mech_fp32_l0.01", "0.03": "mech_fp32_l0.03", "0.1": "mech_fp32", "0.3": "mech_fp32_l0.3", "1": "mech_fp32_l1"}
N_BOOT = 10000


# ------------------------------------------------------------------ statistics mirrors (checked against the CLI)
def wilcoxon_p(d):
    d = np.asarray([x for x in d if x != 0], float)
    if len(d) < 6 or _wilcoxon is None:
        return float("nan")
    return float(_wilcoxon(d).pvalue)


def boot_mean(x, n=N_BOOT, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def cluster(pairs, sign_p):
    """m4_paired.py --cluster-notes: per note, the mean of the pairs' differences; sign test and Wilcoxon over notes;
    bootstrap CI of the mean. pairs = [(per_note_a, per_note_b), ...] (dicts note -> value)."""
    by = {}
    for pa, pb in pairs:
        for n in sorted(set(pa) & set(pb)):
            by.setdefault(n, []).append(pa[n] - pb[n])
    cl = np.array([float(np.mean(v)) for v in by.values()])
    if not len(cl):
        return None
    w, l = int((cl > 0).sum()), int((cl < 0).sum())
    lo, hi = boot_mean(cl)
    return dict(n=len(cl), median=float(np.median(cl)), mean=float(cl.mean()), lo=lo, hi=hi, higher=w, lower=l,
                p=sign_p(max(w, l), w + l), wp=wilcoxon_p(cl), pairs=len(pairs))


def run(pn, A: Path, out: Path, T: dict, F: dict, evals, dt: dict, own):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, fpct, words = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.fpct, pn.words
    PEND, NA, dig, jload = pn.PEND, pn.NA, pn.dig, pn.jload
    PH, STOK = pn.PH_TOK, pn.STOK
    sign_p = pn.read_mech.sign_p
    REB = A / "REBUTTAL"

    def reg_cluster(toks, r, sec, src, desc=""):  # paper_numbers.cluster_register, once per key
        return pn.cluster_register(toks, r, sec, src, desc)

    def _unused_reg_cluster(toks, r, sec, src, desc=""):
        if r is None:
            for x in ("Delta", "Mean", "Lo", "Hi", "Higher", "Lower", "N", "P", "WilcoxonP"):
                R.add(toks + (x,), None, desc=f"{desc} {x}", section=sec)
            return None
        R.add(toks + ("Delta",), r["median"], fsgn(r["median"]), stat="median over notes of the per-note mean difference (note-clustered)", src=src, section=sec)
        R.add(toks + ("Mean",), r["mean"], fsgn(r["mean"]), stat="mean over notes of the per-note mean difference", src=src, section=sec)
        R.add(toks + ("Lo",), r["lo"], fsgn(r["lo"]), stat="bootstrap-over-notes 95% CI of the mean, low (10,000 resamples, seed 0)", src=src, section=sec)
        R.add(toks + ("Hi",), r["hi"], fsgn(r["hi"]), stat="the same, high", src=src, section=sec)
        R.add(toks + ("Higher",), r["higher"], str(r["higher"]), stat="notes with a positive per-note mean difference", src=src, section=sec)
        R.add(toks + ("Lower",), r["lower"], str(r["lower"]), stat="notes with a negative one", src=src, section=sec)
        R.add(toks + ("N",), r["n"], str(r["n"]), stat="notes (the unit)", src=src, section=sec)
        R.add(toks + ("P",), r["p"], fp(r["p"]), stat="two-sided sign test over notes", src=src, section=sec)
        R.add(toks + ("WilcoxonP",), r["wp"], fp(r["wp"]), stat="two-sided Wilcoxon signed-rank test over notes", src=src, section=sec)
        return r

    def cl_cell(r):
        return PEND if r is None else r"\genstackiii{%s}{%d/%d}{$p$ %s}" % (fsgn(r["median"]), r["higher"], r["lower"], fp(r["p"]))

    def own_cluster(pairs, kind, k=40):
        pts = [(own.per_note(a, kind, k), own.per_note(b, kind, k)) for a, b in pairs]
        if any(x is None or y is None for x, y in pts):
            return None
        return cluster(pts, sign_p)

    def m2_notes(cell, kind):
        x = dig(own.rs(cell), kind, "groups", f"top_{kind}", "per_note_lift")
        return {f"#{i:03d}": float(v) for i, v in enumerate(x)} if x else None

    def m2_cluster(pairs, kind="P2C"):
        pts = [(m2_notes(a, kind), m2_notes(b, kind)) for a, b in pairs]
        if any(x is None or y is None for x, y in pts):
            return None
        return cluster(pts, sign_p)

    def cells(S, arm, seeds):
        return [pn.cellname(S, arm, s) for s in seeds]

    def seeds_of(S, arm):
        return sorted(int(m.group(1)) for d in A.glob(f"M6-{S}__{arm}__s*") for m in [re.search(r"__s(\d+)$", d.name)]
                      if m and (d / "faithfulness2.json").exists() and d.name[len("M6-"):] not in pn.EXCLUDE_RUNS)

    def matched_pairs(S, arm, ref):
        """seed i of arm against seed i of ref, or ref's only seed when it has one (W2.4's pairing)."""
        rs = seeds_of(S, ref)
        return [(pn.cellname(S, arm, s), pn.cellname(S, ref, s if s in rs else rs[0])) for s in seeds_of(S, arm)] if rs else []

    # self-check of the cluster mirror against the CLI on one pair set
    chk = own_cluster([(f"Qwen3-4B__mech__s{s}", f"Qwen3-4B__vanilla_bf16__s{s}") for s in (0, 1, 2)], "P2C", 40)
    if chk:
        txt = pn.run_cmd([pn.sys.executable, pn.SCRIPTS / "m4_paired.py", "--artifacts", A, "--kind", "P2C", "--k", "40", "--cluster-notes",
                          "--pairs", ",".join(f"Qwen3-4B__mech__s{s}:Qwen3-4B__vanilla_bf16__s{s}" for s in (0, 1, 2))], "m4_cluster_selfcheck.log", out)
        m = re.search(r"note-clustered.*?median Δ ([+-][\d.]+)\s+(?:mean Δ [+-][\d.]+ \[[^\]]*\]\s+)?higher (\d+) lower (\d+)", txt, re.S)
        if not m or f"{chk['median']:+.3f}" != m.group(1) or chk["higher"] != int(m.group(2)) or chk["lower"] != int(m.group(3)):
            raise RuntimeError(f"cluster mirror disagrees with m4_paired.py --cluster-notes: {chk} vs {txt.strip()[-300:]}")
        LOG(f"self-check: note-clustered mirror == m4_paired.py --cluster-notes ({m.group(1)}, {m.group(2)}/{m.group(3)})")

    # ================================================================== W0.2: note-clustered own-heads comparisons
    sec = "Note-clustered own-heads comparisons (W0.2; m4_paired --cluster-notes mirror over M6-<arm>/): MISTILL and fp32 MISTILL against each reference"
    rows_cl = {}
    for S in pn.STUDENTS:
        for arm, atok in (("mech", "Mistill"), ("mech_fp32", "MistillFp"), ("mech_fp32_l0.01", "MistillFpSel")):
            if not seeds_of(S, arm):
                continue
            for ref, rtok in (("vanilla", "Vanilla"), ("vanilla_bf16", "VanillaBf"), ("mech", "Mistill")):
                if ref == arm or not seeds_of(S, ref) or (arm == "mech_fp32_l0.01" and ref != "vanilla"):   # lambda 0.01 (DT-003 A3): fp32 CoT-KD only
                    continue
                pairs = matched_pairs(S, arm, ref)
                base = ("Pool", STOK[S], atok + "Vs" + rtok)
                R.add(base + ("ClusterPairs",), len(pairs), str(len(pairs)), stat="seed pairs entering the clustered test (seed i vs seed i; a one-seed reference pairs with every seed)", section=sec)
                for ph in ("P2C", "P2", "P1"):
                    for k in (40, 8):
                        r = own_cluster(pairs, ph, k)
                        toks = base + (PH[ph],) + (("KiEight",) if k == 8 else ()) + ("Cluster",)
                        reg_cluster(toks, r, sec, f"M6-{S}__{arm}__s*, M6-{S}__{ref}__s* (k = {k})", f"{S} {arm} - {ref} {ph} k{k}")
                        rows_cl[(S, arm, ref, ph, k)] = r
                        if k == 40 and ph == "P2C" and arm == "mech_fp32":
                            # the pooled (unclustered) line too, for the fp32 rows of the appendix table
                            got = own.pair(pairs, ph)
                            if got:
                                pn.m4_pair_register(base + (PH[ph],), got[1] if len(pairs) > 1 else got[0][0], "", sec,
                                                    src=f"m4_paired mirror (seed-matched, {len(pairs)} pairs, note-pairs pooled)")
                                for rr in got[0]:
                                    pn.m4_pair_register(pn.pair_tokens(S, pn.unprefix(S, rr["a"]), pn.unprefix(S, rr["b"]), ph), rr, "", sec)
                for ph in ("P2C", "P1"):
                    r = m2_cluster(pairs, ph)
                    reg_cluster(base + ("MTwo", PH[ph], "Cluster"), r, sec, f"readside.json per_note_lift (M6-{S}__{arm}__s*, M6-{S}__{ref}__s*)", f"{S} {arm} - {ref} M2 {ph}")
    F["cluster_rows"] = {f"{S}|{a}|{r}|{ph}|{k}": v for (S, a, r, ph, k), v in rows_cl.items() if v}

    # ================================================================== W0.1: corpus-level micro-F1 bootstrap -> tab_paired column
    sec = "Corpus-level micro-F1 paired bootstrap (W0.1; REBUTTAL/W0.1/boot_corpus_f1.json): pooled micro-F1 difference, notes resampled"
    cb = jload(Path(os.environ["PN_W01_JSON"]) if os.environ.get("PN_W01_JSON") else REB / "W0.1/boot_corpus_f1.json")   # PN_W01_JSON: a pinned bootstrap file
    corpus = {}
    if cb:
        R.add(("Corpus", "Boot"), cb["n_boot"], fint(cb["n_boot"]), stat="note resamples", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
        for key, v in cb["pairs"].items():
            S, rest = key.split("__", 1)
            arm, ref = rest.split("__vs__")
            toks = ("Corpus", STOK[S], pn.ARM_TOK[arm] + "Vs" + pn.ARM_TOK[ref])
            c = v["corpus_seed_avg"]
            R.add(toks + ("Delta",), c["delta"], fsgn(c["delta"]), stat="corpus-level (pooled) micro-F1 difference, seed-averaged per replicate", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            R.add(toks + ("Lo",), c["ci_lo"], fsgn(c["ci_lo"]), stat="bootstrap-over-notes 95% CI, low", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            R.add(toks + ("Hi",), c["ci_hi"], fsgn(c["ci_hi"]), stat="95% CI, high", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            R.add(toks + ("P",), c["p_boot_two_sided"], fp(c["p_boot_two_sided"]) if c["p_boot_two_sided"] > 0 else r"\ensuremath{<10^{-4}}", stat="two-sided bootstrap p (10,000 resamples; 0 observed prints as < 1e-4)", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            for s, d in v["corpus_per_seed_pair"].items():
                st = "S" + words(int(s[1:]))
                R.add(toks + (st, "Delta"), d["delta"], fsgn(d["delta"]), stat=f"corpus-level difference, seed pair {s}", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
                R.add(toks + (st, "Lo"), d["ci_lo"], fsgn(d["ci_lo"]), stat="95% CI low", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
                R.add(toks + (st, "Hi"), d["ci_hi"], fsgn(d["ci_hi"]), stat="95% CI high", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            corpus[(S, arm, ref)] = c
        # the largest gap between the corpus-level and the per-note interval ends, over the pairs
        # against the PUBLISHED per-note interval (read_dt's, the per-note cells of tab_paired), not the bootstrap's own per-note
        # replicate interval (user's Stage 1 review 2026-10-17: the displayed Smol-vs-fp32 ends differed by 0.012 while the bound said 0.011)
        def _pn(v):
            return v.get("per_note_read_dt") or v["per_note_seed_avg"]
        gaps = [max(abs(v["corpus_seed_avg"]["ci_lo"] - _pn(v)["ci_lo"]), abs(v["corpus_seed_avg"]["ci_hi"] - _pn(v)["ci_hi"])) for v in cb["pairs"].values()]
        R.add(("Corpus", "MaxGapToPerNote"), max(gaps), fnum(max(gaps)), stat="largest difference between a corpus-level interval end and the published per-note (read_dt) interval end, over the pairs", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
    # rebuild tab_paired with the corpus column
    body = []
    for S in pn.STUDENTS:
        body.append(pn.student_panel(S, 5))
        for ref in ("vanilla", "vanilla_bf16"):
            body.append(("panel", r"\quad\textit{against %s}" % pn.ARM_TEX[ref], 5))
            for arm, _ in pn.MAIN_ROWS[S]:
                if arm == ref:
                    continue
                at = pn.atok(S, arm)
                row = [r"\quad " + pn.ARM_TEX[pn.arm_key(S, arm)]]
                for met in ("micro_f1", "PSP@15", "LAS"):
                    toks = (STOK[S], at, pn.MET_TOK[met], "Vs" + pn.ARM_TOK[ref])
                    it = [R.items[".".join(toks + (x,))] for x in ("Delta", "Lo", "Hi", "P")]
                    state = lambda x: NA if x["na"] else (PEND if x["pending"] else None)
                    ci = state(it[0]) or r"\pci{%s}{%s}{%s}" % (it[0]["text"], it[1]["text"], it[2]["text"])
                    pv = state(it[3]) or it[3]["text"]
                    row.append(ci if ci in (PEND, NA) else r"\genstack{%s}{$p$ %s}" % (ci, pv))
                    if met == "micro_f1":
                        c = corpus.get((S, arm, ref))
                        row.append(r"\genstack{\pci{%s}{%s}{%s}}{$p$ %s}" % (fsgn(c["delta"]), fsgn(c["ci_lo"]), fsgn(c["ci_hi"]), fp(c["p_boot_two_sided"]) if c["p_boot_two_sided"] > 0 else r"\ensuremath{<10^{-4}}") if c else "---")
                body.append(row)
        body.append("mid")
    pn.strip_trailing_mid(body)
    T["tab_paired.tex"] = pn.tabular(
        "@{}l cccc@{}",
        [r"Arm & \genhead{$\Delta$ per-note F1}{\relax[95\% CI]} & \genhead{$\Delta$ corpus \microf}{\relax[95\% CI], notes resampled} & $\Delta$ \pspfifteen{} [95\% CI] & $\Delta$ \las{} [95\% CI] \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
        note="App. K table (tab:app-paired). read_dt.py paired tests: arm - reference on the same 150 notes, seed-averaged per note;\n"
             "percentile bootstrap 95% CI (1,000 resamples) and Wilcoxon signed-rank p. Corpus column (W0.1, boot_corpus_f1.py): the\n"
             "pooled micro-F1 difference with notes resampled 10,000 times (seed-averaged per replicate) and its two-sided bootstrap p;\n"
             "--- where the pair was not run (the headline pairs only).")

    # ================================================================== A0.5(b): Table 41 pilot pairs, note-clustered (DT-003 Stage 1)
    sec = "Table 41 pilot pairs, note-clustered (A0.5(b); REBUTTAL/A0/a05b_tab41_clustered.json): mech_nowrite_l0.1_0.1 s0-2 vs vanilla_100 s0-2 on the 100 validation notes"
    tc = jload(REB / "A0/a05b_tab41_clustered.json")
    if tc:
        src = "REBUTTAL/A0/a05b_tab41_clustered.json (pilot_compare.py clustered: seed-pair differences averaged within each note; bootstrap over notes; exact sign test over notes)"
        for met, mt in (("task", "Task"), ("task_valid", "TaskValid"), ("P2C", "MOnePTwoC"), ("P1", "MOnePOne"), ("P2", "MOnePTwo")):
            r = tc["metrics"].get(met)
            if not r:
                continue
            toks = ("SelPair", "Cluster", mt)
            R.add(toks + ("Mean",), r["mean"], fsgn(r["mean"]), stat="mean per-note difference (MISTILL - vanilla), seed pairs averaged within the note", src=src, section=sec)
            R.add(toks + ("Lo",), r["ci_lo"], fsgn(r["ci_lo"]), stat="percentile bootstrap over notes, 95% low", src=src, section=sec)
            R.add(toks + ("Hi",), r["ci_hi"], fsgn(r["ci_hi"]), stat="95% high", src=src, section=sec)
            R.add(toks + ("Higher",), r["higher"], str(r["higher"]), stat="notes with MISTILL higher (within-note mean of the seed pairs)", src=src, section=sec)
            R.add(toks + ("Lower",), r["lower"], str(r["lower"]), stat="notes with MISTILL lower", src=src, section=sec)
            R.add(toks + ("Ties",), r["ties"], str(r["ties"]), stat="tied notes", src=src, section=sec)
            R.add(toks + ("N",), r["n_notes"], str(r["n_notes"]), stat="validation notes (unit)", src=src, section=sec)
            R.add(toks + ("Pairs",), r["n_pairs"], str(r["n_pairs"]), stat="seed-pair observations averaged into the notes", src=src, section=sec)
            R.add(toks + ("P",), r["sign_p"], fp(r["sign_p"]) if r["sign_p"] > 0 else r"\ensuremath{<10^{-4}}", stat="exact two-sided sign test over notes", src=src, section=sec)

    # ================================================================== W0.3: patient-level collapse
    sec = "Patient-level collapse of HD-001 (W0.3; REBUTTAL/W0.3/collapse.json): 100 traces -> 94 patients"
    co = jload(REB / "W0.3/collapse.json")
    if co:
        src = "REBUTTAL/W0.3/collapse.json (hd001_collapse_patients.py)"
        R.add(("Faith", "Patients"), co["n_patients"], str(co["n_patients"]), stat="patients behind the 100 traces", src=src, section=sec)
        R.add(("Faith", "PairedPatients"), len(co["paired"]), str(len(co["paired"])), stat="patients with two prompt variants", src=src, section=sec)
        mv_ki, mv_nec_p2, mv_nec_other = [], [], []
        for ph in ("P1", "P2", "P2C"):
            for k in ("3", "8", "16", "40", "100"):
                for test, tt in (("knockin", "Ki"), ("necessity", "Nec")):
                    tv, pv = co["traces"][ph][test][k]["global"], co["patients"][ph][test][k]["global"]
                    R.add(("Faith", PH[ph], tt, "K" + words(int(k)), "Global", "Patients"), pv, fnum(pv, 2), stat="median over patients (paired variants averaged first)", src=src, section=sec)
                    d = abs(pv - tv)
                    (mv_ki if test == "knockin" else (mv_nec_p2 if ph == "P2" else mv_nec_other)).append(d)
                w = co["patients"][ph]["wins_ki_global_vs_random"][k]
                R.add(("Faith", PH[ph], "Ki", "K" + words(int(k)), "Wins", "Patients"), w[0], f"{w[0]}", stat=f"patients where global > random (of {w[1]})", src=src, section=sec)
        R.add(("Faith", "Patients", "MaxKiMove"), max(mv_ki), fnum(max(mv_ki), 3), stat="largest absolute move of a knock-in median, traces -> patients", src=src, section=sec)
        R.add(("Faith", "Patients", "MaxNecMoveNotPTwo"), max(mv_nec_other), fnum(max(mv_nec_other), 3), stat="largest move of a P1 / P2C necessity median", src=src, section=sec)
        R.add(("Faith", "Patients", "PTwoNecMoveMin"), min(mv_nec_p2), fnum(min(mv_nec_p2), 2), stat="smallest move of a P2 necessity median (k = 3..100)", src=src, section=sec)
        R.add(("Faith", "Patients", "PTwoNecMoveMax"), max(mv_nec_p2), fnum(max(mv_nec_p2), 2), stat="largest move of a P2 necessity median", src=src, section=sec)
        mm = max(abs(co["m2"][ph]["patients"]["top_lift_median"] - co["m2"][ph]["traces"]["top_lift_median"]) for ph in ("P1", "P2", "P2C"))
        R.add(("Faith", "Patients", "MaxMTwoMove"), mm, fnum(mm, 2), stat="largest move of a read-side lift median (nats)", src=src, section=sec)

    # ================================================================== W0.4 (+ S2-D): coverage, range gate, aligned-subset M4
    sec = "Event coverage per tokenizer and the aligned-subset M4 (W0.4 + S2-D; REBUTTAL/W0.4/coverage_*.json, M6-*/faithfulness2.json donor.usable_frac, m4_paired --aligned-with mirror)"
    cov = {S: jload(REB / f"W0.4/coverage_{S}.json") for S in pn.STUDENTS}
    body = [("panel", r"\textit{Teacher events over the 493 training notes, and the share each student's tokenizer realizes as one decision}", 5)]
    for ph in ("P1", "P2", "P2C"):
        row = [{"P1": r"\Pone", "P2": r"\Ptwo", "P2C": r"\Ptwoc"}[ph]]
        for S in pn.STUDENTS:
            c = cov[S]
            te, ke, fr = (c["teacher_events"][ph], c["kept_events"][ph], c["kept_frac"][ph]) if c else (None, None, None)
            R.add(("Cov", STOK[S], PH[ph], "Teacher"), te, fint(te), stat="teacher events over the 493 training notes", src=f"REBUTTAL/W0.4/coverage_{S}.json", section=sec)
            kt = R.cell(("Cov", STOK[S], PH[ph], "Kept"), ke, fint(ke), stat="events the student's tokenizer realizes (supervised)", src=f"REBUTTAL/W0.4/coverage_{S}.json", section=sec)
            ft = R.cell(("Cov", STOK[S], PH[ph], "KeptPct"), fr, fpct(fr), stat="share kept", src=f"REBUTTAL/W0.4/coverage_{S}.json", section=sec)
            pm = c["per_note_kept_frac_median"][ph] if c else None
            R.add(("Cov", STOK[S], PH[ph], "PerNoteMedian"), pm, fnum(pm, 2), stat="per-note median of the kept share", src=f"REBUTTAL/W0.4/coverage_{S}.json", section=sec)
            z = c["notes_with_zero_kept"][ph] if c else None
            R.add(("Cov", STOK[S], PH[ph], "ZeroNotes"), z, fint(z), stat="training notes with no kept event", src=f"REBUTTAL/W0.4/coverage_{S}.json", section=sec)
            if S == "Qwen3-4B":
                row.append(fint(te) if te is not None else PEND)
            row.append(f"{kt} ({ft})")
        body.append(row)
    body.append("mid")
    body.append(("panel", r"\textit{Knock-in denominator: share of events above the 1-nat range gate (all-heads minus corrupted margin), per cell family}", 5))
    gate_rows = [("teacher, full inventory (HD-001)", A / "HD-001", "TeacherFull"), ("teacher, shortlist (HD-002)", A / "HD-002", "TeacherShort"),
                 (r"\qwenfour{} base", A / "M6-Qwen3-4B__base", "QwenBase"), (r"\qwenfour{} \mistill{} s0", A / "M6-Qwen3-4B__mech__s0", "QwenMistill"),
                 (r"\qwenfour{} \vanillakd{} (bf16) s0", A / "M6-Qwen3-4B__vanilla_bf16__s0", "QwenVanillaBf"), (r"\qwenfour{} \vanillakd{} (fp32) s0", A / "M6-Qwen3-4B__vanilla__s0", "QwenVanilla"),
                 (r"\smol{} base", A / "M6-SmolLM3-3B__base", "SmolBase"), (r"\smol{} \mistill{} s0", A / "M6-SmolLM3-3B__mech__s0", "SmolMistill"),
                 (r"\smol{} \vanillakd{} (bf16) s0", A / "M6-SmolLM3-3B__vanilla_bf16__s0", "SmolVanillaBf"), (r"\smol{} \vanillakd{} (fp32) s0", A / "M6-SmolLM3-3B__vanilla__s0", "SmolVanilla")]
    for lab, d, tok in gate_rows:
        f2 = jload(d / "faithfulness2.json")
        row = [lab, ""]
        for ph in ("P1", "P2", "P2C"):
            u = dig(f2, ph, "donor", "usable_frac")
            row.append(R.cell(("Gate", tok, PH[ph]), u, fnum(u, 2), stat="share of events above the 1-nat range gate", src=f"{d.name}/faithfulness2.json donor.usable_frac", section=sec))
        body.append([row[0], r"\multicolumn{2}{c}{\Pone{} %s}" % row[2], r"\Ptwo{} %s" % row[3], r"\Ptwoc{} %s" % row[4]])
    T["tab_coverage.tex"] = pn.tabular(
        "@{}l c cc c@{}",
        [r" & teacher & \qwenfour{} kept & \smol{} kept & \\", r"Event & events & (share) & (share) & \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
        note="App. H coverage table (tab:app-coverage). Top: event_coverage.py over DT-001/targets_mech_dtk (493 training notes), the\n"
             "student tokenizer in the mode the runs used (SmolLM3-3B token, Qwen3-4B char = the teacher's). Bottom: faithfulness2.json\n"
             "donor.usable_frac per cell (events whose all-heads minus corrupted margin exceeds 1 nat).")
    # aligned-subset M4 (events both tokenizers realize), mirroring m4_paired --aligned-with
    def pn_aligned(cell, other, kind="P2C", k=40):
        d = A / f"M6-{cell}"
        return pn.m4_paired.per_note(d, kind, k, "global", 1.0, aligned=A / f"M6-{other}") if d.is_dir() else None
    al = {}
    for S, other in (("SmolLM3-3B", "Qwen3-4B__base"), ("Qwen3-4B", "SmolLM3-3B__base")):
        for ref, rtok in (("vanilla", "Vanilla"), ("vanilla_bf16", "VanillaBf")):
            pairs = matched_pairs(S, "mech", ref)
            pts = [(pn_aligned(a, other), pn_aligned(b, other)) for a, b in pairs]
            if not pts or any(x is None or y is None for x, y in pts):
                reg_cluster(("Aligned", STOK[S], "MistillVs" + rtok, "PTwoC", "Cluster"), None, sec, "", f"aligned {S} vs {ref}")
                continue
            r = cluster(pts, sign_p)
            reg_cluster(("Aligned", STOK[S], "MistillVs" + rtok, "PTwoC", "Cluster"), r, sec, f"m4_paired --aligned-with M6-{other} (events both tokenizers realize), M6-{S}__mech__s* vs M6-{S}__{ref}__s*", f"aligned {S} vs {ref}")
            pooled = [x[n] - y[n] for x, y in pts for n in sorted(set(x) & set(y))]
            w, l = sum(1 for v in pooled if v > 0), sum(1 for v in pooled if v < 0)
            toks = ("Aligned", STOK[S], "MistillVs" + rtok, "PTwoC")
            R.add(toks + ("Delta",), float(np.median(pooled)), fsgn(float(np.median(pooled))), stat="pooled note-pairs, median difference (aligned subset)", src="m4_paired --aligned-with mirror", section=sec)
            R.add(toks + ("Higher",), w, str(w), stat="note-pairs higher", section=sec)
            R.add(toks + ("Lower",), l, str(l), stat="note-pairs lower", section=sec)
            R.add(toks + ("P",), sign_p(max(w, l), w + l), fp(sign_p(max(w, l), w + l)), stat="two-sided sign test", section=sec)
            ma = float(np.mean([v for x, _ in pts for v in x.values()])); mb = float(np.mean([v for _, y in pts for v in y.values()]))
            R.add(toks + ("MeanA",), ma, fnum(ma), stat="MEAN over notes and seeds of MISTILL's per-note recovery on the aligned subset", section=sec)
            R.add(toks + ("MeanB",), mb, fnum(mb), stat="the same for the reference", section=sec)
            al[(S, ref)] = r
    for cell, tok in (("SmolLM3-3B__mech__s0", "SmolMistillSZero"), ("SmolLM3-3B__base", "SmolBase")):
        x = pn_aligned(cell, "Qwen3-4B__base")
        v = float(np.mean(list(x.values()))) if x else None
        R.add(("Aligned", tok, "PTwoC", "KiFortyMean"), v, fnum(v), stat="mean over notes of the per-note recovery, aligned subset", src=f"M6-{cell} (aligned with M6-Qwen3-4B__base)", section=sec)
        R.add(("Aligned", tok, "PTwoC", "Notes"), len(x) if x else None, str(len(x)) if x else None, stat="notes with an aligned event", section=sec)

    # ================================================================== W0.7: contribution-proxy faithfulness
    sec = "Faithfulness of the interaction term's contribution proxy c to exact single-head effects (W0.7; REBUTTAL/W0.7/proxy_faithfulness.json)"
    px = jload(REB / "W0.7/proxy_faithfulness.json")
    if px:
        src = "REBUTTAL/W0.7/proxy_faithfulness.json (proxy_faithfulness.py over HD-001 attr.npz / exact2.npz)"
        R.add(("Proxy", "Events"), px["n_events"], fint(px["n_events"]), stat="P2C events with exact single-head patches", src=src, section=sec)
        R.add(("Proxy", "Notes"), px["n_notes"], str(px["n_notes"]), stat="notes", src=src, section=sec)
        R.add(("Proxy", "Heads"), px["n_heads_pooled"], fint(px["n_heads_pooled"]), stat="heads with >= 10 patched events (pooled correlation)", src=src, section=sec)
        for q, qt in (("c", "C"), ("mc", "MC"), ("A", "A")):
            sg = -1.0 if q == "A" else 1.0      # the JSON correlates raw A; the paper's first-order importance is -A (read_knockin.py), so its sign flips
            for st, stt in (("spearman", "Spearman"), ("pearson", "Pearson")):
                v = sg * px["per_event_median"][f"{st}_{q}"]
                R.add(("Proxy", qt, stt, "Event"), v, fsgn(v, 2), stat=f"median over events of the per-event {stt} across patched heads, against exact importance" + (" (first-order importance = -A)" if q == "A" else ""), src=src, section=sec)
                iq = sorted(sg * x for x in px["per_event_iqr"][f"{st}_{q}"])
                R.add(("Proxy", qt, stt, "Event", "IqrLo"), iq[0], fsgn(iq[0], 2), stat="IQR low", src=src, section=sec)
                R.add(("Proxy", qt, stt, "Event", "IqrHi"), iq[1], fsgn(iq[1], 2), stat="IQR high", src=src, section=sec)
                v = sg * px["pooled_over_events"][f"{st}_{q}"]
                R.add(("Proxy", qt, stt, "Pooled"), v, fsgn(v, 2), stat=f"{stt} across heads of the event-pooled means" + (" (first-order importance = -A)" if q == "A" else ""), src=src, section=sec)
        for q, qt in (("mc", "MC"), ("A", "A")):
            v = px["per_event_median"][f"sign_agree_{q}"]
            R.add(("Proxy", qt, "SignAgree"), v, fnum(v, 2), stat="median per-event sign agreement with exact importance", src=src, section=sec)
        v = px["per_event_median"]["abs_ratio_DLA_over_I"]
        R.add(("Proxy", "AbsRatio"), v, fnum(v, 2), stat="median |DLA| / median |exact effect| per event (median over events)", src=src, section=sec)
        for h in px["top_heads"]:
            if h["n"] >= 1000:
                ht = pn.head_tok(h["head"])
                R.add(("Proxy", "Head", ht, "I"), h["I"], fnum(h["I"], 2), stat="pooled exact importance (nats)", src=src, section=sec)
                R.add(("Proxy", "Head", ht, "C"), h["c"], fnum(h["c"], 2), stat="pooled c", src=src, section=sec)
                R.add(("Proxy", "Head", ht, "MC"), h["mc"], fnum(h["mc"], 2), stat="pooled m*c", src=src, section=sec)

    # ================================================================== W0.8: retriever-only reference rows
    sec = "Retriever-only reference rows (W0.8; REBUTTAL/W0.8/retriever_rows.json): the RT-003 shortlist cut at k as the prediction, 150 test notes"
    rt = jload(REB / "W0.8/retriever_rows.json")
    body = []
    for key, lab, tok in (("top5", "retriever top-5", "Five"), ("top10", "retriever top-10", "Ten"), ("top20", "retriever top-20", "Twenty"),
                          ("top1000", "retriever top-1{,}000", "Thousand"), ("shortlist", "the shortlist (the prompt's candidate block)", "Shortlist")):
        r = dig(rt, "rows", key) or {}
        base = ("Retriever", "Top" + tok) if tok != "Shortlist" else ("Retriever", "Shortlist")
        src = "REBUTTAL/W0.8/retriever_rows.json (retriever_rows.py; scorer = mistill.metrics as eval_student.py)"
        cells_ = [lab]
        for met, mt, d in (("mean_pred_len", "Len", 0), ("micro_f1", "MicroF", 3), ("micro_p", "MicroP", 3), ("micro_r", "MicroR", 3), ("macro_f1", "MacroF", 3),
                           ("P@8", "PEight", 3), ("P@15", "PFifteen", 3), ("PSP@15", "PSPFifteen", 3), ("recall_pooled", "Recall", 3)):
            v = r.get(met)
            cells_.append(R.cell(base + (mt,), v, (fint(v) if d == 0 else fnum(v, d)), stat=f"{met} of the cut-off as the prediction (150 test notes)", src=src, section=sec))
        body.append(cells_)
    R.add(("Retriever", "ShortlistReproduced"), dig(rt, "shortlist_reproduced", 0), str(dig(rt, "shortlist_reproduced", 0)), stat="notes whose re-run shortlist equals the stored one exactly (of 150)", src="REBUTTAL/W0.8/retriever_rows.json", section=sec)
    R.add(("Retriever", "ShortlistJaccardMedian"), dig(rt, "shortlist_jaccard", "median"), fnum(dig(rt, "shortlist_jaccard", "median"), 4), stat="median Jaccard of the re-run shortlist against the stored one", src="REBUTTAL/W0.8/retriever_rows.json", section=sec)
    T["tab_retriever.tex"] = pn.tabular(
        "@{}l r cccc ccc c@{}",
        [r"Prediction & length & \microf & micro-P & micro-R & \macrof & P@8 & P@15 & \pspfifteen & recall \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
        note="App. K retriever reference rows (tab:app-retriever). retriever_rows.py: the RT-003 retriever (linear + dense RRF) re-run on\n"
             "the 150 test notes; the first k codes (or the whole category-completed shortlist) as the prediction, scored with the paper's\n"
             "scorer; recall = pooled recall of the gold codes.")

    # ================================================================== W0.9: split-half stability of the discovery
    sec = "Split-half stability of the head discovery (W0.9; REBUTTAL/W0.9/split_half_HD-00{1,2}.json): 200 patient-level splits"
    body = []
    for run, rtok, lab in (("HD-002", "HDTwo", "shortlist (HD-002; the sets the students were supervised with)"), ("HD-001", "HDOne", "full inventory (HD-001)")):
        sh = jload(REB / f"W0.9/split_half_{run}.json")
        src = f"REBUTTAL/W0.9/split_half_{run}.json (split_half_ranking.py)"
        if sh:
            R.add(("SplitHalf", rtok, "Splits"), sh["splits"], str(sh["splits"]), stat="random patient-level splits", src=src, section=sec)
        body.append(("panel", r"\textit{%s}" % lab, 6))
        for ph in ("P1", "P2", "P2C"):
            k = dig(sh, "kinds", ph) or {}
            row = [{"P1": r"\Pone", "P2": r"\Ptwo", "P2C": r"\Ptwoc"}[ph]]
            v = dig(k, "spearman_halves", "median")
            row.append(R.cell(("SplitHalf", rtok, PH[ph], "Spearman"), v, fnum(v, 2), stat="median over splits of the Spearman correlation of I_c between the halves (1,600 heads)", src=src, section=sec))
            for kk, kt in (("8", "TopEight"), ("16", "TopSixteen"), ("40", "TopForty")):
                v = dig(k, "top_overlap_halves", kk, "median")
                row.append(R.cell(("SplitHalf", rtok, PH[ph], kt), v, fint(v), stat=f"median top-{kk} overlap between the halves", src=src, section=sec))
            v = dig(k, "top_overlap_with_full", "40", "median")
            row.append(R.cell(("SplitHalf", rtok, PH[ph], "TopFortyFull"), v, fnum(v, 1), stat="median top-40 overlap of a half with the full ranking", src=src, section=sec))
            body.append(row)
            if ph == "P2C" and run == "HD-001" and k.get("exact_P2C"):
                e = k["exact_P2C"]
                R.add(("SplitHalf", "Exact", "Nominees"), e["n_nominees"], str(e["n_nominees"]), stat="nominee heads with an exact value on >= 90% of the notes in both halves", src=src, section=sec)
                R.add(("SplitHalf", "Exact", "Spearman"), e["spearman_halves_exact"]["median"], fnum(e["spearman_halves_exact"]["median"], 2), stat="median Spearman between the halves' exact rankings", src=src, section=sec)
                for kk, kt in (("8", "Eight"), ("16", "Sixteen")):
                    R.add(("SplitHalf", "Exact", "CrossfitContrast" + kt), e["crossfit_ratio_by_contrast"][kk]["median"], fnum(e["crossfit_ratio_by_contrast"][kk]["median"], 2),
                          stat=f"exact importance on half B of the top-{kk} chosen on half A by the contrast ranking, as a share of B's own top-{kk}", src=src, section=sec)
                    R.add(("SplitHalf", "Exact", "CrossfitExact" + kt), e["crossfit_ratio_by_exact"][kk]["median"], fnum(e["crossfit_ratio_by_exact"][kk]["median"], 2),
                          stat=f"the same with A's exact ranking", src=src, section=sec)
                    R.add(("SplitHalf", "Exact", "Overlap" + kt), e["top_overlap_exact_halves"][kk]["median"], fint(e["top_overlap_exact_halves"][kk]["median"]), stat=f"median exact top-{kk} overlap between the halves", src=src, section=sec)
    T["tab_splithalf.tex"] = pn.tabular(
        "@{}l c ccc c@{}",
        [r"Phase & Spearman (1{,}600 heads) & top-8 & top-16 & top-40 & half vs full top-40 \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
        note="App. D split-half table (tab:app-splithalf). split_half_ranking.py: 200 random splits of the 94 patients; the contrast\n"
             "ranking I_kind - I_NULL on each half (merged exact / first-order, as the paper's discovery); medians over splits.")

    # ================================================================== W1.2 (+ W1.1): the fp32 lambda sweep
    sec = "fp32 lambda re-selection (W1.2; DT-001/eval/<fp32 lambda arms> val and test cells, M6-<arm>/, M6probe-*, REBUTTAL/W1.2/paired_test_*.json)"
    sw = {}
    for lam, lt in LAM:
        arm = LAM_ARM[lam]
        val_dir = A / "DT-001/eval" / (f"Qwen3-4B__{arm}__s0" if lam != "0.1" else "Qwen3-4B__mech_fp32__s0_val")
        test_dir = A / "DT-001/eval" / (f"Qwen3-4B__{arm}__s0_test" if lam != "0.1" else "Qwen3-4B__mech_fp32__s0")
        vr = pn.read_dt.load_run(val_dir); tr = pn.read_dt.load_run(test_dir)
        vr = vr[0] if vr else {}; tr = tr[0] if tr else {}
        sw[lam] = dict(val=vr, test=tr)
        for split, rr in (("Val", vr), ("Test", tr)):
            for met, mt, d in (("micro_f1", "MicroF", 3), ("macro_f1", "MacroF", 3), ("PSP@15", "PSP", 3), ("answer_valid_rate", "Valid", 2), ("hit_cap_rate", "HitCap", 2),
                               ("M1_P1", "MOnePOne", 3), ("M1_P2", "MOnePTwo", 3), ("M1_P2C", "MOnePTwoC", 3), ("LAS", "LAS", 3)):
                v = rr.get(met)
                v = v if pn.isnum(v) else None
                R.add(("Sweep", lt, split, mt), v, fnum(v, d) if v is not None else None, stat=f"fp32 MISTILL lambda {lam}, seed 0, {split.lower()} notes",
                      src=f"eval dir {(val_dir if split == 'Val' else test_dir).name}", desc=f"sweep {lam} {split} {met}", section=sec,
                      na=(split == "Val" and met == "LAS"))   # the validation evals carry no LAS (task + M1 only, by design)
    # the selection rule (select_lambda.py --fp32): highest val micro-F1, ties within 0.004 broken by M1 P2C
    best = None
    for lam, lt in LAM:
        v = sw[lam]["val"]
        if not pn.isnum(v.get("micro_f1")):
            continue
        if best is None or v["micro_f1"] > sw[best]["val"]["micro_f1"] + 0.004 or (abs(v["micro_f1"] - sw[best]["val"]["micro_f1"]) <= 0.004 and v.get("M1_P2C", 0) > sw[best]["val"].get("M1_P2C", 0)):
            best = lam
    R.add(("Sweep", "Selected"), best, best, stat="lambda selected by select_lambda.py's rule (highest val micro-F1; ties within 0.004 broken by M1 P2C)", src="DT-001/eval val cells", section=sec)
    if best != "0.01":
        LOG.warn(f"fp32 lambda selection mirror picked {best}, the memo (select_lambda.py --fp32) picked 0.01")
    # own heads per lambda (standard cells) and the paired reads vs fp32 CoT-KD s0-s2 (pooled + clustered), vs bf16 MISTILL s0, vs lambda 0.1 s0
    for lam, lt in LAM:
        arm = LAM_ARM[lam]
        cell = f"Qwen3-4B__{arm}__s0"
        if not own.m4(cell):
            LOG.warn(f"no own-heads cell M6-{cell}")
            continue
        c = pn.register_own(own, "Qwen3-4B", arm, 0, sec) if arm not in ("mech_fp32",) else None
        for ph in ("P2C", "P1"):
            for k in (40, 8):
                pairs = [(cell, f"Qwen3-4B__vanilla__s{s}") for s in (0, 1, 2)]
                r = own_cluster(pairs, ph, k)
                reg_cluster(("Sweep", lt, PH[ph]) + (("KiEight",) if k == 8 else ()) + ("VsVanilla", "Cluster"), r, sec, f"M6-{cell} vs M6-Qwen3-4B__vanilla__s0-2 (k = {k})", f"sweep {lam} {ph} k{k} vs fp32 CoT-KD")
                for ref, rtok in (("Qwen3-4B__mech__s0", "VsMistillSZero"), ("Qwen3-4B__mech_fp32__s0", "VsLPointOne"), ("Qwen3-4B__vanilla_bf16__s0", "VsVanillaBfSZero")):
                    if ref == cell:
                        continue
                    got = own.pair([(cell, ref)], ph, k)
                    rr = got[0][0] if got else None
                    toks = ("Sweep", lt, PH[ph]) + (("KiEight",) if k == 8 else ()) + (rtok,)
                    pn.m4_pair_register(toks, rr, f"sweep {lam} {ph} k{k} {rtok}", sec, src=f"m4_paired mirror (M6-{cell} vs M6-{ref})")
        for ph in ("P2C", "P1"):
            r = m2_cluster([(cell, f"Qwen3-4B__vanilla__s{s}") for s in (0, 1, 2)], ph)
            reg_cluster(("Sweep", lt, "MTwo", PH[ph], "VsVanilla", "Cluster"), r, sec, f"readside.json per_note_lift (M6-{cell} vs fp32 CoT-KD s0-2)", f"sweep {lam} M2 {ph}")
    # the ranking-boundary probe (L35H26 moved into rank 8)
    for lam, lt, pd in (("0.01", "LPointZeroOne", "M6probe-Qwen3-4B__mech_fp32_l0.01__s0"), ("0.1", "LPointOne", "M6probe-Qwen3-4B__mech_fp32__s0")):
        j = pn.read_m4.load(A / pd)
        v = pn.read_m4.cell(j[0], "P2C", "knockin", 8, "global") if j else None
        R.add(("Sweep", lt, "Probe", "KiEight"), v, fnum(v), stat="P2C knock-in at k = 8 with L35H26 moved into rank 8 of the arm's own ranking (median over notes)", src=f"{pd}/faithfulness2.json", section=sec)
        pr = pn.m4_paired.per_note(A / pd, "P2C", 8, "global", 1.0) if (A / pd).is_dir() else None
        if pr:
            pairs = [(pr, own.per_note(f"Qwen3-4B__vanilla__s{s}", "P2C", 8)) for s in (0, 1, 2)]
            reg_cluster(("Sweep", lt, "Probe", "KiEight", "VsVanilla", "Cluster"), cluster(pairs, sign_p) if all(b for _, b in pairs) else None, sec, f"{pd} vs M6-Qwen3-4B__vanilla__s0-2", f"probe {lam}")
            own_pn = own.per_note(f"Qwen3-4B__{LAM_ARM[lam]}__s0", "P2C", 8)
            if own_pn:
                rr = cluster([(pr, own_pn)], sign_p)
                reg_cluster(("Sweep", lt, "Probe", "KiEight", "VsOwn", "Cluster"), rr, sec, f"{pd} vs its own-ranking cell", f"probe {lam} vs own")
    # rank of L35H26 in each arm's own P2C ranking
    for lam, lt in LAM:
        hs = jload(A / f"HD-S-Qwen3-4B__{LAM_ARM[lam]}__s0" / "head_sets_contrast.json")
        rk = (hs["P2C"]["ranking_contrast"].index("L35H26") + 1) if hs and "L35H26" in hs["P2C"]["ranking_contrast"] else None
        R.add(("Sweep", lt, "RankLThirtyFiveHTwentySix"), rk, fint(rk), stat="rank of L35H26 in the arm's own first-order P2C contrast ranking", src=f"HD-S-Qwen3-4B__{LAM_ARM[lam]}__s0/head_sets_contrast.json", section=sec)
    for cell, tok in (("Qwen3-4B__mech__s0", "MistillSZero"), ("Qwen3-4B__vanilla__s0", "VanillaSZero"), ("Qwen3-4B__vanilla_bf16__s0", "VanillaBfSZero")):
        hs = jload(A / f"HD-S-{cell}" / "head_sets_contrast.json")
        rk = (hs["P2C"]["ranking_contrast"].index("L35H26") + 1) if hs and "L35H26" in hs["P2C"]["ranking_contrast"] else None
        R.add(("Sweep", tok, "RankLThirtyFiveHTwentySix"), rk, fint(rk), stat="rank of L35H26 in the arm's own P2C ranking", src=f"HD-S-{cell}/head_sets_contrast.json", section=sec)
    # per-CoT-KD-seed task differences of the selected lambda (W1.2 paired_test JSON; corpus and per-note)
    for lam, lt in (("0.01", "LPointZeroOne"), ("0.03", "LPointZeroThree"), ("1", "LOne")):
        pt = jload(REB / f"W1.2/paired_test_l{lam}.json")
        for ref, v in (pt or {}).get("refs", {}).items():
            m = re.match(r"Qwen3-4B__([a-z0-9_.]+?)__s(\d+)(_test)?$", ref)
            if not m or m.group(1) not in pn.ARM_TOK and m.group(1) not in LAM_ARM.values():
                continue
            rt_ = pn.ARM_TOK.get(m.group(1), m.group(1)) + "S" + words(int(m.group(2)))
            toks = ("Sweep", lt, "Task", "Vs" + rt_)
            src = f"REBUTTAL/W1.2/paired_test_l{lam}.json (w12_paired_test.py)"
            R.add(toks + ("NoteDelta",), v["note_delta_mean"], fsgn(v["note_delta_mean"]), stat="mean per-note F1 difference", src=src, section=sec)
            R.add(toks + ("NoteLo",), v["note_ci"][0], fsgn(v["note_ci"][0]), stat="paired bootstrap 95% CI low", src=src, section=sec)
            R.add(toks + ("NoteHi",), v["note_ci"][1], fsgn(v["note_ci"][1]), stat="high", src=src, section=sec)
            R.add(toks + ("CorpusDelta",), v["corpus_delta"], fsgn(v["corpus_delta"]), stat="corpus-level micro-F1 difference", src=src, section=sec)
            R.add(toks + ("CorpusLo",), v["corpus_ci"][0], fsgn(v["corpus_ci"][0]), stat="bootstrap-over-notes 95% CI low", src=src, section=sec)
            R.add(toks + ("CorpusHi",), v["corpus_ci"][1], fsgn(v["corpus_ci"][1]), stat="high", src=src, section=sec)
            R.add(toks + ("Higher",), v["higher"], str(v["higher"]), stat="notes higher", src=src, section=sec)
            R.add(toks + ("Lower",), v["lower"], str(v["lower"]), stat="notes lower", src=src, section=sec)
            R.add(toks + ("WilcoxonP",), v["wilcoxon_p"], fp(v["wilcoxon_p"]), stat="Wilcoxon p", src=src, section=sec)
    # the sweep table
    def sv(lt, split, mt):
        it = R.items.get(f"Sweep.{lt}.{split}.{mt}")
        return PEND if it is None or it["pending"] else it["text"]
    def own_cell(lam, ph, k, rand=True):
        arm = LAM_ARM[lam]
        key = ".".join(pn.own_tokens("Qwen3-4B", arm, 0) + (PH[ph], "Ki" + words(k)))
        it = R.items.get(key)
        if it is None or it["pending"]:
            return PEND
        if not rand:
            return it["text"]
        rr = R.items.get(key + ".Rand")
        return pn.with_rand(it["text"], rr["text"] if rr else "?")
    def m2_cell(lam, ph):
        key = ".".join(pn.own_tokens("Qwen3-4B", LAM_ARM[lam], 0) + ("MTwo", PH[ph], "Lift"))
        it = R.items.get(key); rr = R.items.get(key + "Rand")
        return PEND if it is None or it["pending"] else pn.with_rand(it["text"], rr["text"] if rr else "?")
    def paired_cell(lt, ph, k):
        key = f"Sweep.{lt}.{PH[ph]}" + (".KiEight" if k == 8 else "") + ".VsVanilla.Cluster"
        it = R.items.get(key + ".Delta")
        if it is None or it["pending"]:
            return PEND
        return r"\genstackiii{%s}{%s/%s}{$p$ %s}" % (it["text"], R.items[key + ".Higher"]["text"], R.items[key + ".Lower"]["text"], R.items[key + ".P"]["text"])
    def task_cell(lam):
        at = pn.ARM_TOK[LAM_ARM[lam]]
        it = R.items.get(f"Qwen.{at}.MicroF.VsVanilla.Delta")
        if it is None or it["pending"]:
            return PEND
        return r"\pci{%s}{%s}{%s}" % (it["text"], R.items[f"Qwen.{at}.MicroF.VsVanilla.Lo"]["text"], R.items[f"Qwen.{at}.MicroF.VsVanilla.Hi"]["text"])
    hdr = [r"$\lambda_{\mathrm{P1}}=\lambda_{\mathrm{P2}}$ & " + " & ".join(("0.01 (ext.)" if lam == "0.01" else ("0.1 (submitted)" if lam == "0.1" else lam)) for lam, _ in LAM) + r" \\"]
    body = [("panel", r"\textit{Selection on the 100 validation notes (one seed)}", 6),
            [r"\microf"] + [sv(lt, "Val", "MicroF") for _, lt in LAM],
            [r"M1 \Ptwoc"] + [sv(lt, "Val", "MOnePTwoC") for _, lt in LAM],
            ["valid / cap"] + [f"{sv(lt, 'Val', 'Valid')} / {sv(lt, 'Val', 'HitCap')}" for _, lt in LAM],
            "mid", ("panel", r"\textit{150 test notes (not used for selection)}", 6),
            [r"\microf"] + [sv(lt, "Test", "MicroF") for _, lt in LAM],
            [r"$\Delta$ \microf{} vs fp32 \vanillakd{} [95\% CI]"] + [task_cell(lam) for lam, _ in LAM],
            [r"M1 \Ptwoc"] + [sv(lt, "Test", "MOnePTwoC") for _, lt in LAM],
            ["valid / cap"] + [f"{sv(lt, 'Test', 'Valid')} / {sv(lt, 'Test', 'HitCap')}" for _, lt in LAM],
            "mid", ("panel", r"\textit{Own heads (150 test notes; median over notes, random floor in parentheses)}", 6),
            [r"\Ptwoc{} knock-in, $k=40$"] + [own_cell(lam, "P2C", 40) for lam, _ in LAM],
            [r"\quad vs fp32 \vanillakd{} s0--2, note-clustered"] + [paired_cell(lt, "P2C", 40) for _, lt in LAM],
            [r"\Ptwoc{} knock-in, $k=8$"] + [own_cell(lam, "P2C", 8) for lam, _ in LAM],
            [r"\quad vs fp32 \vanillakd{} s0--2, note-clustered"] + [paired_cell(lt, "P2C", 8) for _, lt in LAM],
            [r"\quad rank of \head{35}{26} in the own ranking"] + [R.items[f"Sweep.{lt}.RankLThirtyFiveHTwentySix"]["text"] if not R.items[f"Sweep.{lt}.RankLThirtyFiveHTwentySix"]["pending"] else PEND for _, lt in LAM],
            [r"\Pone{} knock-in, $k=40$ / $k=8$"] + [f"{own_cell(lam, 'P1', 40, False)} / {own_cell(lam, 'P1', 8, False)}" for lam, _ in LAM],
            [r"M2 lift, \Ptwoc{} / \Pone"] + [f"{m2_cell(lam, 'P2C')} / {m2_cell(lam, 'P1')}" for lam, _ in LAM]]
    T["tab_fpsweep.tex"] = pn.tabular("@{}l ccccc@{}", hdr, body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                      note="App. H fp32 lambda sweep (tab:app-fpsweep). Val cells: DT-001/eval/Qwen3-4B__mech_fp32_l<L>__s0 and __mech_fp32__s0_val\n"
                                           "(read_dt.load_run); test cells: the _test evals (lambda 0.1: the submitted fp32 MISTILL seed 0); task delta: read_dt.py paired vs the three\n"
                                           "fp32 CoT-KD seeds (seed-averaged per note); own heads: M6-<arm>/ via read_m4.py / read_mech.py; paired lines: the note-clustered\n"
                                           "m4_paired mirror against fp32 CoT-KD seeds 0-2 (median; notes higher/lower; sign test). Rank of L35H26: HD-S-<arm>/head_sets_contrast.json.")
    F["sweep"] = {lam: {"val_micro_f1": sw[lam]["val"].get("micro_f1"), "test_micro_f1": sw[lam]["test"].get("micro_f1")} for lam, _ in LAM}
    run2(pn, A, out, T, F, evals, dt, own, locals())


# continued in run2 (written below, same module)


def run2(pn, A: Path, out: Path, T: dict, F: dict, evals, dt: dict, own, ctx: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, fpct, words = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.fpct, pn.words
    PEND, NA, dig, jload = pn.PEND, pn.NA, pn.dig, pn.jload
    PH, STOK = pn.PH_TOK, pn.STOK
    sign_p = pn.read_mech.sign_p
    REB = A / "REBUTTAL"
    reg_cluster, own_cluster, m2_cluster, matched_pairs, seeds_of, cl_cell = (ctx[k] for k in ("reg_cluster", "own_cluster", "m2_cluster", "matched_pairs", "seeds_of", "cl_cell"))

    def pair_reg(S, a, b, kind, k=40, sec=""):
        """one paired row A - B (m4_paired mirror) under pair_tokens, at k = 40 or 8"""
        ca, cb = (f"{S}__base" if a == "base" else f"{S}__{a}"), (f"{S}__base" if b == "base" else f"{S}__{b}")
        got = own.pair([(ca, cb)], kind, k)
        return pn.m4_pair_register(pn.pair_tokens(S, a, b, kind, k), got[0][0] if got else None, f"{S} {a} - {b} {kind} k{k}", sec,
                                   src=f"m4_paired mirror (M6-{ca} vs M6-{cb}, k = {k})")

    def m2_pair_reg(S, a, b, kind, sec):
        r = m2_cluster([(f"{S}__{a}", f"{S}__{b}")], kind)
        toks = ("PairMTwo", STOK[S], pn.ARM_TOK[pn.split_cell(a)[0]]) + (("S" + words(pn.split_cell(a)[1]),) if pn.split_cell(a)[1] is not None else ()) \
            + ("Vs", pn.ARM_TOK[pn.split_cell(b)[0]]) + (("S" + words(pn.split_cell(b)[1]),) if pn.split_cell(b)[1] is not None else ()) + (PH[kind],)
        return reg_cluster(toks, r, sec, f"readside.json per_note_lift (M6-{S}__{a} vs M6-{S}__{b})", f"M2 {a} - {b} {kind}")

    # ================================================================== W2.1 / W2.3 / S2-F / W2.2: the training controls
    sec = "Training controls (W2.1 event-weighted CoT-KD, W2.3 uniform attention, S2-F no window, W2.2 fixed-pool RandHeads): paired own-heads reads (M6-<arm>/)"
    S = "Qwen3-4B"
    for a in ("vanilla_evw4_t1__s0", "mech_uniform_t1__s0", "mech_nowindow_t1__s0"):
        for b in ("mech__s0", "vanilla_bf16__s0", "mech_randheads_t1__s0", "mech_attnonly_t1__s0", "base"):
            for kind in ("P2C", "P1"):
                for k in (40, 8):
                    pair_reg(S, a, b, kind, k, sec)
        for b in ("mech__s0", "vanilla_bf16__s0", "mech_randheads_t1__s0", "mech_attnonly_t1__s0"):
            for kind in ("P2C", "P1"):
                m2_pair_reg(S, a, b, kind, sec)
    for kind in ("P2C", "P1"):
        m2_pair_reg(S, "mech_attnonly_t1__s0", "mech__s0", kind, sec)
    # top-40 overlap of each control's own P2C ranking with MISTILL s0's
    hm = jload(A / "HD-S-Qwen3-4B__mech__s0/head_sets_contrast.json")
    for a in ("mech_uniform_t1__s0", "mech_attnonly_t1__s0", "mech_randheads_t1__s0", "vanilla_bf16__s0", "mech_nowindow_t1__s0", "vanilla_evw4_t1__s0"):
        h = jload(A / f"HD-S-Qwen3-4B__{a}/head_sets_contrast.json")
        for k, kt in ((40, "Forty"), (8, "Eight")):
            ov = len(set(h["P2C"]["ranking_contrast"][:k]) & set(hm["P2C"]["ranking_contrast"][:k])) if h and hm else None
            arm, s = pn.split_cell(a)
            R.add(("Overlap", STOK[S], pn.ARM_TOK[arm], "S" + words(s), "VsMistillSZero", "PTwoC", "Top" + kt), ov, fint(ov), stat=f"own P2C top-{k} shared with MISTILL s0's own top-{k}", src=f"HD-S-Qwen3-4B__{a}/head_sets_contrast.json", section=sec)
    # W2.2: pool fixed vs pool varied, and MISTILL - RandHeads over the four runs
    for kind in ("P2C", "P1", "P2"):
        for k in (40, 8):
            pair_reg(S, "mech_randheads_pool0_t1__s2", "mech_randheads_pool0_t1__s1", kind, k, sec)
            for a in ("mech_randheads_pool0_t1__s1", "mech_randheads_pool0_t1__s2"):
                pair_reg(S, a, "mech_randheads_t1__s0", kind, k, sec)
                pair_reg(S, a, "mech_randheads_t1__s1", kind, k, sec)
            pair_reg(S, "mech__s1", "mech_randheads_pool0_t1__s1", kind, k, sec)
            pair_reg(S, "mech__s2", "mech_randheads_pool0_t1__s2", kind, k, sec)
            pair_reg(S, "mech__s1", "mech_randheads_t1__s1", kind, k, sec)
            pair_reg(S, "mech__s0", "mech_randheads_t1__s0", kind, k, sec)
            four = [(f"{S}__mech__s0", f"{S}__mech_randheads_t1__s0"), (f"{S}__mech__s1", f"{S}__mech_randheads_t1__s1"),
                    (f"{S}__mech__s1", f"{S}__mech_randheads_pool0_t1__s1"), (f"{S}__mech__s2", f"{S}__mech_randheads_pool0_t1__s2")]
            reg_cluster(("Pool", "Qwen", "MistillVsRandHeadsAll", PH[kind]) + (("KiEight",) if k == 8 else ()) + ("Cluster",), own_cluster(four, kind, k), sec,
                        "M6-Qwen3-4B__mech__s* vs the four RandHeads runs (pool A s0, pool B s1, pool 0 s1 and s2), note-clustered", f"MISTILL - RandHeads (4 runs) {kind} k{k}")
    m2_pair_reg(S, "mech_randheads_pool0_t1__s2", "mech_randheads_pool0_t1__s1", "P2C", sec)
    m2_pair_reg(S, "mech_randheads_t1__s1", "mech_randheads_t1__s0", "P2C", sec)

    # ================================================================== W2.4: three SmolLM3-3B MISTILL seeds
    sec = "Three SmolLM3-3B MISTILL seeds (W2.4; M6-SmolLM3-3B__mech__s{0,1,2}): per-note mean over seeds, bootstrap over notes"
    S = "SmolLM3-3B"
    seeds = seeds_of(S, "mech")
    pns = {s: own.per_note(f"{S}__mech__s{s}", "P2C", 40) for s in seeds}
    base_pn = own.per_note(f"{S}__base", "P2C", 40)
    bf_pn = own.per_note(f"{S}__vanilla_bf16__s0", "P2C", 40)
    if all(pns.values()) and base_pn:
        notes = sorted(set.intersection(*[set(v) for v in pns.values()]) & set(base_pn))
        per = np.array([np.mean([pns[s][n] for s in seeds]) for n in notes])
        lo, hi = boot_mean(per)
        src = "M6-SmolLM3-3B__mech__s*/ (m4_paired per-note means; per-note mean over seeds; bootstrap over notes, 10,000 resamples, seed 0)"
        R.add(("Own", "Smol", "Mistill", "ThreeSeed", "PTwoC", "KiForty"), float(per.mean()), fnum(float(per.mean())), stat="mean over notes of the per-note recovery averaged over the three seeds", src=src, section=sec)
        R.add(("Own", "Smol", "Mistill", "ThreeSeed", "PTwoC", "KiForty", "Lo"), lo, fnum(lo), stat="bootstrap-over-notes 95% CI low", src=src, section=sec)
        R.add(("Own", "Smol", "Mistill", "ThreeSeed", "PTwoC", "KiForty", "Hi"), hi, fnum(hi), stat="high", src=src, section=sec)
        R.add(("Own", "Smol", "Mistill", "ThreeSeed", "Seeds"), len(seeds), str(len(seeds)), stat="seeds", src=src, section=sec)
        bm = float(np.mean([base_pn[n] for n in notes]))
        R.add(("Own", "Smol", "Base", "PTwoC", "KiFortyMean"), bm, fnum(bm), stat="mean over notes of the untrained student's per-note recovery", src=src, section=sec)
        R.add(("Own", "Smol", "Mistill", "ThreeSeed", "RatioBase"), per.mean() / bm, fnum(per.mean() / bm, 2), stat="three-seed mean / untrained mean", src=src, section=sec)
        # DT-003 A0 item 10: the estimand Table 3 shows (mean of the three seeds' medians over notes) against the untrained
        # student's median -- one named estimand per sentence; the mean-based pair above keeps its interval.
        med_seed = float(np.mean([np.median([pns[s][n] for n in notes]) for s in seeds]))
        base_med = float(np.median([base_pn[n] for n in notes]))
        R.add(("Own", "Smol", "Mistill", "SeedMean", "RatioBase"), med_seed / base_med, fnum(med_seed / base_med, 2),
              stat="mean of the three seeds' medians over notes / the untrained student's median over notes (Table 3 estimands)", src=src, section=sec)
        R.add(("Own", "Smol", "Mistill", "SeedMean", "PTwoC", "KiFortyRecomputed"), med_seed, fnum(med_seed),
              stat="mean of per-seed medians, recomputed here (must equal the Own.Smol.Mistill.SeedMean cell)", src=src, section=sec)
        R.add(("Own", "Smol", "Base", "PTwoC", "KiFortyMedianRecomputed"), base_med, fnum(base_med),
              stat="untrained median, recomputed here (must equal Own.Smol.Base.PTwoC.KiForty)", src=src, section=sec)
        for s in seeds:
            v = float(np.mean([pns[s][n] for n in notes]))
            R.add(("Own", "Smol", "Mistill", "S" + words(s), "PTwoC", "KiFortyMean"), v, fnum(v), stat="mean over notes of the per-note recovery (this seed)", src=src, section=sec)
            R.add(("Own", "Smol", "Mistill", "S" + words(s), "RatioBase"), v / bm, fnum(v / bm, 2), stat="seed mean / untrained mean", src=src, section=sec)
        if bf_pn:
            bfm = float(np.mean([bf_pn[n] for n in notes if n in bf_pn]))
            R.add(("Own", "Smol", "VanillaBf", "SZero", "PTwoC", "KiFortyMean"), bfm, fnum(bfm), stat="mean over notes, bf16 CoT-KD seed 0", src=src, section=sec)
            R.add(("Own", "Smol", "Mistill", "ThreeSeed", "RatioVanillaBf"), per.mean() / bfm, fnum(per.mean() / bfm, 2), stat="three-seed mean / bf16 CoT-KD mean", src=src, section=sec)
        for a, b in (("mech__s2", "mech__s0"), ("mech__s2", "mech__s1"), ("mech__s1", "mech__s0")):
            pair_reg(S, a, b, "P2C", 40, sec)
            pair_reg(S, a, b, "P2C", 8, sec)
        for s in seeds:
            pair_reg(S, f"mech__s{s}", "vanilla_bf16__s0", "P2C", 40, sec); pair_reg(S, f"mech__s{s}", "vanilla_bf16__s0", "P2C", 8, sec)
            pair_reg(S, f"mech__s{s}", "base", "P2C", 40, sec)
    qs = [own.per_note(f"Qwen3-4B__mech__s{s}", "P2C", 40) for s in (0, 1, 2)]
    if all(qs):
        notes = sorted(set.intersection(*[set(v) for v in qs]))
        means = [float(np.mean([q[n] for n in notes])) for q in qs]
        R.add(("Own", "Qwen", "Mistill", "SeedSpread", "PTwoC", "Mean"), max(means) - min(means), fnum(max(means) - min(means)), stat="max - min over the three Qwen3-4B MISTILL seeds of the mean per-note recovery", src="M6-Qwen3-4B__mech__s*/", section=sec)
    sm = [float(np.mean(list(pns[s].values()))) for s in seeds if pns.get(s)]
    if len(sm) > 1:
        R.add(("Own", "Smol", "Mistill", "SeedSpread", "PTwoC", "Mean"), max(sm) - min(sm), fnum(max(sm) - min(sm)), stat="max - min over the SmolLM3-3B MISTILL seeds of the mean per-note recovery", src="M6-SmolLM3-3B__mech__s*/", section=sec)

    # ================================================================== W3.1: the P2C audit
    sec = "P2C audit (W3.1 + S2-I; REBUTTAL/W3.1/audit_readout.json): what the earlier sibling mentions are, and the reads restricted by type"
    au = jload(REB / "W3.1/audit_readout.json")
    src = "REBUTTAL/W3.1/audit_readout.json (audit_frame.py, read_audit.py; labels by the author)"
    body = []
    if au:
        R.add(("Audit", "N"), au["n_labeled"], str(au["n_labeled"]), stat="labeled events (stratified sample)", src=src, section=sec)
        for key, tok, lab in (("rejected alternative", "Rejected", "rejected alternative"), ("enumeration-list", "Enumeration", "enumeration / list scan"),
                              ("both endorsed", "Both", "both endorsed"), ("other", "Other", "other")):
            c, n, lo, hi = au["type_share_raw"][key]
            w = au["type_share_weighted"][key]
            R.add(("Audit", tok, "Count"), c, str(c), stat=f"items labeled {key} (of {n})", src=src, section=sec)
            R.add(("Audit", tok, "Pct"), c / n, fpct(c / n), stat="raw share", src=src, section=sec)
            R.add(("Audit", tok, "Lo"), lo, fpct(lo), stat="95% CI low (binomial)", src=src, section=sec)
            R.add(("Audit", tok, "Hi"), hi, fpct(hi), stat="95% CI high", src=src, section=sec)
            R.add(("Audit", tok, "Weighted"), w, fpct(w), stat="population-weighted share (eight strata)", src=src, section=sec)
            body.append([lab, f"{c}/{n}", f"{fpct(c / n)} [{fpct(lo)}, {fpct(hi)}]", fpct(w)])
        for key, tok in (("yes", "Yes"), ("no", "No"), ("uns", "Unsure")):
            c, n = au["meaningful_share_raw"][key]
            R.add(("Audit", "Meaningful", tok, "Count"), c, str(c), stat=f"items whose contrast is clinically meaningful: {key}", src=src, section=sec)
            R.add(("Audit", "Meaningful", tok, "Pct"), c / n, fpct(c / n), stat="share", src=src, section=sec)
        ina = {True: [0, 0], False: [0, 0]}
        for strat, d in au["by_stratum"].items():
            flag = "code_in_answer=True" in strat
            ina[flag][0] += d.get("rejected alternative", 0); ina[flag][1] += sum(d.values())
        for flag, tok in ((True, "RejectedInAnswer"), (False, "RejectedNotInAnswer")):
            c, n = ina[flag]
            R.add(("Audit", tok, "Count"), c, str(c), stat=f"rejected alternatives among items whose emitted code {'reaches' if flag else 'does not reach'} the final answer", src=src, section=sec)
            R.add(("Audit", tok, "N"), n, str(n), stat="items in that group", src=src, section=sec)
            R.add(("Audit", tok, "Pct"), c / n, fpct(c / n), stat="share", src=src, section=sec)
    T["tab_audit.tex"] = pn.tabular("@{}l c c c@{}", [r"Type of the earlier sibling mention & items & raw share [95\% CI] & population-weighted \\"], body,
                                    pre=r"\footnotesize", note="App. C audit table (tab:app-audit). read_audit.py over the 181 labeled items; weights = the eight strata's population shares.")
    body = []
    for arm, lab in (("Qwen3-4B__mech__s0", r"\mistill{} s0"), ("Qwen3-4B__mech__s1", r"\quad s1"), ("Qwen3-4B__mech__s2", r"\quad s2"),
                     ("Qwen3-4B__vanilla_bf16__s0", r"\vanillakd{} (bf16) s0"), ("Qwen3-4B__vanilla_bf16__s1", r"\quad s1"), ("Qwen3-4B__vanilla_bf16__s2", r"\quad s2"),
                     ("Qwen3-4B__vanilla__s0", r"\vanillakd{} (fp32) s0"), ("Qwen3-4B__mech_fp32__s0", r"\mistill{} (fp32, $\lambda$ 0.1) s0"), ("Qwen3-4B__base", "untrained")):
        d = dig(au, "arms", arm) or {}
        a, s = pn.split_cell(arm.split("__", 1)[1])
        toks = ("Audit", "Qwen", pn.ARM_TOK[a]) + (("S" + words(s),) if s is not None else ())
        row = [lab]
        for m, mt in (("m1", "MOne"), ("m4", "MFour")):
            for typ, tt in (("rejected", "Rejected"), ("other", "Other")):
                v = dig(d, m, typ)
                row.append(R.cell(toks + (mt, tt), v and v[0], v and fnum(v[0]), stat=f"{'M1 P(margin > 0)' if m == 'm1' else 'own-heads knock-in recovery at k = 40'} on the labeled {typ} events (n {v[1] if v else '?'})", src=src, section=sec))
            if arm == "Qwen3-4B__mech__s0":
                for typ, tt in (("rejected", "Rejected"), ("other", "Other")):
                    v = dig(d, m, typ)
                    R.add(("Audit", mt, tt, "N"), v and v[1], v and str(v[1]), stat="labeled events entering the read", src=src, section=sec)
        body.append(row)
    T["tab_audit_reads.tex"] = pn.tabular("@{}l cc cc@{}",
                                          [r" & \multicolumn{2}{c}{M1 \Ptwoc{} ($P(\margin>0)$)} & \multicolumn{2}{c}{own-heads knock-in, $k=40$} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                                           r"Arm & rejections & other & rejections & other \\"], body, pre=r"\footnotesize",
                                          note="App. E restricted reads (tab:app-audit-reads). read_audit.py: the 181 labeled events split into verified rejections and the rest;\n"
                                               "M1 teacher-forced; M4 on the events of the sample that the knock-in pass patched (n in numbers.json).")

    # ================================================================== W3.2: the near-miss edits and the evidence edit
    sec = "Near-miss edits (W3.2; REBUTTAL/W3.2/*_readout.json, seeded_transfer_*.json; read_prefix_edit.py, w32_seeded_transfer.py)"
    tr = jload(REB / "W3.2/teacher_readout.json")
    body = []
    VLAB = {"identity": "identity (the same string; the reference)", "neutral": "neutral filler, same token length", "unrelated": "unrelated code, same shape, other chapter", "othercat": "other-category code, same chapter"}
    if tr:
        src = "REBUTTAL/W3.2/teacher_readout.json"
        for v, vt in (("identity", "Identity"), ("neutral", "Neutral"), ("unrelated", "Unrelated"), ("othercat", "Othercat")):
            d = tr["variants"][v]
            toks = ("NearMiss", "Teacher", vt)
            R.add(toks + ("N",), d["n"], fint(d["n"]), stat="edited events", src=src, section=sec)
            R.add(toks + ("Mean",), d["effect_mean"], fsgn(d["effect_mean"], 2), stat="mean effect m_identity - m_edit (nats; positive = the edit lowered the contrastive margin)", src=src, section=sec)
            R.add(toks + ("Median",), d["effect_median"], fsgn(d["effect_median"], 2), stat="median effect", src=src, section=sec)
            R.add(toks + ("Higher",), d["higher"], fint(d["higher"]), stat="events with a positive effect", src=src, section=sec)
            R.add(toks + ("Lower",), d["lower"], fint(d["lower"]), stat="negative", src=src, section=sec)
            R.add(toks + ("P",), d["sign_p"], fp(d["sign_p"]), stat="two-sided sign test over events", src=src, section=sec)
            R.add(toks + ("Mediated",), d["mediated_median"], fnum(d["mediated_median"], 2) if d["mediated_median"] is not None else None, stat="median mediated share through L30H11 + L38H39 (events with |effect| > 0.5)", src=src, section=sec)
            R.add(toks + ("MediatedN",), d["n_mediated"], fint(d["n_mediated"]), stat="events in the mediated-share median", src=src, section=sec)
            R.add(toks + ("NoteMedian",), d["note_mean_median"], fsgn(d["note_mean_median"], 2), stat="median over notes of the per-note mean effect", src=src, section=sec)
            mf = (d["effect_mean"] - d["effect_abl_mean"]) / d["effect_mean"] if d["effect_mean"] else None
            R.add(toks + ("MediatedMeanFrac",), mf, fnum(mf, 2) if mf is not None else None, stat="(mean effect - mean effect with the two heads ablated) / mean effect", src=src, section=sec)
            body.append([VLAB[v], fint(d["n"]), f"{fsgn(d['effect_mean'], 2)} / {fsgn(d['effect_median'], 2)}", f"{d['higher']} / {d['lower']}", fp(d["sign_p"]),
                         (fnum(d["mediated_median"], 2) if d["mediated_median"] is not None and v != "identity" else "---"), fsgn(d["note_mean_median"], 2)])
        R.add(("NearMiss", "Teacher", "CleanMargin"), tr["variants"]["neutral"]["clean_margin_mean"], fsgn(tr["variants"]["neutral"]["clean_margin_mean"], 2), stat="mean clean contrastive margin (nats)", src=src, section=sec)
        R.add(("NearMiss", "Teacher", "CleanAblMargin"), tr["variants"]["neutral"]["clean_abl_margin_mean"], fsgn(tr["variants"]["neutral"]["clean_abl_margin_mean"], 2), stat="mean clean margin with L30H11 + L38H39 mean-ablated", src=src, section=sec)
        sh = 1 - tr["variants"]["neutral"]["clean_abl_margin_mean"] / tr["variants"]["neutral"]["clean_margin_mean"]
        R.add(("NearMiss", "Teacher", "HeadsShareClean"), sh, fpct(sh), stat="share of the clean margin the two heads carry", src=src, section=sec)
        for key, tok in (("neutral_minus_unrelated", "NeutralMinusUnrelated"), ("neutral_minus_othercat", "NeutralMinusOthercat")):
            d = tr[key]
            R.add(("NearMiss", "Teacher", tok, "Median"), d["median"], fsgn(d["median"], 3), stat="paired per event, median difference", src=src, section=sec)
            R.add(("NearMiss", "Teacher", tok, "Higher"), d["higher"], fint(d["higher"]), stat="events where the neutral edit's effect is larger", src=src, section=sec)
            R.add(("NearMiss", "Teacher", tok, "Lower"), d["lower"], fint(d["lower"]), stat="smaller", src=src, section=sec)
            R.add(("NearMiss", "Teacher", tok, "P"), d["sign_p"], fp(d["sign_p"]), stat="sign test", src=src, section=sec)
        R.add(("NearMiss", "Teacher", "Notes"), tr["n_notes"], str(tr["n_notes"]), stat="notes", src=src, section=sec)
    T["tab_nearmiss.tex"] = pn.tabular("@{}l r c c c c c@{}",
                                       [r"Replacement of the earlier mention & events & \genhead{effect (nats)}{mean / median} & \genhead{events}{$>0$ / $<0$} & sign $p$ & \genhead{mediated by}{\head{30}{11}, \head{38}{39}} & \genhead{per-note mean,}{median over notes} \\"],
                                       body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                       note="App. E near-miss edit table, teacher (tab:app-nearmiss). read_prefix_edit.py over REBUTTAL/W3.2/teacher: effect = m_identity - m_edit at the\n"
                                            "original contrastive decision; mediated share = (effect - effect with the two heads mean-ablated) / effect, median over events with |effect| > 0.5.")
    # students: per-arm mean edit effect and mediation; the seeded transfer table
    def arm_readout(name):
        return jload(REB / f"W3.2/{name}_readout.json")
    for name in sorted(p.name[:-len("_readout.json")] for p in (REB / "W3.2").glob("*_readout.json") if "__" in p.name or p.name.startswith("base")):
        j = arm_readout(name)
        if not j or "variants" not in j:
            continue
        if name == "base":
            toks = ("NearMiss", "Qwen", "Base")
        else:
            Sx, rest = name.split("__", 1)
            if rest == "base":
                toks = ("NearMiss", STOK[Sx], "Base")
            else:
                a, s = pn.split_cell(rest)
                toks = ("NearMiss", STOK[Sx], pn.ARM_TOK.get(a, a.replace(".", "").replace("_", "")), "S" + words(s))
        d = j["variants"]["neutral"]
        R.add(toks + ("MeanEffect",), d["effect_mean"], fsgn(d["effect_mean"], 2), stat="mean neutral-edit effect (nats) on the 150 test notes", src=f"REBUTTAL/W3.2/{name}_readout.json", section=sec)
        R.add(toks + ("Mediated",), d["mediated_median"], (fnum(d["mediated_median"], 2) if d["mediated_median"] is not None else None), stat="median mediated share through the arm's own top-2 P2C heads", src=f"REBUTTAL/W3.2/{name}_readout.json", section=sec, na=d["mediated_median"] is None)
        R.add(toks + ("Higher",), d["higher"], fint(d["higher"]), stat="events with a positive neutral-edit effect", src=f"REBUTTAL/W3.2/{name}_readout.json", section=sec)
        R.add(toks + ("Lower",), d["lower"], fint(d["lower"]), stat="negative", src=f"REBUTTAL/W3.2/{name}_readout.json", section=sec)
    body = []
    STT = {"Qwen3-4B": [("seeded_transfer_Qwen3-4B_bf16.json", "mech:vanilla_bf16", r"\qwenfour, bf16 pair: \mistill{} $-$ \vanillakd{} (bf16)", "MistillVsVanillaBf"),
                        ("seeded_transfer_Qwen3-4B_bf16.json", "mech:vanilla_bf16|mech_vs_base", r"\quad \mistill{} $-$ untrained", "MistillVsBase"),
                        ("seeded_transfer_Qwen3-4B_bf16.json", "mech:vanilla_bf16|vanilla_bf16_vs_base", r"\quad \vanillakd{} (bf16) $-$ untrained", "VanillaBfVsBase"),
                        ("seeded_transfer_Qwen3-4B.json", "mech_fp32:vanilla", r"\qwenfour, fp32 pair at $\lambda$ 0.1: \mistill{} $-$ \vanillakd", "MistillFpVsVanilla"),
                        ("seeded_transfer_Qwen3-4B.json", "mech_fp32:vanilla|mech_fp32_vs_base", r"\quad \mistill{} (fp32) $-$ untrained", "MistillFpVsBase"),
                        ("seeded_transfer_Qwen3-4B.json", "mech_fp32:vanilla|vanilla_vs_base", r"\quad \vanillakd{} (fp32) $-$ untrained", "VanillaVsBase"),
                        ("seeded_transfer_Qwen3-4B_l0.01.json", "mech_fp32_l0.01:vanilla", r"\qwenfour, fp32 pair at $\lambda$ 0.01 (selected for fp32): \mistill{} $-$ \vanillakd", "MistillFpSelVsVanilla"),
                        ("seeded_transfer_Qwen3-4B_l0.01.json", "mech_fp32_l0.01:mech_fp32", r"\quad \mistill{} (fp32, $\lambda$ 0.01) $-$ \mistill{} (fp32, $\lambda$ 0.1)", "MistillFpSelVsMistillFp")],
           "SmolLM3-3B": [("seeded_transfer_SmolLM3-3B.json", "mech:vanilla_bf16", r"\smol: \mistill{} $-$ \vanillakd{} (bf16)", "MistillVsVanillaBf"),
                          ("seeded_transfer_SmolLM3-3B.json", "mech:vanilla", r"\smol: \mistill{} $-$ \vanillakd{} (fp32)", "MistillVsVanilla"),
                          ("seeded_transfer_SmolLM3-3B.json", "mech:vanilla|mech_vs_base", r"\quad \mistill{} $-$ untrained", "MistillVsBase"),
                          ("seeded_transfer_SmolLM3-3B.json", "mech:vanilla|vanilla_vs_base", r"\quad \vanillakd{} (fp32) $-$ untrained", "VanillaVsBase"),
                          ("seeded_transfer_SmolLM3-3B.json", "mech:vanilla_bf16|vanilla_bf16_vs_base", r"\quad \vanillakd{} (bf16) $-$ untrained", "VanillaBfVsBase")]}
    for Sx in ("Qwen3-4B", "SmolLM3-3B"):
        body.append(pn.student_panel(Sx, 4))
        for fname, key, lab, tok in STT[Sx]:
            j = jload(REB / "W3.2" / fname)
            top, _, sub = key.partition("|")
            d = dig(j, top, sub) if sub else dig(j, top)
            src = f"REBUTTAL/W3.2/{fname} (w32_seeded_transfer.py)"
            toks = ("NearMiss", STOK[Sx], tok)
            per = (d or {}).get("per_seed", {})
            cells_ = []
            for s in sorted(per, key=int):
                ps = per[s]
                st = "S" + words(int(s))
                R.add(toks + (st, "Delta"), ps["note_delta_mean"], fsgn(ps["note_delta_mean"], 2), stat="per-note mean edit effect, treated - control (nats), seed pair", src=src, section=sec)
                R.add(toks + (st, "Higher"), ps["notes_higher"], str(ps["notes_higher"]), stat="notes higher", src=src, section=sec)
                R.add(toks + (st, "Lower"), ps["notes_lower"], str(ps["notes_lower"]), stat="notes lower", src=src, section=sec)
                R.add(toks + (st, "P"), ps["sign_p_notes"], fp(ps["sign_p_notes"]), stat="sign test over notes", src=src, section=sec)
                cells_.append(f"{fsgn(ps['note_delta_mean'], 2)} ({ps['notes_higher']}/{ps['notes_higher'] + ps['notes_lower']})")
            po = (d or {}).get("pooled")
            if po:
                R.add(toks + ("Pooled", "Delta"), po["delta_mean"], fsgn(po["delta_mean"], 2), stat="note-clustered mean difference over the seed pairs", src=src, section=sec)
                R.add(toks + ("Pooled", "Lo"), po["ci95"][0], fsgn(po["ci95"][0], 2), stat="bootstrap-over-notes 95% CI low", src=src, section=sec)
                R.add(toks + ("Pooled", "Hi"), po["ci95"][1], fsgn(po["ci95"][1], 2), stat="high", src=src, section=sec)
                R.add(toks + ("Pooled", "Higher"), po["notes_higher"], str(po["notes_higher"]), stat="notes higher", src=src, section=sec)
                R.add(toks + ("Pooled", "Lower"), po["notes_lower"], str(po["notes_lower"]), stat="notes lower", src=src, section=sec)
                R.add(toks + ("Pooled", "P"), po["sign_p"], fp(po["sign_p"]), stat="sign test over notes", src=src, section=sec)
                R.add(toks + ("Pooled", "Pairs"), po["pairs"], str(po["pairs"]), stat="seed pairs", src=src, section=sec)
                pooled_txt = r"\genstackiii{\pci{%s}{%s}{%s}}{%d/%d}{$p$ %s}" % (fsgn(po["delta_mean"], 2), fsgn(po["ci95"][0], 2), fsgn(po["ci95"][1], 2), po["notes_higher"], po["notes_lower"], fp(po["sign_p"]))
            elif len(per) == 1:
                ps = next(iter(per.values()))
                pooled_txt = r"\genstack{%s}{%d/%d, $p$ %s}" % (fsgn(ps["note_delta_mean"], 2), ps["notes_higher"], ps["notes_lower"], fp(ps["sign_p_notes"]))
            else:
                pooled_txt = PEND
            if d:
                body.append([lab, str(len(per)), "; ".join(cells_) if cells_ else "---", pooled_txt])
        body.append("mid")
    pn.strip_trailing_mid(body)
    T["tab_nearmiss_students.tex"] = pn.tabular("@{}l c l c@{}",
                                                [r"Pair (treated $-$ control) & \genhead{seed}{pairs} & per seed pair: per-note $\Delta$ (notes higher / $n$) & \genhead{note-clustered}{$\Delta$ [95\% CI]; higher/lower; $p$} \\"],
                                                body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                                note="App. E near-miss edits, students (tab:app-nearmiss-students). w32_seeded_transfer.py: per note, the mean edit effect over the three\n"
                                                     "replacements on the events both arms share; treated - control per seed pair; pooled with the note as the cluster (mean over the pairs of each\n"
                                                     "note's difference; sign test over notes; bootstrap-over-notes CI). The 150 test notes, teacher-forced on the teacher's traces.")
    # evidence edit
    sec = "Evidence edit (W3.2 part 2; REBUTTAL/W3.2/evidence_readout.json; read_evidence_edit.py)"
    ev = jload(REB / "W3.2/evidence_readout.json")
    body = []
    if ev:
        src = "REBUTTAL/W3.2/evidence_readout.json"
        R.add(("Evidence", "Ok"), ev["coverage"]["ok"], fint(ev["coverage"]["ok"]), stat="P2C events with a contrastive description word of the emitted code in the note", src=src, section=sec)
        R.add(("Evidence", "Skipped"), ev["coverage"]["no_contrastive_evidence"], fint(ev["coverage"]["no_contrastive_evidence"]), stat="events without one (skipped)", src=src, section=sec)
        tot = ev["coverage"]["ok"] + ev["coverage"]["no_contrastive_evidence"]
        R.add(("Evidence", "OkPct"), ev["coverage"]["ok"] / tot, fpct(ev["coverage"]["ok"] / tot), stat="coverage", src=src, section=sec)
        R.add(("Evidence", "IdentNoise"), ev["ident_noise_median"], fnum(ev["ident_noise_median"], 3), stat="median |m_identity - m_clean| (re-feed noise)", src=src, section=sec)
        for v, vt, lab in (("evidence", "Evidence", "the emitted code's distinguishing words"), ("sibling", "Sibling", "the sibling's distinguishing words"),
                           ("control", "Control", "matched other-chapter clinical words"), ("control_nd", "ControlNd", "matched words in no description")):
            d = ev["variants"][v]
            toks = ("Evidence", vt)
            R.add(toks + ("Events",), d["events"], fint(d["events"]), stat="events", src=src, section=sec)
            R.add(toks + ("Mean",), d["effect_mean"], fsgn(d["effect_mean"], 3), stat="mean effect (nats)", src=src, section=sec)
            R.add(toks + ("Median",), d["effect_median"], fsgn(d["effect_median"], 3), stat="median effect", src=src, section=sec)
            R.add(toks + ("Pos",), d["frac_positive"], fpct(d["frac_positive"]), stat="events with a positive effect", src=src, section=sec)
            R.add(toks + ("Neg",), d["frac_negative"], fpct(d["frac_negative"]), stat="negative", src=src, section=sec)
            R.add(toks + ("Words",), d["words_median"], fint(d["words_median"]), stat="median words removed", src=src, section=sec)
            body.append([lab, fint(d["events"]), f"{fsgn(d['effect_mean'], 3)} / {fsgn(d['effect_median'], 3)}", f"{fpct(d['frac_positive'])} / {fpct(d['frac_negative'])}"])
        for key, tok in (("evidence-control", "EvidenceMinusControl"), ("evidence-control_nd", "EvidenceMinusControlNd"), ("sibling-control", "SiblingMinusControl")):
            for unit, ut in (("note", "Note"), ("patient", "Patient")):
                d = ev["pairs"][key][unit]
                toks = ("Evidence", tok, ut)
                R.add(toks + ("Mean",), d["mean"], fsgn(d["mean"], 3), stat=f"per-{unit} mean difference", src=src, section=sec)
                R.add(toks + ("Lo",), d["ci"][0], fsgn(d["ci"][0], 3), stat="bootstrap 95% CI low", src=src, section=sec)
                R.add(toks + ("Hi",), d["ci"][1], fsgn(d["ci"][1], 3), stat="high", src=src, section=sec)
                R.add(toks + ("Higher",), d["higher"], str(d["higher"]), stat=f"{unit}s higher", src=src, section=sec)
                R.add(toks + ("Lower",), d["lower"], str(d["lower"]), stat="lower", src=src, section=sec)
                R.add(toks + ("N",), d["n"], str(d["n"]), stat=f"{unit}s", src=src, section=sec)
                R.add(toks + ("P",), d["sign_p"], fp(d["sign_p"]), stat="sign test", src=src, section=sec)
                R.add(toks + ("WilcoxonP",), d["wilcoxon_p"], fp(d["wilcoxon_p"]), stat="Wilcoxon", src=src, section=sec)
    T["tab_evidence.tex"] = pn.tabular("@{}l r c c@{}", [r"Words removed from the note & events & \genhead{effect (nats)}{mean / median} & \genhead{events}{$>0$ / $<0$} \\"], body, pre=r"\footnotesize",
                                       note="App. E evidence edit (tab:app-evidence). read_evidence_edit.py over REBUTTAL/W3.2/evidence_teacher: effect = m_identity - m_variant at the contrastive\n"
                                            "decision after one re-feed from the earliest edited token; the paired per-note and per-patient tests are macros (Evidence.*).")

    # ================================================================== W3.3: forcing-probe follow-through
    sec = "Forcing-probe follow-through (W3.3; REBUTTAL/W3.3/teacher_readout.json; read_follow_through.py)"
    ft = jload(REB / "W3.3/teacher_readout.json")
    body = []
    if ft:
        src = "REBUTTAL/W3.3/teacher_readout.json"
        for k, tok, st in (("n_mentions", "Mentions", "chapter mentions with a window locus"), ("n_notes", "Notes", "notes"), ("drift_median", "DriftMedian", "median drift of the clean forced margin against pass A (nats)"),
                           ("drift_max", "DriftMax", "max drift"), ("F0_median", "ForcedClean", "median clean forced margin at the locus (nats)"), ("N0_median", "NaturalClean", "median clean natural margin at the code (nats)"),
                           ("emis_q_drop_median", "EmissionAtCodeDrop", "median natural drop when the emission top-16 is ablated at the code token only")):
            v = ft[k]
            R.add(("Follow", tok), v, (fint(v) if isinstance(v, int) else fnum(v, 2)), stat=st, src=src, section=sec)
        for s, stok, lab in (("prose_top8", "ProseEight", "prose-time top-8"), ("prose_top16", "ProseSixteen", "prose-time top-16"), ("emission_top16", "EmissionSixteen", "emission top-16"),
                             ("random16", "RandomSixteen", "random-16"), ("prose_bottom16", "ProseBottomSixteen", "prose-time bottom-16")):
            d = ft["sets"][s]
            toks = ("Follow", stok)
            R.add(toks + ("DF",), d["dF_median"], fsgn(d["dF_median"], 2), stat="median forced drop at the locus, set ablated over the window (nats)", src=src, section=sec)
            R.add(toks + ("DNWin",), d["dN_win_median"], fsgn(d["dN_win_median"], 2), stat="median natural drop at the code after the original continuation, window ablation only", src=src, section=sec)
            R.add(toks + ("DNWinMean",), d["dN_win_mean"], fsgn(d["dN_win_mean"], 2), stat="mean natural drop", src=src, section=sec)
            R.add(toks + ("DNAll",), d["dN_all_median"], fsgn(d["dN_all_median"], 2), stat="median natural drop with the set ablated from the window through to the code", src=src, section=sec)
            R.add(toks + ("Ratio",), d["ratio_median"], fnum(d["ratio_median"], 2) if d["ratio_median"] is not None else None, stat="median of dN / dF over mentions with dF >= 1 nat", src=src, section=sec, na=d["ratio_median"] is None)
            R.add(toks + ("NBig",), d["n_big"], fint(d["n_big"]), stat="mentions with dF >= 1 nat", src=src, section=sec)
            R.add(toks + ("Flipped",), d["frac_N_flipped_win"], fpct(d["frac_N_flipped_win"], 1), stat="natural decisions flipped by the window ablation", src=src, section=sec)
            body.append([lab, fsgn(d["dF_median"], 2), f"{fsgn(d['dN_win_median'], 2)} ({fsgn(d['dN_win_mean'], 2)})", fsgn(d["dN_all_median"], 2),
                         (f"{fnum(d['ratio_median'], 2)} ({d['n_big']})" if d["ratio_median"] is not None else f"--- ({d['n_big']})"), fpct(d["frac_N_flipped_win"], 1)])
        for unit, ut in (("by_note", "Note"), ("by_patient", "Patient")):
            d = ft[f"prose16_vs_random16_{unit}"]
            toks = ("Follow", "ProseVsRandom", ut)
            R.add(toks + ("Mean",), d["mean"], fsgn(d["mean"], 2), stat=f"per-{ut.lower()} mean natural drop, prose top-16 - random-16", src=src, section=sec)
            R.add(toks + ("Lo",), d["ci"][0], fsgn(d["ci"][0], 2), stat="bootstrap 95% CI low", src=src, section=sec)
            R.add(toks + ("Hi",), d["ci"][1], fsgn(d["ci"][1], 2), stat="high", src=src, section=sec)
            R.add(toks + ("Higher",), d["higher"], str(d["higher"]), stat="higher", src=src, section=sec)
            R.add(toks + ("Lower",), d["lower"], str(d["lower"]), stat="lower", src=src, section=sec)
            R.add(toks + ("N",), d["n"], str(d["n"]), stat="units", src=src, section=sec)
            R.add(toks + ("P",), d["sign_p"], fp(d["sign_p"]), stat="sign test", src=src, section=sec)
            R.add(toks + ("WilcoxonP",), d["wilcoxon_p"], fp(d["wilcoxon_p"]), stat="Wilcoxon", src=src, section=sec)
    T["tab_follow.tex"] = pn.tabular("@{}l c c c c c@{}",
                                     [r"Set mean-ablated & \genhead{forced drop at the locus}{window only} & \genhead{natural drop at the code}{window only: median (mean)} & \genhead{natural drop}{window $\to$ code} & \genhead{ratio natural / forced}{(mentions with $\ge 1$ nat)} & flipped \\"],
                                     body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                     note="App. F follow-through table (tab:app-follow). read_follow_through.py over REBUTTAL/W3.3/teacher: 750 chapter mentions with a window locus, 100 notes;\n"
                                          "medians over mentions (nats); ratio = median of dN / dF over mentions whose forced drop is at least 1 nat.")

    # ================================================================== W3.4: the intact-hook P2 ranking
    sec = "Intact-hook P2 ranking (W3.4; REBUTTAL/W3.4/compare_intact_vs_cut_50notes.json): the same 50 notes under both hooks"
    ih = jload(REB / "W3.4/compare_intact_vs_cut_50notes.json")
    body = []
    if ih:
        src = "REBUTTAL/W3.4/compare_intact_vs_cut_50notes.json"
        R.add(("PTwoIntact", "Notes"), 50, "50", stat="characterization notes re-attributed with the intact hook", src=src, section=sec)
        for ph in ("P2", "P1", "P2C"):
            d = ih[ph]
            toks = ("PTwoIntact", PH[ph])
            R.add(toks + ("Spearman",), d["spearman"], fnum(d["spearman"], 2), stat="Spearman of the intact vs cut-graph contrast rankings (1,600 heads, same 50 notes)", src=src, section=sec)
            for k, kt in ((8, "TopEight"), (16, "TopSixteen"), (40, "TopForty")):
                R.add(toks + (kt,), d[f"top{k}"], str(d[f"top{k}"]), stat=f"top-{k} overlap intact vs cut", src=src, section=sec)
            body.append([{"P1": r"\Pone", "P2": r"\Ptwo", "P2C": r"\Ptwoc"}[ph], fnum(d["spearman"], 2), f"{d['top8']}/8", f"{d['top16']}/16", f"{d['top40']}/40"])
        fo = ih["P2"]["firstorder_vs_merged_intact"]
        R.add(("PTwoIntact", "FirstOrderVsExact", "Spearman"), fo["spearman"], fnum(fo["spearman"], 2), stat="within the intact run: first-order-only vs exact-refined P2 ranking", src=src, section=sec)
        R.add(("PTwoIntact", "FirstOrderVsExact", "TopForty"), fo["top40"], str(fo["top40"]), stat="top-40 overlap", src=src, section=sec)
        R.add(("PTwoIntact", "FirstOrderVsExact", "TopEight"), fo["top8"], str(fo["top8"]), stat="top-8 overlap", src=src, section=sec)
        for h, d in ih["P2"]["exact_top8"].items():
            ht = pn.head_tok(h)
            R.add(("PTwoIntact", "Head", ht, "Exact"), d["exact_mean"], fsgn(d["exact_mean"], 2), stat="mean exact importance (nats) over the P2 events where the head was patched", src=src, section=sec)
            R.add(("PTwoIntact", "Head", ht, "Coverage"), d["coverage"], fpct(d["coverage"]), stat="share of P2 events where it was patched", src=src, section=sec)
        for h, d in ih["P2"]["paper_heads"].items():
            ht = pn.head_tok(h)
            R.add(("PTwoIntact", "Head", ht, "IntactRank"), d["intact_rank"], str(d["intact_rank"]), stat="rank under the intact hook", src=src, section=sec)
            R.add(("PTwoIntact", "Head", ht, "CutRank"), d["cut_rank"], str(d["cut_rank"]), stat="rank under the cut graph (same notes)", src=src, section=sec)
        for i, h in enumerate(ih["P2"]["intact_top8"]):
            R.add(("PTwoIntact", "IntactTop", words(i + 1)), h, pn.head_tex(h), stat="intact-hook P2 top-8", src=src, section=sec)
        for i, h in enumerate(ih["P2"]["cut_top8"]):
            R.add(("PTwoIntact", "CutTop", words(i + 1)), h, pn.head_tex(h), stat="cut-graph P2 top-8 (same notes)", src=src, section=sec)
        body.append("mid")
        body.append(("panel", r"\textit{\Ptwo{} top-8 under the intact hook, with exact standing: head (mean exact importance, nats; share of \Ptwo{} events patched)}", 5))
        row = []
        for h in ih["P2"]["intact_top8"]:
            d = ih["P2"]["exact_top8"][h]
            row.append(r"%s (%s; %s)" % (pn.head_tex(h), fsgn(d["exact_mean"], 2), fpct(d["coverage"])))
        body.append([r"\multicolumn{5}{@{}p{0.95\linewidth}}{%s}" % ", ".join(row)])
    T["tab_p2intact.tex"] = pn.tabular("@{}l c ccc@{}", [r"Phase & Spearman & top-8 & top-16 & top-40 \\"], body, pre=r"\footnotesize",
                                       note="App. C intact-hook table (tab:app-p2intact). The attribution pass with the corrected hook (exact patches of the P2 nominees) on the first 50\n"
                                            "characterization notes against the paper's cut-graph rankings recomputed on the same notes (w34_compare).")

    # ================================================================== W3.5: own-trace knock-in
    sec = "Own-trace knock-in (W3.5 + DT-003 A3 / A4; REBUTTAL/W3.5/w35_read.json, A3/w35_read_l0.01.json, A4/w35_read_smol_s2.json; M6own-<arm>/): the student's own heads on its own generated traces"
    ot = jload(REB / "W3.5/w35_read.json")
    for extra in ("A3/w35_read_l0.01.json", "A4/w35_read_smol_s2.json"):     # DT-003: the lambda 0.01 arm (three seeds) + its fp32 reference re-read, and SmolLM3 seed 2
        ex = jload(REB / extra)
        if ot and ex:
            for arm, d in ex["arms"].items():
                if arm not in ot["arms"] or arm.startswith("Qwen3-4B__mech_fp32_l0.01"):
                    ot["arms"][arm] = d
            for key, d in ex.get("pairs", {}).items():
                ot["pairs"].setdefault(key, d)
    body = []
    if ot:
        src = "REBUTTAL/W3.5/w35_read.json + REBUTTAL/A3/w35_read_l0.01.json + REBUTTAL/A4/w35_read_smol_s2.json (w35_read.py over M6own-<arm> and M6-<arm>)"
        order = [("Qwen3-4B__mech__s0", r"\mistill{} s0"), ("Qwen3-4B__mech__s1", r"\quad s1"), ("Qwen3-4B__mech__s2", r"\quad s2"),
                 ("Qwen3-4B__vanilla_bf16__s0", r"\vanillakd{} (bf16) s0"), ("Qwen3-4B__vanilla_bf16__s1", r"\quad s1"), ("Qwen3-4B__vanilla_bf16__s2", r"\quad s2"),
                 ("Qwen3-4B__vanilla__s0", r"\vanillakd{} (fp32) s0"), ("Qwen3-4B__vanilla__s1", r"\quad s1"), ("Qwen3-4B__vanilla__s2", r"\quad s2"),
                 ("Qwen3-4B__mech_fp32__s0", r"\mistill{} (fp32, $\lambda$ 0.1) s0"),
                 ("Qwen3-4B__mech_fp32_l0.01__s0", r"\mistill{} (fp32, $\lambda$ 0.01) s0"), ("Qwen3-4B__mech_fp32_l0.01__s1", r"\quad s1"), ("Qwen3-4B__mech_fp32_l0.01__s2", r"\quad s2"),
                 ("Qwen3-4B__mech_randheads_t1__s0", r"\randheads{} s0"), ("Qwen3-4B__base", "untrained"),
                 ("SmolLM3-3B__mech__s0", r"\mistill{} s0"), ("SmolLM3-3B__mech__s1", r"\quad s1"), ("SmolLM3-3B__mech__s2", r"\quad s2"), ("SmolLM3-3B__vanilla_bf16__s0", r"\vanillakd{} (bf16) s0"), ("SmolLM3-3B__vanilla__s1", r"\vanillakd{} (fp32) s1"), ("SmolLM3-3B__base", "untrained")]
        cur = None
        for arm, lab in order:
            d = ot["arms"].get(arm)
            if d is None:
                continue
            Sx, rest = arm.split("__", 1)
            if Sx != cur:
                body.append(pn.student_panel(Sx, 7)); cur = Sx
            a, s = pn.split_cell(rest) if rest != "base" else ("base", None)
            toks = ("OwnTrace", STOK[Sx], pn.ARM_TOK[a]) + (("S" + words(s),) if s is not None else ())
            r40, r8 = d["40"], d["8"]
            R.add(toks + ("Notes",), r40["n_own"], str(r40["n_own"]), stat="test notes with a measurable own-trace P2C recovery (own trace closes its reasoning block and has P2C events): the denominator of every own-trace statistic", src=src, section=sec)
            # completed traces: own_trace_run.py's summary (per-arm file for the DT-003 arms; the combined summary.json of each own-run root otherwise;
            # the base student is keyed <student>__base__s0 there)
            smv, smsrc = {}, None
            for rel in (f"W3.5/own/summary_{arm}.json", "W3.5/own/summary.json", "W3.5/own_dt000/summary.json", "W3.5/own_smol/summary.json"):
                sm = jload(REB / rel) or {}
                hit = sm.get(arm) or sm.get(arm + "__s0")
                if hit:
                    smv, smsrc = hit, rel; break
            R.add(toks + ("Complete",), smv.get("n_traces"), str(smv.get("n_traces")) if smv.get("n_traces") is not None else None,
                  stat="own test traces whose reasoning block closes (completed traces; >= the notes with a measurable own-trace recovery)", src=f"REBUTTAL/{smsrc} (own_trace_run.py)", section=sec)
            if smv.get("notes_with_P2C") is not None and smv.get("notes_with_P2C") != r40["n_own"]:
                LOG(f"own-trace {arm}: completed traces {smv.get('n_traces')}, notes with P2C events {smv.get('notes_with_P2C')}, measurable notes (reader n_own, the denominator) {r40['n_own']}")
            R.add(toks + ("KiForty",), r40["own_mean"], fnum(r40["own_mean"]), stat="mean over own-trace notes of the per-note P2C recovery at k = 40", src=src, section=sec)
            R.add(toks + ("KiForty", "Rand"), r40["own_random"], fnum(r40["own_random"]), stat="random-40 floor on the own traces (readout median)", src=src, section=sec)
            R.add(toks + ("KiForty", "TF"), r40["tf_same_notes_mean"], fnum(r40["tf_same_notes_mean"]), stat="teacher-forced recovery on the same notes (mean)", src=src, section=sec)
            R.add(toks + ("KiForty", "Delta"), r40["delta_mean"], fsgn(r40["delta_mean"]), stat="own - teacher-forced, mean over the shared notes", src=src, section=sec)
            R.add(toks + ("KiForty", "Higher"), r40["higher"], str(r40["higher"]), stat="notes where own > teacher-forced", src=src, section=sec)
            R.add(toks + ("KiForty", "N"), r40["n_shared"], str(r40["n_shared"]), stat="shared notes", src=src, section=sec)
            R.add(toks + ("KiEight",), r8["own_mean"], fnum(r8["own_mean"]), stat="mean P2C recovery at k = 8, own traces", src=src, section=sec)
            R.add(toks + ("KiEight", "TF"), r8["tf_same_notes_mean"], fnum(r8["tf_same_notes_mean"]), stat="teacher-forced, same notes", src=src, section=sec)
            R.add(toks + ("KiEight", "Delta"), r8["delta_mean"], fsgn(r8["delta_mean"]), stat="own - teacher-forced at k = 8, mean over the shared notes", src=src, section=sec)
            body.append([lab, str(r40["n_own"]), pn.with_rand(fnum(r40["own_mean"]), fnum(r40["own_random"])), fnum(r40["tf_same_notes_mean"]),
                         f"{fsgn(r40['delta_mean'])} ({r40['higher']}/{r40['n_shared']})", fnum(r8["own_mean"]), fnum(r8["tf_same_notes_mean"])])
        body.append("mid")
        body.append(("panel", r"\textit{\qwenfour{} \mistill{} $-$ \vanillakd{} on own traces, notes where both arms have events: per seed pair; note-clustered}", 7))
        for key, lab, tok in (("mech:vanilla_bf16@40", r"vs bf16, $k=40$", "MistillVsVanillaBf"), ("mech:vanilla_bf16@8", r"vs bf16, $k=8$", "MistillVsVanillaBf"),
                              ("mech:vanilla@40", r"vs fp32, $k=40$", "MistillVsVanilla"), ("mech:vanilla@8", r"vs fp32, $k=8$", "MistillVsVanilla"),
                              ("mech_fp32_l0.01:vanilla@40", r"fp32 $\lambda$ 0.01 vs fp32, $k=40$", "MistillFpSelVsVanilla"), ("mech_fp32_l0.01:vanilla@8", r"fp32 $\lambda$ 0.01 vs fp32, $k=8$", "MistillFpSelVsVanilla")):
            d = ot["pairs"].get(key)
            if not d:
                continue
            k = key.rsplit("@", 1)[1]
            toks = ("OwnTrace", "Qwen", tok) + (("KiEight",) if k == "8" else ())
            cells_ = []
            for s, ps in sorted(d["per_seed"].items(), key=lambda kv: int(kv[0])):
                st = "S" + words(int(s))
                R.add(toks + (st, "Delta"), ps["delta_mean"], fsgn(ps["delta_mean"]), stat="mean per-note difference, own traces", src=src, section=sec)
                R.add(toks + (st, "Higher"), ps["higher"], str(ps["higher"]), stat="notes higher", src=src, section=sec)
                R.add(toks + (st, "N"), ps["n"], str(ps["n"]), stat="shared notes", src=src, section=sec)
                R.add(toks + (st, "P"), ps["sign_p"], fp(ps["sign_p"]), stat="sign test", src=src, section=sec)
                cells_.append(f"{fsgn(ps['delta_mean'])} ({ps['higher']}/{ps['n']})")
            po = d["pooled"]
            R.add(toks + ("Pooled", "Delta"), po["delta_mean"], fsgn(po["delta_mean"]), stat="note-clustered mean difference over the seed pairs", src=src, section=sec)
            R.add(toks + ("Pooled", "Lo"), po["ci"][0], fsgn(po["ci"][0]), stat="bootstrap-over-notes 95% CI low", src=src, section=sec)
            R.add(toks + ("Pooled", "Hi"), po["ci"][1], fsgn(po["ci"][1]), stat="high", src=src, section=sec)
            R.add(toks + ("Pooled", "Higher"), po["higher"], str(po["higher"]), stat="notes higher", src=src, section=sec)
            R.add(toks + ("Pooled", "Lower"), po["lower"], str(po["lower"]), stat="lower", src=src, section=sec)
            R.add(toks + ("Pooled", "Notes"), po["notes"], str(po["notes"]), stat="notes", src=src, section=sec)
            R.add(toks + ("Pooled", "P"), po["sign_p"], fp(po["sign_p"]), stat="sign test over notes", src=src, section=sec)
            body.append([lab, "3", r"\multicolumn{3}{l}{%s}" % "; ".join(cells_), r"\multicolumn{2}{l}{\pci{%s}{%s}{%s}, %d/%d of %d notes, $p$ %s}" % (fsgn(po["delta_mean"]), fsgn(po["ci"][0]), fsgn(po["ci"][1]), po["higher"], po["lower"], po["notes"], fp(po["sign_p"]))])
    T["tab_owntrace.tex"] = pn.tabular("@{}l c c c c c c@{}",
                                       [r" & & \multicolumn{3}{c}{\Ptwoc{} knock-in, own top-40} & \multicolumn{2}{c}{own top-8} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
                                        r"Arm & \genhead{own}{notes} & \genhead{own traces}{(random)} & \genhead{teacher-forced,}{same notes} & \genhead{own $-$ TF}{(notes $\uparrow$ / $n$)} & own & TF \\"],
                                       body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
                                       note="App. K own-trace table (tab:app-owntrace). w35_read.py: knockin_bins.py --no-attr with the arm's own HD-S sets on the arm's own test-note\n"
                                            "generations (M6own-<arm>), events extracted from its own trace; MEANS over notes of the per-note recovery (m4_paired definition), the\n"
                                            "teacher-forced cell (M6-<arm>) read on the same notes; random floors from each readout. Coverage = notes with a measurable own-trace\n"
                                            "P2C recovery (OwnTrace.*.Notes; completed traces in OwnTrace.*.Complete). Pooled lines: the per-note mean of the AVAILABLE pair differences,\n"
                                            "over the distinct notes with at least one pair (not notes present in every pair). DT-003 rows: the fp32 lambda 0.01 arm (A3) and SmolLM3 seed 2 (A4).")
    run3(pn, A, out, T, F, evals, dt, own, ctx)


def run3(pn, A: Path, out: Path, T: dict, F: dict, evals, dt: dict, own, ctx: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, fpct, words = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.fpct, pn.words
    PEND, NA, dig, jload = pn.PEND, pn.NA, pn.dig, pn.jload
    PH = pn.PH_TOK
    sign_p = pn.read_mech.sign_p
    REB = A / "REBUTTAL"
    PHL = {"P1": r"\Pone", "P2": r"\Ptwo", "P2C": r"\Ptwoc"}

    # ================================================================== W3.6: the instruction control
    sec = "Instruction control (W3.6a; REBUTTAL/W3.6/{w36a_read.json, KI-A-orig, HD-A, HD-001-view30, TR-A}): the teacher without the narrow-then-decide sentence, 30 notes"
    w = jload(REB / "W3.6/w36a_read.json")
    orig, hda, view = (jload(REB / f"W3.6/{d}/faithfulness2.json") for d in ("KI-A-orig", "HD-A", "HD-001-view30"))
    hd1c = jload(A / "HD-001/head_sets_contrast.json"); hdac = jload(REB / "W3.6/HD-A/head_sets_contrast.json")
    hd1l = jload(A / "HD-001/head_sets_locus.json"); hdal = jload(REB / "W3.6/HD-A/head_sets_locus.json")
    src = "REBUTTAL/W3.6/w36a_read.json (w36a_read.py) and the HD-001-style readouts under REBUTTAL/W3.6/"
    body = []
    if w:
        R.add(("Neutral", "Notes"), len(w["notes"]), str(len(w["notes"])), stat="notes drawn from HD-001's 100 (seed 0)", src=src, section=sec)
        R.add(("Neutral", "Patients"), len({re.sub(r"_(full|nodx)$", "", n) for n in w["notes"]}), str(len({re.sub(r"_(full|nodx)$", "", n) for n in w["notes"]})), stat="patients", src=src, section=sec)
        for who, wt in (("neutral", "Neutral"), ("tr006_same_notes", "Orig")):
            c = w["coverage"][who]
            R.add(("Neutral", wt, "ThinkClosed"), c["think_closed"], str(c["think_closed"]), stat="traces that close the reasoning block", src=src, section=sec)
            R.add(("Neutral", wt, "AnswerValid"), c["answer_valid"], str(c["answer_valid"]), stat="valid answers", src=src, section=sec)
            R.add(("Neutral", wt, "GenTokens"), c["gen_tokens_median"], fint(c["gen_tokens_median"]), stat="median generated tokens", src=src, section=sec)
        body.append(("panel", r"\textit{HD-001's original global sets knocked into the neutral-prompt traces (30 notes): recovery, median over notes (random-$k$); notes where global $>$ random}", 7))
        for ph in ("P1", "P2", "P2C"):
            row = [PHL[ph]]
            ne = dig(orig, ph, "n_events")
            R.add(("Neutral", PH[ph], "Events"), ne, fint(ne), stat="events on the neutral-prompt traces (faithfulness pass)", src="REBUTTAL/W3.6/KI-A-orig/faithfulness2.json", section=sec)
            row.append(fint(ne) if ne is not None else PEND)
            for k in (8, 40):
                g, r_ = dig(orig, ph, "knockin", str(k), "global"), dig(orig, ph, "knockin", str(k), "random")
                gt = R.cell(("Neutral", "Orig", PH[ph], "Ki", "K" + words(k)), g, fnum(g, 2), stat="knock-in of HD-001's original global set on the neutral traces, median over notes", src="REBUTTAL/W3.6/KI-A-orig/faithfulness2.json", section=sec)
                rt = R.cell(("Neutral", "Orig", PH[ph], "Ki", "K" + words(k), "Rand"), r_, fnum(r_, 2), stat="random floor", src="REBUTTAL/W3.6/KI-A-orig/faithfulness2.json", section=sec)
                wn = dig(orig, ph, "wins_ki_global_vs_random", str(k))
                wt_ = R.cell(("Neutral", "Orig", PH[ph], "Ki", "K" + words(k), "Wins"), wn and wn[0], wn and f"{wn[0]}/{wn[1]}", stat="notes where global > random", src="REBUTTAL/W3.6/KI-A-orig/faithfulness2.json", section=sec)
                row += [pn.with_rand(gt, rt), wt_]
            # the same cells under the original prompt on the same notes (the 30-note view)
            g = dig(view, ph, "knockin", "40", "global")
            row.append(R.cell(("Neutral", "View", PH[ph], "Ki", "KForty"), g, fnum(g, 2), stat="HD-001's own knock-in at k = 40 restricted to the same 30 notes (original prompt)", src="REBUTTAL/W3.6/HD-001-view30/faithfulness2.json", section=sec))
            body.append(row)
        body.append("mid")
        body.append(("panel", r"\textit{Sets re-ranked on the neutral traces: overlap with HD-001's rankings, and their own knock-in at $k=40$}", 7))
        for ph in ("P1", "P2C"):
            c2 = w["criteria"]["2_reranked_top40_overlap"][ph]
            R.add(("Neutral", "Overlap", PH[ph], "Forty"), c2["overlap40"], str(c2["overlap40"]), stat="re-ranked top-40 shared with HD-001's top-40", src=src, section=sec)
            sh8 = len(set(c2["top8_neutral"]) & set(c2["top8_hd001"]))
            R.add(("Neutral", "Overlap", PH[ph], "Eight"), sh8, str(sh8), stat="re-ranked top-8 shared with HD-001's top-8", src=src, section=sec)
            g = dig(hda, ph, "knockin", "40", "global"); r_ = dig(hda, ph, "knockin", "40", "random")
            gt = R.cell(("Neutral", "Reranked", PH[ph], "Ki", "KForty"), g, fnum(g, 2), stat="knock-in of the re-ranked global set, median over the 30 notes", src="REBUTTAL/W3.6/HD-A/faithfulness2.json", section=sec)
            rt = R.cell(("Neutral", "Reranked", PH[ph], "Ki", "KForty", "Rand"), r_, fnum(r_, 2), stat="random floor", src="REBUTTAL/W3.6/HD-A/faithfulness2.json", section=sec)
            body.append([PHL[ph], "", r"\multicolumn{2}{l}{top-40 shared %s/40; top-8 shared %d/8}" % (c2["overlap40"], sh8), r"\multicolumn{2}{l}{knock-in $k=40$ %s}" % pn.with_rand(gt, rt), R.items[f"Neutral.View.{PH[ph]}.Ki.KForty"]["text"]])
        c3 = w["criteria"]["3_window_locus_share"]
        for who, wt, cat in (("neutral", "Neutral", c3["neutral_categories"]), ("hd001", "View", c3["hd001_categories"])):
            R.add(("Neutral", wt, "Locus", "Mentions"), cat["n"], fint(cat["n"]), stat="chapter mentions", src=src, section=sec)
            for k_, kt in (("window", "WindowPct"), ("inherited", "InheritedPct"), ("probe_fail", "ProbeFailPct"), ("at_q", "AtQPct")):
                R.add(("Neutral", wt, "Locus", kt), cat[k_], fpct(cat[k_]), stat=f"share of mentions: {k_}", src=src, section=sec)
            R.add(("Neutral", wt, "Locus", "DMedian"), cat["d_median"], fint(cat["d_median"]), stat="median locus distance (tokens before the letter)", src=src, section=sec)
        c4 = w["criteria"]["4_prose_vs_emission_top8"]
        R.add(("Neutral", "ProseEmissionShared"), c4["shared"], str(c4["shared"]), stat="prose-time top-8 heads shared with the emission top-8 (neutral traces)", src=src, section=sec)
        ov = len(set(c4["prose_top8"]) & set(hd1l["P1_locus"]["ranking_contrast"][:8])) if hd1l else None
        R.add(("Neutral", "ProseTopEightSharedHDOne"), ov, str(ov) if ov is not None else None, stat="neutral prose-time top-8 shared with HD-001's prose-time top-8", src=src, section=sec)
        for i, h in enumerate(c4["prose_top8"]):
            R.add(("Neutral", "ProseTop", words(i + 1)), h, pn.head_tex(h), stat="neutral prose-time top-8", src=src, section=sec)
        body.append("mid")
        body.append(("panel", r"\textit{Prose locus on the same 30 notes}", 7))
        body.append(["window share / inherited / probe failure", "", r"\multicolumn{2}{l}{neutral: %s / %s / %s (median $d$ %s)}" % (fpct(c3["neutral_categories"]["window"]), fpct(c3["neutral_categories"]["inherited"]), fpct(c3["neutral_categories"]["probe_fail"]), fint(c3["neutral_categories"]["d_median"])),
                     r"\multicolumn{3}{l}{original prompt: %s / %s / %s (median $d$ %s)}" % (fpct(c3["hd001_categories"]["window"]), fpct(c3["hd001_categories"]["inherited"]), fpct(c3["hd001_categories"]["probe_fail"]), fint(c3["hd001_categories"]["d_median"]))])
        body.append(["prose-time top-8 $\\cap$ emission top-8", "", r"\multicolumn{5}{l}{%d of 8 (HD-001: %s of 8); %s of the 8 prose-time heads are HD-001's}" % (c4["shared"], R.items["Locus.OverlapEmission.KEight"]["text"], ov)])
    T["tab_neutral.tex"] = pn.tabular("@{}l r cc cc c@{}",
                                      [r" & & \multicolumn{2}{c}{$k=8$} & \multicolumn{2}{c}{$k=40$} & original prompt, \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
                                       r"Event & events & recovery (random) & notes & recovery (random) & notes & same notes, $k=40$ \\"],
                                      body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
                                      note="App. B instruction-control table (tab:app-neutral). w36a_read.py; knock-in of HD-001's sets from REBUTTAL/W3.6/KI-A-orig (read_knockin.py --no-attr),\n"
                                           "the re-ranked sets from HD-A, HD-001's own cells on the same 30 notes from the HD-001-view30 symlink view; locus from read_locus.py on both.")

    # ================================================================== S2-A: key-side intervention
    sec = "Key-side intervention on the named read-side heads (S2-A; REBUTTAL/S2-A/teacher_readout.json; read_key_intervene.py)"
    ka = jload(REB / "S2-A/teacher_readout.json")
    body = []
    if ka:
        src = "REBUTTAL/S2-A/teacher_readout.json"
        R.add(("KeyAbl", "MinEffect"), ka["min_effect"], fnum(ka["min_effect"], 1), stat="head-effect threshold (nats) for the share", src=src, section=sec)
        rows = [("P1:L26H36", "LTwentySixHThirtySix", r"region reader \head{26}{36}", "region_vs_rand", r"\Pone; the emitted chapter's lines"),
                ("P1:L28H21", "LTwentyEightHTwentyOne", r"region reader \head{28}{21}", "region_vs_rand", r"\Pone; the emitted chapter's lines"),
                ("P2C:L30H11", "LThirtyHEleven", r"near-miss loop-back \head{30}{11}", "trace_vs_rand_tr", r"\Ptwoc; earlier mentions of the sibling"),
                ("P2C:L38H39", "LThirtyEightHThirtyNine", r"\head{38}{39}", "trace_vs_rand_tr", r"\Ptwoc; earlier mentions of the sibling"),
                ("P2C:SET", "Set", r"\head{30}{11} $+$ \head{38}{39}", "trace_vs_rand_tr", r"\Ptwoc; earlier mentions of the sibling"),
                ("P2C:SET", "SetLine", r"\head{30}{11} $+$ \head{38}{39}", "line_vs_rand_ln", r"\Ptwoc; the sibling's inventory line (secondary)")]
        for key, tok, lab, comp, what in rows:
            c = ka["cells"][key]; d = c[comp]
            toks = ("KeyAbl", tok)
            if comp != "line_vs_rand_ln":
                R.add(toks + ("Events",), c["events"], fint(c["events"]), stat="events", src=src, section=sec)
                R.add(toks + ("EMedian",), c["E_median"], fsgn(c["E_median"], 2), stat="median head effect E = m_clean - m_ablated (nats)", src=src, section=sec)
                R.add(toks + ("EMean",), c["E_mean"], fsgn(c["E_mean"], 2), stat="mean head effect", src=src, section=sec)
                R.add(toks + ("FracAbove",), c["frac_E_above"], fpct(c["frac_E_above"]), stat="events with E above the threshold", src=src, section=sec)
            R.add(toks + ("DNamedMedian",), d["D_named_median"], fsgn(d["D_named_median"], 2), stat="median key-side effect of blocking the named keys (nats)", src=src, section=sec)
            R.add(toks + ("DNamedMean",), d["D_named_mean"], fsgn(d["D_named_mean"], 2), stat="mean", src=src, section=sec)
            R.add(toks + ("DCtrlMedian",), d["D_ctrl_median"], fsgn(d["D_ctrl_median"], 2), stat="median effect of blocking the matched control keys", src=src, section=sec)
            R.add(toks + ("DCtrlMean",), d["D_ctrl_mean"], fsgn(d["D_ctrl_mean"], 2), stat="mean", src=src, section=sec)
            R.add(toks + ("Share",), d["share_named_median"], fnum(d["share_named_median"], 2), stat="median of D_named / E over events with E above the threshold", src=src, section=sec)
            R.add(toks + ("ShareN",), d["events_E_above"], fint(d["events_E_above"]), stat="events in that median", src=src, section=sec)
            for unit, ut in (("by_note", "Note"), ("by_patient", "Patient")):
                e = d[unit]
                R.add(toks + (ut, "Mean"), e["mean"], fsgn(e["mean"], 3), stat=f"per-{ut.lower()} mean of D_named - D_control", src=src, section=sec)
                R.add(toks + (ut, "Lo"), e["ci"][0], fsgn(e["ci"][0], 3), stat="bootstrap 95% CI low", src=src, section=sec)
                R.add(toks + (ut, "Hi"), e["ci"][1], fsgn(e["ci"][1], 3), stat="high", src=src, section=sec)
                R.add(toks + (ut, "Higher"), e["higher"], str(e["higher"]), stat="units higher", src=src, section=sec)
                R.add(toks + (ut, "Lower"), e["lower"], str(e["lower"]), stat="lower", src=src, section=sec)
                R.add(toks + (ut, "N"), e["n"], str(e["n"]), stat="units", src=src, section=sec)
                R.add(toks + (ut, "P"), e["sign_p"], fp(e["sign_p"]), stat="sign test", src=src, section=sec)
                R.add(toks + (ut, "WilcoxonP"), e["wilcoxon_p"], fp(e["wilcoxon_p"]), stat="Wilcoxon", src=src, section=sec)
            e = d["by_note"]
            body.append([lab, what, f"{fsgn(c['E_median'], 2)} / {fsgn(c['E_mean'], 2)} ({fpct(c['frac_E_above'])})", f"{fsgn(d['D_named_median'], 2)} / {fsgn(d['D_named_mean'], 2)}",
                         f"{fsgn(d['D_ctrl_median'], 2)} / {fsgn(d['D_ctrl_mean'], 2)}", f"{fnum(d['share_named_median'], 2)} ({fint(d['events_E_above'])})",
                         r"\genstack{\pci{%s}{%s}{%s}}{%d/%d, $p$ %s}" % (fsgn(e["mean"], 2), fsgn(e["ci"][0], 2), fsgn(e["ci"][1], 2), e["higher"], e["lower"], fp(e["sign_p"]))])
    T["tab_keyabl.tex"] = pn.tabular("@{}l l c c c c c@{}",
                                     [r"Head & event; named keys & \genhead{head effect $E$}{median / mean (share $> 0.1$)} & \genhead{named keys blocked}{median / mean} & \genhead{matched control}{median / mean} & \genhead{share of $E$}{median (events)} & \genhead{named $-$ control, per note}{mean [95\% CI]; higher/lower; $p$} \\"],
                                     body, pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
                                     note="App. E key-side intervention (tab:app-keyabl). read_key_intervene.py over REBUTTAL/S2-A/teacher: at the decision token the named head cannot attend\n"
                                          "to the named keys (removed from its softmax, renormalized); D = m_reference - m_masked with an empty-mask reference; E = the head's\n"
                                          "mean-ablation effect; the control blocks the same number of matched tokens (other chapters' whole lines / other codes' whole mentions).")

    # ================================================================== S2-B: residual swap
    sec = "Residual swap at the locus vs the code token (S2-B; REBUTTAL/S2-B/teacher_readout.json; read_resid_swap.py)"
    rs = jload(REB / "S2-B/teacher_readout.json")
    if rs:
        src = "REBUTTAL/S2-B/teacher_readout.json"
        R.add(("Resid", "Mentions"), rs["n_mentions"], fint(rs["n_mentions"]), stat="window mentions with a different-chapter donor in the same note", src=src, section=sec)
        R.add(("Resid", "Notes"), rs["natural_drop_at_lstar"]["note"]["n"], str(rs["natural_drop_at_lstar"]["note"]["n"]), stat="notes with a donor", src=src, section=sec)
        R.add(("Resid", "LStar"), rs["l_star"], str(rs["l_star"]), stat="analysis layer: largest median forced drop under the tail swap", src=src, section=sec)
        R.add(("Resid", "FlipLayer"), rs["code_flip_layer"], str(rs["code_flip_layer"]), stat="first grid layer where the code-token swap turns the median natural target margin negative", src=src, section=sec)
        R.add(("Resid", "Ratio"), rs["transport_ratio_median"], fnum(rs["transport_ratio_median"], 2), stat="median natural / forced drop under the tail swap at l*, mentions with dF >= 1 nat", src=src, section=sec)
        R.add(("Resid", "NBig"), rs["n_big"], fint(rs["n_big"]), stat="mentions with dF >= 1 nat", src=src, section=sec)
        prof = {k: {p["layer"]: p for p in v} for k, v in rs["profile"].items()}
        ls = rs["l_star"]
        R.add(("Resid", "ForcedDropLStar"), prof["tail_F"][ls]["target_drop_median"], fnum(prof["tail_F"][ls]["target_drop_median"], 1), stat="median forced drop of the target letter at l*, tail swap (nats)", src=src, section=sec)
        R.add(("Resid", "NaturalDropLStar"), prof["tail_N"][ls]["target_drop_median"], fnum(prof["tail_N"][ls]["target_drop_median"], 1), stat="median natural drop at the code, tail swap at l*", src=src, section=sec)
        R.add(("Resid", "DonorRiseLStar"), prof["tail_N"][ls]["donor_rise_median"], fnum(prof["tail_N"][ls]["donor_rise_median"], 1), stat="median natural rise of the donor letter at the code", src=src, section=sec)
        for L, lt in ((12, "Twelve"), (16, "Sixteen"), (20, "Twenty"), (24, "TwentyFour")):
            if L in prof["tail_F"] and prof["tail_F"][L]["target_drop_median"]:
                r_ = prof["tail_N"][L]["target_drop_median"] / prof["tail_F"][L]["target_drop_median"]
                R.add(("Resid", "RatioMedians", "L" + lt), r_, fnum(r_, 2), stat="natural / forced median drops under the tail swap at this layer (ratio of medians)", src=src, section=sec)
        for L, lt in ((20, "Twenty"), (24, "TwentyFour"), (28, "TwentyEight"), (39, "ThirtyNine")):
            R.add(("Resid", "Code", "L" + lt, "Drop"), prof["code_N"][L]["target_drop_median"], fnum(prof["code_N"][L]["target_drop_median"], 1), stat="median natural drop of the target letter, code-token swap at this layer", src=src, section=sec)
            R.add(("Resid", "Code", "L" + lt, "Rise"), prof["code_N"][L]["donor_rise_median"], fnum(prof["code_N"][L]["donor_rise_median"], 1), stat="median rise of the donor letter", src=src, section=sec)
        R.add(("Resid", "Locus", "LSixteen", "Forced"), prof["locus_F"][16]["target_drop_median"], fnum(prof["locus_F"][16]["target_drop_median"], 1), stat="forced drop, locus-token swap at L16", src=src, section=sec)
        R.add(("Resid", "Locus", "LSixteen", "Natural"), prof["locus_N"][16]["target_drop_median"], fnum(prof["locus_N"][16]["target_drop_median"], 1), stat="natural drop, locus-token swap at L16", src=src, section=sec)
        for what, wt in (("natural_drop_at_lstar", "NaturalDrop"), ("donor_rise_at_lstar", "DonorRise")):
            for unit, ut in (("note", "Note"), ("patient", "Patient")):
                e = rs[what][unit]
                toks = ("Resid", wt, ut)
                R.add(toks + ("Mean",), e["mean"], fsgn(e["mean"], 2), stat=f"per-{unit} mean (nats)", src=src, section=sec)
                R.add(toks + ("Lo",), e["ci"][0], fsgn(e["ci"][0], 2), stat="bootstrap 95% CI low", src=src, section=sec)
                R.add(toks + ("Hi",), e["ci"][1], fsgn(e["ci"][1], 2), stat="high", src=src, section=sec)
                R.add(toks + ("Higher",), e["higher"], str(e["higher"]), stat="units higher", src=src, section=sec)
                R.add(toks + ("Lower",), e["lower"], str(e["lower"]), stat="lower", src=src, section=sec)
                R.add(toks + ("N",), e["n"], str(e["n"]), stat="units", src=src, section=sec)
                R.add(toks + ("P",), e["sign_p"], fp(e["sign_p"]), stat="sign test", src=src, section=sec)
        F["resid"] = {"grid": rs["grid"], "profile": rs["profile"], "l_star": ls, "code_flip_layer": rs["code_flip_layer"], "n_mentions": rs["n_mentions"], "transport_ratio_median": rs["transport_ratio_median"]}

    # ================================================================== S2-C: the second teacher
    sec = "A second teacher, QwQ-32B (S2-C; REBUTTAL/S2-C/HD-QWQ/{faithfulness2,locus,locus_sets,head_sets_contrast,head_sets_locus}.json, TR-QWQ/events_vs_teacher.json)"
    Q = REB / "S2-C/HD-QWQ"
    qf, ql, qs_, qc, qhl = (jload(Q / f) for f in ("faithfulness2.json", "locus.json", "locus_sets.json", "head_sets_contrast.json", "head_sets_locus.json"))
    tf, tl, ts_, tc, thl = (jload(A / "HD-001" / f) for f in ("faithfulness2.json", "locus.json", "locus_sets.json", "head_sets_contrast.json", "head_sets_locus.json"))
    ev = jload(REB / "S2-C/TR-QWQ/events_vs_teacher.json")
    body = []
    if qf:
        src = "REBUTTAL/S2-C/HD-QWQ/faithfulness2.json (read_knockin.py)"
        R.add(("Second", "Layers"), 64, "64", stat="QwQ-32B decoder layers", src="model config", section=sec)
        R.add(("Second", "Heads"), 40, "40", stat="attention heads per layer", src="model config", section=sec)
        for ph in ("P1", "P2", "P2C"):
            row = [PHL[ph]]
            ne = dig(qf, ph, "n_events"); te = dig(tf, ph, "n_events")
            R.add(("Second", PH[ph], "Events"), ne, fint(ne), stat="events in the faithfulness pass (QwQ-32B)", src=src, section=sec)
            row.append(f"{fint(ne)} / {fint(te)}")
            for k in (8, 40):
                g, r_ = dig(qf, ph, "knockin", str(k), "global"), dig(qf, ph, "knockin", str(k), "random")
                g0 = dig(tf, ph, "knockin", str(k), "global")
                gt = R.cell(("Second", PH[ph], "Ki", "K" + words(k)), g, fnum(g, 2), stat="knock-in recovery of QwQ's global set, median over notes", src=src, section=sec)
                rt = R.cell(("Second", PH[ph], "Ki", "K" + words(k), "Rand"), r_, fnum(r_, 2), stat="random floor", src=src, section=sec)
                wn = dig(qf, ph, "wins_ki_global_vs_random", str(k))
                wt_ = R.cell(("Second", PH[ph], "Ki", "K" + words(k), "Wins"), wn and wn[0], wn and f"{wn[0]}/{wn[1]}", stat="notes where global > random", src=src, section=sec)
                row += [f"{pn.with_rand(gt, rt)} / {fnum(g0, 2)}", wt_]
            n, n0 = dig(qf, ph, "necessity", "40", "global"), dig(tf, ph, "necessity", "40", "global")
            nt = R.cell(("Second", PH[ph], "Nec", "KForty"), n, fnum(n, 2), stat="necessity of the global top-40, median over notes", src=src, section=sec)
            wn = dig(qf, ph, "wins_nec_global_vs_random", "40")
            R.add(("Second", PH[ph], "Nec", "KForty", "Wins"), wn and wn[0], wn and f"{wn[0]}/{wn[1]}", stat="notes where global > random (necessity)", src=src, section=sec)
            row.append(f"{nt} / {fnum(n0, 2)}")
            body.append(row)
        ex = qf.get("P2C_exact")
        if ex:
            top = ex["ranking_exact_merged"][0]; i0 = pn.head_index_general(top, 40) if hasattr(pn, "head_index_general") else None
            def hidx(h):
                m = re.fullmatch(r"L(\d+)H(\d+)", h); return int(m.group(1)) * 40 + int(m.group(2))
            R.add(("Second", "Exact", "TopHead"), top, pn.head_tex(top), stat="exact-merged P2C ranking, first head", src=src, section=sec)
            R.add(("Second", "Exact", "TopI"), ex["I"][hidx(top)], fsgn(ex["I"][hidx(top)], 2), stat="its exact-merged importance (nats)", src=src, section=sec)
            R.add(("Second", "Exact", "TopLo"), ex["ci_lo"][hidx(top)], fsgn(ex["ci_lo"][hidx(top)], 2), stat="95% bootstrap CI low", src=src, section=sec)
            R.add(("Second", "Exact", "TopHi"), ex["ci_hi"][hidx(top)], fsgn(ex["ci_hi"][hidx(top)], 2), stat="high", src=src, section=sec)
            sec_h = ex["ranking_exact_merged"][1]
            R.add(("Second", "Exact", "SecondHead"), sec_h, pn.head_tex(sec_h), stat="second head", src=src, section=sec)
            R.add(("Second", "Exact", "SecondI"), ex["I"][hidx(sec_h)], fsgn(ex["I"][hidx(sec_h)], 2), stat="its importance", src=src, section=sec)
            R.add(("Second", "Exact", "PearsonMedian"), ex["pearson_A_vs_exact_median"], fnum(ex["pearson_A_vs_exact_median"], 2), stat="median per-event Pearson of first-order vs exact effects", src=src, section=sec)
            R.add(("Second", "Exact", "TopFortyOverlap"), ex["top40_overlap_with_first_order"], str(ex["top40_overlap_with_first_order"]), stat="exact-merged vs first-order top-40 overlap", src=src, section=sec)
        if qc and tc:
            for a, b in (("P1", "P2C"), ("P2", "P2C"), ("P1", "P2")):
                for k, kt in ((8, "Eight"), (40, "Forty")):
                    v = len(set(qc[a]["ranking_contrast"][:k]) & set(qc[b]["ranking_contrast"][:k]))
                    v0 = len(set(tc[a]["ranking_contrast"][:k]) & set(tc[b]["ranking_contrast"][:k]))
                    R.add(("Second", "Overlap", PH[a] + PH[b], kt), v, str(v), stat=f"QwQ {a} and {b} top-{k} shared", src="REBUTTAL/S2-C/HD-QWQ/head_sets_contrast.json", section=sec)
                    R.add(("Teacher", "Overlap", PH[a] + PH[b], kt), v0, str(v0), stat=f"Qwen3-14B {a} and {b} top-{k} shared", src="HD-001/head_sets_contrast.json", section=sec)
            for ph in ("P1", "P2C"):
                lays = sorted(int(re.match(r"L(\d+)", h).group(1)) for h in qc[ph]["ranking_contrast"][:40])
                R.add(("Second", PH[ph], "TopFortyLayerMin"), lays[0], str(lays[0]), stat="lowest layer of the top-40", src="REBUTTAL/S2-C/HD-QWQ/head_sets_contrast.json", section=sec)
                R.add(("Second", PH[ph], "TopFortyLayerMax"), lays[-1], str(lays[-1]), stat="highest layer", src="REBUTTAL/S2-C/HD-QWQ/head_sets_contrast.json", section=sec)
                R.add(("Second", PH[ph], "TopFortyLastTwoLayers"), sum(1 for l in lays if l >= 62), str(sum(1 for l in lays if l >= 62)), stat="top-40 heads in the last two layers (L62-L63)", src="REBUTTAL/S2-C/HD-QWQ/head_sets_contrast.json", section=sec)
            for i, h in enumerate(qc["P2C"]["ranking_contrast"][:3]):
                R.add(("Second", "PTwoC", "Top", words(i + 1)), h, pn.head_tex(h), stat="QwQ P2C contrast ranking", src="REBUTTAL/S2-C/HD-QWQ/head_sets_contrast.json", section=sec)
    T["tab_second.tex"] = pn.tabular("@{}l c cc cc c@{}",
                                     [r" & & \multicolumn{2}{c}{knock-in, $k=8$} & \multicolumn{2}{c}{knock-in, $k=40$} & necessity, $k=40$ \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
                                      r"Event & events (QwQ / Qwen3-14B) & QwQ (random) / Qwen3-14B & notes & QwQ (random) / Qwen3-14B & notes & QwQ / Qwen3-14B \\"],
                                     body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
                                     note="Second-teacher table (tab:app-second). read_knockin.py over REBUTTAL/S2-C/HD-QWQ (QwQ-32B's own contrast rankings, the HD-001 instrument unchanged)\n"
                                          "beside HD-001's cells; medians over notes of per-note means; notes = notes where the global set beats random (of 100).")
    # locus of the second teacher
    body = []
    if ql and tl:
        src = "REBUTTAL/S2-C/HD-QWQ/locus.json (read_locus.py)"
        ca, ta = ql["categories"]["all"], tl["categories"]["all"]
        R.add(("Second", "Locus", "Mentions"), ca["n"], fint(ca["n"]), stat="chapter mentions", src=src, section=sec)
        for k_, kt in (("window", "WindowPct"), ("inherited", "InheritedPct"), ("probe_fail", "ProbeFailPct"), ("at_q", "AtQPct")):
            R.add(("Second", "Locus", kt), ca[k_], fpct(ca[k_], 1), stat=f"share of mentions: {k_}", src=src, section=sec)
        R.add(("Second", "Locus", "DMedian"), ca["d_median"], fint(ca["d_median"]), stat="median locus distance (tokens before the letter)", src=src, section=sec)
        R.add(("Second", "Locus", "DPTen"), ca["d_p10_p90"][0], fint(ca["d_p10_p90"][0]), stat="10th percentile", src=src, section=sec)
        R.add(("Second", "Locus", "DPNinety"), ca["d_p10_p90"][1], fint(ca["d_p10_p90"][1]), stat="90th percentile", src=src, section=sec)
        pm = ql["categories"]["per_note_median"]["window"]
        R.add(("Second", "Locus", "WindowPerNoteMedian"), pm, fpct(pm), stat="per-note median window share", src=src, section=sec)
        g = ql["categories"]["gold"]
        R.add(("Second", "Locus", "GoldWindowPct"), g["window"], fpct(g["window"]), stat="gold mentions with a window locus", src=src, section=sec)
        R.add(("Second", "Locus", "GoldN"), g["n"], fint(g["n"]), stat="gold mentions", src=src, section=sec)
        ov = ql["rankings"]["win_all"]["overlap_emission"]
        for k, kt in (("8", "Eight"), ("16", "Sixteen"), ("40", "Forty")):
            R.add(("Second", "Locus", "OverlapEmission", "K" + kt), ov[k], str(ov[k]), stat=f"prose-time top-{k} shared with the emission top-{k}", src=src, section=sec)
        if qhl:
            top40 = qhl["P1_locus"]["ranking_contrast"][:40]
            lays = sorted(int(re.match(r"L(\d+)", h).group(1)) for h in top40)
            R.add(("Second", "Locus", "LayerMedian"), int(np.median(lays)), str(int(np.median(lays))), stat="median layer of the prose-time top-40", src="REBUTTAL/S2-C/HD-QWQ/head_sets_locus.json", section=sec)
            R.add(("Second", "Locus", "LayerMin"), lays[0], str(lays[0]), stat="lowest", src="REBUTTAL/S2-C/HD-QWQ/head_sets_locus.json", section=sec)
            R.add(("Second", "Locus", "LayerMax"), lays[-1], str(lays[-1]), stat="highest", src="REBUTTAL/S2-C/HD-QWQ/head_sets_locus.json", section=sec)
            for i, h in enumerate(qhl["P1_locus"]["ranking_contrast"][:3]):
                R.add(("Second", "Locus", "TopHead", words(i + 1)), h, pn.head_tex(h), stat="QwQ prose-time ranking", src="REBUTTAL/S2-C/HD-QWQ/head_sets_locus.json", section=sec)
            shared = set(qhl["P1_locus"]["ranking_contrast"][:8]) & set(qc["P1"]["ranking_contrast"][:8]) if qc else set()
            R.add(("Second", "Locus", "SharedHead"), ", ".join(sorted(shared)) or "none", ", ".join(pn.head_tex(h) for h in sorted(shared)) or "none", stat="the prose-time top-8 head(s) also in the emission top-8", src="REBUTTAL/S2-C/HD-QWQ/head_sets_locus.json", section=sec)
        if thl:
            lays0 = sorted(int(re.match(r"L(\d+)", h).group(1)) for h in thl["P1_locus"]["ranking_contrast"][:40])
            R.add(("Locus", "TopForty", "LayerMedian"), int(np.median(lays0)), str(int(np.median(lays0))), stat="median layer of Qwen3-14B's prose-time top-40", src="HD-001/head_sets_locus.json", section=sec)
        fa = ql["faithfulness"]["all"]
        for key, tok in (("emis_top8", "EmisTopEight"), ("emis_top16", "EmisTopSixteen"), ("emis_top40", "EmisTopForty"), ("emis_top16_win", "EmisTopSixteenWin"), ("emis_top16_suf", "EmisTopSixteenSuf"),
                         ("loc_top16_win", "LocTopSixteenWin"), ("loc_top16_suf", "LocTopSixteenSuf"), ("rand8", "RandEight"), ("rand40", "RandForty")):
            v = dig(fa, key, "median")
            R.add(("Second", "LocusA", tok), v, fsgn(v, 2), stat="pass A: share of the forced margin destroyed, median over notes", src=src, section=sec)
        body.append(["chapter mentions", fint(ca["n"]), fint(ta["n"])])
        body.append(["locus in the reasoning window", fpct(ca["window"], 1), fpct(ta["window"], 1)])
        body.append(["at the code token / inherited / probe never decisive", f"{fpct(ca['at_q'], 1)} / {fpct(ca['inherited'], 1)} / {fpct(ca['probe_fail'], 1)}", f"{fpct(ta['at_q'], 1)} / {fpct(ta['inherited'], 1)} / {fpct(ta['probe_fail'], 1)}"])
        body.append(["gold mentions with a window locus", f"{fpct(g['window'])} ({fint(g['n'])})", f"{fpct(tl['categories']['gold']['window'])} ({fint(tl['categories']['gold']['n'])})"])
        body.append(["median locus distance (tokens; p10--p90)", f"{fint(ca['d_median'])} ({fint(ca['d_p10_p90'][0])}--{fint(ca['d_p10_p90'][1])})", f"{fint(ta['d_median'])} ({fint(ta['d_p10_p90'][0])}--{fint(ta['d_p10_p90'][1])})"])
        body.append(["prose-time top-40: median layer (of layers)", f"{R.items['Second.Locus.LayerMedian']['text']} (64)" if "Second.Locus.LayerMedian" in R.items else PEND, f"{R.items['Locus.TopForty.LayerMedian']['text']} (40)" if "Locus.TopForty.LayerMedian" in R.items else PEND])
        body.append(["prose-time top-8 / top-40 shared with the emission set", f"{ov['8']} / {ov['40']}", f"{tl['rankings']['win_all']['overlap_emission']['8']} / {tl['rankings']['win_all']['overlap_emission']['40']}"])
        body.append("mid")
        body.append(("panel", r"\textit{Exact ablation at the locus (share of the forced margin destroyed; medians over notes)}", 3))
        tfa = tl["faithfulness"]["all"]
        for key, lab in (("emis_top16", "emission top-16, window and suffix"), ("emis_top16_win", "emission top-16, window positions only"), ("emis_top16_suf", "emission top-16, suffix only"),
                         ("loc_top16_win", "the mention's own locus top-16, window only"), ("rand16", "random-16")):
            body.append([lab, fsgn(dig(fa, key, "median"), 2), fsgn(dig(tfa, key, "median"), 2)])
        if qs_ and ts_:
            body.append("mid")
            body.append(("panel", r"\textit{The fixed global prose-time set (pass B): window only / suffix only / both}", 3))
            for k in (8, 16, 40):
                cells_ = []
                for J, who in ((qs_, "Second"), (ts_, "Locus")):
                    vals = [dig(J, "necessity", "all", f"prose_top{k}_win", "median"), dig(J, "necessity", "all", f"prose_top{k}_suf", "median"), dig(J, "necessity", "all", f"prose_top{k}", "median")]
                    if who == "Second":
                        for v, tok in zip(vals, ("Win", "Suf", "Both")):
                            R.add(("Second", "LocusB", "K" + words(k), tok), v, fsgn(v, 2), stat=f"pass B: global prose-time top-{k} mean-ablated ({tok}), median over notes", src="REBUTTAL/S2-C/HD-QWQ/locus_sets.json", section=sec)
                        rv = dig(J, "necessity", "all", f"rand{k}_win", "median")
                        R.add(("Second", "LocusB", "K" + words(k), "RandWin"), rv, fsgn(rv, 2), stat="random-k, window", src="REBUTTAL/S2-C/HD-QWQ/locus_sets.json", section=sec)
                    else:
                        for v, tok in zip(vals[1:], ("Suf", "Both")):
                            R.add(("Locus", "Prose" + tok, "K" + words(k)), v, fsgn(v, 2), stat=f"HD-001 pass B: global prose-time top-{k} ({tok}), median over notes", src="HD-001/locus_sets.json", section=sec)
                    cells_.append(" / ".join(fsgn(v, 2) for v in vals))
                body.append([f"prose-time top-{k}", cells_[0], cells_[1]])
            for J, who in ((qs_, "Second"), (ts_, "Locus")):
                rd = J["read"]["locus"]
                for grp, gt in (("prose_top", "Prose"), ("random", "Random"), ("emission_top", "Emission")):
                    for cat, ct in (("note", "Note"), ("region", "Region")):
                        if who == "Second":
                            R.add(("Second", "Read", gt, ct), rd[grp][cat], fnum(rd[grp][cat], 2), stat=f"attention share on the {cat} at the locus token, {grp} 16", src="REBUTTAL/S2-C/HD-QWQ/locus_sets.json", section=sec)
                sg = rd.get("sign_region")
                if who == "Second" and sg:
                    R.add(("Second", "Read", "SignRegion", "Wins"), sg[0], str(sg[0]), stat="notes where the prose-time set's region share > random", src="REBUTTAL/S2-C/HD-QWQ/locus_sets.json", section=sec)
                    R.add(("Second", "Read", "SignRegion", "N"), sg[1], str(sg[1]), stat="notes", src="REBUTTAL/S2-C/HD-QWQ/locus_sets.json", section=sec)
                elif sg:
                    R.add(("Locus", "Read", "SignRegion", "Wins"), sg[0], str(sg[0]), stat="HD-001: notes where the prose-time set's region share > random", src="HD-001/locus_sets.json", section=sec)
            body.append("mid")
            body.append(("panel", r"\textit{Attention at the locus token (prose-time top-16; random-16 in parentheses)}", 3))
            body.append(["share on the note", f"{fnum(qs_['read']['locus']['prose_top']['note'], 2)} ({fnum(qs_['read']['locus']['random']['note'], 2)})", f"{fnum(ts_['read']['locus']['prose_top']['note'], 2)} ({fnum(ts_['read']['locus']['random']['note'], 2)})"])
            body.append(["share on the emitted chapter's lines", f"{fnum(qs_['read']['locus']['prose_top']['region'], 2)} ({fnum(qs_['read']['locus']['random']['region'], 2)})", f"{fnum(ts_['read']['locus']['prose_top']['region'], 2)} ({fnum(ts_['read']['locus']['random']['region'], 2)})"])
    if ev:
        gens = [e["gen_tokens"] for e in ev]; caps = sum(1 for e in ev if e["hit_cap"])
        R.add(("Second", "Trace", "GenTokensMedian"), int(np.median(gens)), fint(int(np.median(gens))), stat="median generated tokens per trace (QwQ-32B)", src="REBUTTAL/S2-C/TR-QWQ/events_vs_teacher.json", section=sec)
        R.add(("Second", "Trace", "HitCap"), caps, str(caps), stat="traces that reached the 16,384-token cap", src="REBUTTAL/S2-C/TR-QWQ/events_vs_teacher.json", section=sec)
        R.add(("Second", "Trace", "N"), len(ev), str(len(ev)), stat="traces", src="REBUTTAL/S2-C/TR-QWQ/events_vs_teacher.json", section=sec)
        tg = [e["qwen3_14b"]["n_tokens"] for e in ev]
        R.add(("Second", "Trace", "TeacherGenTokensMedian"), int(np.median(tg)), fint(int(np.median(tg))), stat="median generated tokens of the Qwen3-14B teacher on the same examples", src="REBUTTAL/S2-C/TR-QWQ/events_vs_teacher.json", section=sec)
        for ph in ("P1", "P2", "P2C"):
            R.add(("Second", "AllEvents", PH[ph]), sum(e["candidate"][ph] for e in ev), fint(sum(e["candidate"][ph] for e in ev)), stat="decision events over the 100 traces (QwQ)", src="REBUTTAL/S2-C/TR-QWQ/events_vs_teacher.json", section=sec)
            R.add(("Second", "AllEvents", PH[ph], "Teacher"), sum(e["qwen3_14b"][ph] for e in ev), fint(sum(e["qwen3_14b"][ph] for e in ev)), stat="the same for Qwen3-14B", src="REBUTTAL/S2-C/TR-QWQ/events_vs_teacher.json", section=sec)
    T["tab_second_locus.tex"] = pn.tabular("@{}l c c@{}", [r"Quantity & QwQ-32B & \teacher{} (HD-001) \\"], body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                           note="Second-teacher locus table (tab:app-second-locus). read_locus.py and read_locus_sets.py over REBUTTAL/S2-C/HD-QWQ beside HD-001's readouts;\n"
                                                "the prose-locus pass used the same forcing suffix, step and threshold.")

    # ================================================================== S2-E: suffix sensitivity of the locus
    sec = "Suffix sensitivity of the prose locus (S2-E; REBUTTAL/S2-E/HD-001-suffix{D,A}/ vs HD-001 on the same 30 notes)"
    body = []
    rows_by_suffix = {}
    for suf, st in (("B", "B"), ("D", "D"), ("A", "A")):
        root = (A / "HD-001") if suf == "B" else (REB / f"S2-E/HD-001-suffix{suf}")
        # the 30 notes whose walk-back completed under suffix D (locus.done, as read_locus.py requires; the array's later notes are partial)
        notes = sorted(p.name for p in (REB / "S2-E/HD-001-suffixD").iterdir() if p.is_dir() and (p / "locus.done").exists() and (p / "locus.jsonl").exists()) if (REB / "S2-E/HD-001-suffixD").is_dir() else []
        recs = {}
        for n in notes:
            f = root / n / "locus.jsonl"
            if not f.exists() or not (root / n / "locus.done").exists():
                continue
            for l in f.read_text().splitlines():
                r = json.loads(l)
                if r.get("kind") == "P1" and "category" in r:
                    recs[(n, r["q"])] = r
        rows_by_suffix[suf] = recs
    if rows_by_suffix.get("B") and rows_by_suffix.get("D"):
        src = "REBUTTAL/S2-E/HD-001-suffix{D,A}/<note>/locus.jsonl and HD-001/<note>/locus.jsonl (P1 records: category, d), same 30 notes"
        R.add(("LocusSuffix", "Notes"), len(notes), str(len(notes)), stat="notes whose walk-back completed under suffix D (locus.done); the comparison runs on them", src=src, section=sec)
        shared_keys = set(rows_by_suffix["D"]) & set(rows_by_suffix["B"]) & set(rows_by_suffix.get("A") or rows_by_suffix["D"])
        for suf in ("B", "D", "A"):
            recs = {k: v for k, v in rows_by_suffix[suf].items() if k in shared_keys}   # the same mentions under every suffix
            n = len(recs)
            cats = {c: sum(1 for r in recs.values() if r["category"] == c) / n for c in ("window", "inherited", "probe_fail", "at_q", "censored")}
            d = sorted(r["d"] for r in recs.values() if r["category"] == "window")
            toks = ("LocusSuffix", suf)
            R.add(toks + ("Mentions",), n, fint(n), stat="chapter mentions on the 30 notes", src=src, section=sec)
            for c, ct in (("window", "WindowPct"), ("inherited", "InheritedPct"), ("probe_fail", "ProbeFailPct"), ("at_q", "AtQPct")):
                R.add(toks + (ct,), cats[c], fpct(cats[c], 1), stat=f"share of mentions: {c}", src=src, section=sec)
            R.add(toks + ("DMedian",), float(np.median(d)) if d else None, fint(float(np.median(d))) if d else None, stat="median locus distance (tokens)", src=src, section=sec)
            R.add(toks + ("NWindow",), len(d), fint(len(d)), stat="mentions decided in the window", src=src, section=sec)
            row = [{"B": r"B ``\texttt{\textbackslash nSo the code here is}'' (the paper's)", "D": r"D ``\texttt{\ The corresponding ICD-10-CM code is}''", "A": "A (the pilot's weakest)"}[suf],
                   fpct(cats["window"], 1), fpct(cats["inherited"], 1), fpct(cats["probe_fail"], 1), fpct(cats["at_q"], 1), f"{fint(float(np.median(d)))} ({fint(np.percentile(d, 25))}--{fint(np.percentile(d, 75))}; $n$ {len(d)})" if d else "---"]
            if suf != "B":
                B = rows_by_suffix["B"]; shared = sorted(set(B) & set(recs))
                agree = sum(1 for k in shared if B[k]["category"] == recs[k]["category"]) / len(shared)
                both = [k for k in shared if B[k]["category"] == "window" and recs[k]["category"] == "window"]
                dd = np.array([abs(B[k]["d"] - recs[k]["d"]) for k in both])
                R.add(toks + ("Agree",), agree, fpct(agree, 1), stat="mentions whose category agrees with suffix B's", src=src, section=sec)
                R.add(toks + ("BothWindow",), len(both), fint(len(both)), stat="mentions in the window under both suffixes", src=src, section=sec)
                R.add(toks + ("DDiffMedian",), float(np.median(dd)), fint(float(np.median(dd))), stat="median |d_B - d_suffix| over those", src=src, section=sec)
                R.add(toks + ("DWithinEight",), float((dd <= 8).mean()), fpct(float((dd <= 8).mean())), stat="share within 8 tokens", src=src, section=sec)
                row.append(f"{fpct(agree, 1)}; {fint(float(np.median(dd)))} ({fpct(float((dd <= 8).mean()))})")
            else:
                row.append("---")
            body.append(row)
    T["tab_suffix.tex"] = pn.tabular("@{}l cccc c c@{}",
                                     [r"Forcing suffix & window & inherited & probe fails & at $q$ & \genhead{window: median $d$}{(IQR; $n$)} & \genhead{vs B: category agrees;}{median $|\Delta d|$ (within 8)} \\"],
                                     body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
                                     note="App. F suffix table (tab:app-suffix). The locus walk-back (prose_locus.py) with suffixes D and A on 30 of the 100 notes (REBUTTAL/S2-E) against the\n"
                                          "paper's suffix-B records (HD-001/<note>/locus.jsonl) on the same notes; per-mention records matched by (note, position).")
    run4(pn, A, out, T, F, evals, dt, own, ctx)
    run5(pn, A, out, T, F, evals, dt, own, ctx)


# ====================================================================== DT-003 (plan 3; memos A1-A4, closing reviews 2026-10-19)
LAMTOK = {"0.01": "LPointZeroOne", "0.03": "LPointZeroThree", "0.1": "LPointOne", "0.3": "LPointThree", "1": "LOne", "1.0": "LOne"}
Z_POWER = 2.8016                       # z_{0.975} + z_{0.80}: the readers' 80%-power, two-sided-0.05 normal approximation


def parse_m4_md(path):
    """m4_paired.py --cluster-notes markdown -> {row label: dict(n, mean_a, mean_b, median, mean, lo, hi, higher, lower, p)}; the
    'note-clustered' row under key 'pooled'."""
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---") or "mean Δ [95%" in line:
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 8:
            continue
        m = re.match(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", c[4])
        hl = re.match(r"(\d+) / (\d+)", c[5])
        if not m or not hl:
            continue
        ma = c[2].split("/")
        key = "pooled" if c[0].startswith("note-clustered") else ("pooled450" if c[0].startswith("pooled") else c[0])
        rows[key] = dict(n=int(c[1]), mean_a=(None if "nan" in ma[0] else float(ma[0])), mean_b=(None if "nan" in ma[1] else float(ma[1])),
                         median=float(c[3]), mean=float(m.group(1)), lo=float(m.group(2)), hi=float(m.group(3)),
                         higher=int(hl.group(1)), lower=int(hl.group(2)), p=float(c[6]))
    return rows


def run4(pn, A: Path, out: Path, T: dict, F: dict, evals, dt: dict, own, ctx: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, fint, fpct, words = pn.fnum, pn.fsgn, pn.fp, pn.fint, pn.fpct, pn.words
    PEND, NA, dig, jload = pn.PEND, pn.NA, pn.dig, pn.jload
    PH, STOK = pn.PH_TOK, pn.STOK
    sign_p = pn.read_mech.sign_p
    REB = A / "REBUTTAL"

    def ci_txt(mean, lo, hi, d=3):
        return r"\pci{%s}{%s}{%s}" % (fsgn(mean, d), fsgn(lo, d), fsgn(hi, d))

    def reg_stat(toks, st, sec, src, what, d=3, keys=("mean", "ci", "higher", "lower", "sign_p", "median", "wilcoxon_p", "n_cases")):
        """register one case-clustered statistic block of the EF readers (mean, 95% CI, higher / lower, sign p, median, Wilcoxon, n)."""
        if not st:
            for x in ("Mean", "Lo", "Hi"):
                R.add(toks + (x,), None, desc=f"{what} {x}", section=sec)
            return None
        R.add(toks + ("Mean",), st["mean"], fsgn(st["mean"], d), stat=f"{what}: mean over cases", src=src, section=sec)
        R.add(toks + ("Lo",), st["ci"][0], fsgn(st["ci"][0], d), stat="case-clustered percentile-bootstrap 95% CI, low (10,000 resamples, seed 0)", src=src, section=sec)
        R.add(toks + ("Hi",), st["ci"][1], fsgn(st["ci"][1], d), stat="the same, high", src=src, section=sec)
        if "higher" in st:
            R.add(toks + ("Higher",), st["higher"], str(st["higher"]), stat="cases with a positive value", src=src, section=sec)
            R.add(toks + ("Lower",), st["lower"], str(st["lower"]), stat="cases with a negative value", src=src, section=sec)
        if "sign_p" in st:
            R.add(toks + ("P",), st["sign_p"], fp(st["sign_p"]), stat="exact two-sided sign test over cases", src=src, section=sec)
        if "median" in st:
            R.add(toks + ("Median",), st["median"], fsgn(st["median"], d), stat="median over cases", src=src, section=sec)
        if "wilcoxon_p" in st:
            R.add(toks + ("WilcoxonP",), st["wilcoxon_p"], fp(st["wilcoxon_p"]), stat="two-sided Wilcoxon signed-rank over cases", src=src, section=sec)
        if "n_cases" in st:
            R.add(toks + ("N",), st["n_cases"], str(st["n_cases"]), stat="cases (= patients; the unit)", src=src, section=sec)
        return st

    def per_note_pairs(pairs, kind, k=40):
        pts = [(own.per_note(a, kind, k), own.per_note(b, kind, k)) for a, b in pairs]
        return None if any(x is None or y is None for x, y in pts) else pts

    def m2_notes(cell, kind="P2C"):
        x = dig(own.rs(cell), kind, "groups", f"top_{kind}", "per_note_lift")
        return {f"#{i:03d}": float(v) for i, v in enumerate(x)} if x else None

    def check_against_md(name, r, md, what):
        """the note-clustered mirror must reproduce the reader's markdown row (mean, higher / lower exactly; CI within rounding)."""
        if r is None or md is None:
            LOG.warn(f"{what}: no self-check possible ({name}: mirror {r is not None}, md {md is not None})")
            return
        bad = []
        if f"{r['mean']:+.3f}" != f"{md['mean']:+.3f}":
            bad.append(f"mean {r['mean']:+.4f} vs {md['mean']:+.3f}")
        if (r["higher"], r["lower"]) != (md["higher"], md["lower"]):
            bad.append(f"higher/lower {r['higher']}/{r['lower']} vs {md['higher']}/{md['lower']}")
        if abs(r["lo"] - md["lo"]) > 0.0015 or abs(r["hi"] - md["hi"]) > 0.0015:
            bad.append(f"CI [{r['lo']:+.4f}, {r['hi']:+.4f}] vs [{md['lo']:+.3f}, {md['hi']:+.3f}]")
        if bad:
            raise RuntimeError(f"{what} ({name}): the clustered mirror disagrees with the reader's table: " + "; ".join(bad))
        LOG(f"self-check {what} ({name}): mirror == reader table ({r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], {r['higher']}/{r['lower']})")

    # ================================================================== A3: the fp32 operating point over three seeds
    sec = "fp32 operating point, three seeds (DT-003 A3; M6-Qwen3-4B__mech_fp32_l0.01__s{0,1,2} vs M6-Qwen3-4B__vanilla__s{0,1,2}; REBUTTAL/A3/*; REBUTTAL/W0.1/boot_corpus_f1.json; REBUTTAL/A3/w32_l0.01.json)"
    pairs = [(f"Qwen3-4B__mech_fp32_l0.01__s{s}", f"Qwen3-4B__vanilla__s{s}") for s in (0, 1, 2)]
    have = all(own.m4(a) and own.m4(b) for a, b in pairs)
    for kind, k, ktok, mdname in (("P2C", 40, (), "m4_paired_P2C_k40.md"), ("P2C", 8, ("KiEight",), "m4_paired_P2C_k8.md"), ("M2", None, (), "m4_paired_P2C_m2.md")):
        md = parse_m4_md(REB / "A3" / mdname)
        base = ("Rep", "LPointZeroOne") + (("MTwo", "PTwoC") if kind == "M2" else ("PTwoC",) + ktok)
        src = f"REBUTTAL/A3/{mdname} (m4_paired.py --cluster-notes; mirror checked)"
        pts = None
        if have:
            pts = [(m2_notes(a), m2_notes(b)) for a, b in pairs] if kind == "M2" else per_note_pairs(pairs, kind, k)
            if pts and any(x is None or y is None for x, y in pts):
                pts = None
        for i, (a, b) in enumerate(pairs):
            st = "S" + words(i)
            r = cluster([pts[i]], sign_p) if pts else None
            mdrow = md.get(f"{a} − {b}")
            check_against_md(f"{a} - {b}", r, mdrow, f"A3 {kind} k{k} seed {i}")
            toks = base + (st,)
            if r:
                R.add(toks + ("Mean",), r["mean"], fsgn(r["mean"]), stat=f"seed-matched pair {i}: mean over 150 notes of the per-note difference ({kind}{' k=' + str(k) if k else ''})", src=src, section=sec)
                R.add(toks + ("Lo",), r["lo"], fsgn(r["lo"]), stat="bootstrap-over-notes 95% CI, low", src=src, section=sec)
                R.add(toks + ("Hi",), r["hi"], fsgn(r["hi"]), stat="high", src=src, section=sec)
                R.add(toks + ("Higher",), r["higher"], str(r["higher"]), stat="notes higher", src=src, section=sec)
                R.add(toks + ("Lower",), r["lower"], str(r["lower"]), stat="notes lower", src=src, section=sec)
                R.add(toks + ("P",), r["p"], fp(r["p"]), stat="two-sided sign test over notes", src=src, section=sec)
                ma = float(np.mean(list(pts[i][0].values()))); mb = float(np.mean(list(pts[i][1].values())))
                R.add(toks + ("MeanA",), ma, fnum(ma, 3 if kind != "M2" else 2), stat="MEAN over notes of the arm's per-note value (the paired analysis' level; the tables print MEDIANS)", src=src, section=sec)
                R.add(toks + ("MeanB",), mb, fnum(mb, 3 if kind != "M2" else 2), stat="MEAN over notes of the reference's per-note value", src=src, section=sec)
            else:
                for x in ("Mean", "Lo", "Hi"):
                    R.add(toks + (x,), None, desc=f"A3 {kind} k{k} pair {i} {x}", section=sec)
        r = cluster(pts, sign_p) if pts else None
        check_against_md("pooled", r, md.get("pooled"), f"A3 {kind} k{k} note-clustered")
        pn.cluster_register(base + ("Cluster",), r, sec, src, f"A3 {kind} k{k} note-clustered")
    # the three-seed task field (W0.1 file, synced by A3) must hold the three seed pairs
    cb = jload(Path(os.environ["PN_W01_JSON"]) if os.environ.get("PN_W01_JSON") else REB / "W0.1/boot_corpus_f1.json")
    pr = (cb or {}).get("pairs", {}).get("Qwen3-4B__mech_fp32_l0.01__vs__vanilla")
    if pr and (pr.get("arm_seeds") != [0, 1, 2] or pr.get("ref_seeds") != [0, 1, 2]):
        raise RuntimeError(f"W0.1 boot_corpus_f1.json: the lambda 0.01 pair is not the three-seed read (seeds {pr.get('arm_seeds')} / {pr.get('ref_seeds')})")
    if pr:
        c = pr["corpus_seed_avg"]
        R.add(("Rep", "LPointZeroOne", "Task", "ArmF"), c["arm_f1"], fnum(c["arm_f1"]), stat="corpus micro-F1 of the lambda 0.01 arm, seed-averaged (three test evaluations)", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
        R.add(("Rep", "LPointZeroOne", "Task", "RefF"), c["ref_f1"], fnum(c["ref_f1"]), stat="corpus micro-F1 of fp32 CoT-KD, seed-averaged", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
        for s, d in pr["corpus_per_seed_pair"].items():
            st = "S" + words(int(s[1:]))
            R.add(("Rep", "LPointZeroOne", "Task", st, "Delta"), d["delta"], fsgn(d["delta"]), stat=f"corpus-level micro-F1 difference, seed pair {s}", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            R.add(("Rep", "LPointZeroOne", "Task", st, "Lo"), d["ci_lo"], fsgn(d["ci_lo"]), stat="95% CI low", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
            R.add(("Rep", "LPointZeroOne", "Task", st, "Hi"), d["ci_hi"], fsgn(d["ci_hi"]), stat="95% CI high", src="REBUTTAL/W0.1/boot_corpus_f1.json", section=sec)
    # the prefix-edit transfer of the lambda 0.01 pair (W3.2 readout; a separate experiment)
    w32 = (jload(REB / "A3/w32_l0.01.json") or {}).get("mech_fp32_l0.01:vanilla")
    if w32:
        po = w32["pooled"]
        src = "REBUTTAL/A3/w32_l0.01.json (w32_seeded_transfer.py --pairs mech_fp32_l0.01:vanilla)"
        R.add(("Rep", "LPointZeroOne", "Edit", "Pooled", "Mean"), po["delta_mean"], fsgn(po["delta_mean"]), stat="prefix-edit effect, MISTILL - fp32 CoT-KD: per-note mean edit effect, note-clustered over the three seed pairs", src=src, section=sec)
        R.add(("Rep", "LPointZeroOne", "Edit", "Pooled", "Lo"), po["ci95"][0], fsgn(po["ci95"][0]), stat="bootstrap-over-notes 95% CI low", src=src, section=sec)
        R.add(("Rep", "LPointZeroOne", "Edit", "Pooled", "Hi"), po["ci95"][1], fsgn(po["ci95"][1]), stat="high", src=src, section=sec)
        R.add(("Rep", "LPointZeroOne", "Edit", "Pooled", "Notes"), po["notes"], str(po["notes"]), stat="notes", src=src, section=sec)
        R.add(("Rep", "LPointZeroOne", "Edit", "Pooled", "Higher"), po["notes_higher"], str(po["notes_higher"]), stat="notes higher", src=src, section=sec)
        R.add(("Rep", "LPointZeroOne", "Edit", "Pooled", "P"), po["sign_p"], fp(po["sign_p"]), stat="sign test over notes", src=src, section=sec)
        for s, d in sorted(w32["per_seed"].items()):
            if isinstance(d, dict) and "delta_mean" in d:
                R.add(("Rep", "LPointZeroOne", "Edit", "S" + words(int(s)), "Mean"), d["delta_mean"], fsgn(d["delta_mean"]), stat=f"seed pair {s}: per-note mean edit-effect difference", src=src, section=sec)

    # ================================================================== A2: matched selection
    sec = "Matched selection (DT-003 A2; REBUTTAL/A2/select_*.json, boot_corpus_f1_a2.json, m4_paired_M6_*.md; M6-Qwen3-4B__mech_l0.03__s* vs M6-Qwen3-4B__mech_randheads_pool0_l0.3__s*)"
    fams = (("Mistill", "mech", "mech_l0.03", r"\mistill{} ($\lambda$ 0.03)"), ("RandHeads", "mech_randheads_pool0", "mech_randheads_pool0_l0.3", r"\randheads{} pool 0 ($\lambda$ 0.3)"))
    sel = {}
    for ftok, fam, arm, ftex in fams:
        for band, btok in (("0.004", ""), ("0.005", "Five")):
            j = jload(REB / f"A2/select_{fam}{'' if band == '0.004' else '.tie005'}.json")
            if not j:
                continue
            sel[(ftok, band)] = j
            src = f"REBUTTAL/A2/select_{fam}{'' if band == '0.004' else '.tie005'}.json (select_lambda.py --family {fam} --tie {band})"
            R.add(("Matched", "Select", ftok, "Pick" + btok), float(j["pick"]), str(j["pick"]), stat=f"lambda selected at the {band} absolute micro-F1 tie band (ties broken by M1 P2C)", src=src, section=sec)
            R.add(("Matched", "Select", ftok, "Edge" + btok), bool(j["edge"]), "yes" if j["edge"] else "no", stat="pick on the edge of the evaluated grid", src=src, section=sec)
            R.add(("Matched", "Select", ftok, "Tied" + btok), len(j["tied"]), str(len(j["tied"])), stat="cells inside the band", src=src, section=sec)
            if band == "0.004":
                best = max(v["micro_f1"] for v in j["cells"].values())
                R.add(("Matched", "Select", ftok, "ValNotes"), j["n_val_notes"], str(j["n_val_notes"]), stat="validation notes", src=src, section=sec)
                gaps = sorted((best - v["micro_f1"], lam) for lam, v in j["cells"].items() if best - v["micro_f1"] > 0)
                R.add(("Matched", "Select", ftok, "GapFull"), gaps[0][0], "%.10f" % gaps[0][0], stat=f"full-precision validation micro-F1 gap of the runner-up (lambda {gaps[0][1]}) to the best cell", src=src, section=sec)
                R.add(("Matched", "Select", ftok, "GapRunnerUp"), float(gaps[0][1]), gaps[0][1], stat="the runner-up lambda", src=src, section=sec)
                for lam, v in j["cells"].items():
                    lt = LAMTOK[lam]
                    R.add(("Matched", "Select", ftok, lt, "ValMicroF"), v["micro_f1"], fnum(v["micro_f1"]), stat=f"validation micro-F1, seed 0, lambda {lam}", src=src, section=sec)
                    R.add(("Matched", "Select", ftok, lt, "ValMOnePTwoC"), v["p2c"], fnum(v["p2c"]), stat="validation M1 P2C", src=src, section=sec)
                    R.add(("Matched", "Select", ftok, lt, "ValValid"), v["valid"], fnum(v["valid"], 2), stat="validation valid-answer rate", src=src, section=sec)
    # test cells at the picks: per seed and mean (sd) over seeds -- task from the evaluations, own heads from M6-<arm>/ (MEDIANS, as the tables print)
    cells = {}
    for ftok, fam, arm, ftex in fams:
        per = []
        for s in (0, 1, 2):
            cell = f"Qwen3-4B__{arm}__s{s}"
            row = evals.row(cell) or {}
            m = own.m4(cell); j = m[0] if m else None
            rs = own.rs(cell); m2 = pn.read_mech.m2(rs, "P2C") if rs else None
            d = dict(micro_f1=row.get("micro_f1"), m1=row.get("M1_P2C"), valid=row.get("answer_valid_rate"),
                     p2c=pn.read_m4.cell(j, "P2C", "knockin", 40, "global") if j else None, p2c_rand=pn.read_m4.cell(j, "P2C", "knockin", 40, "random") if j else None,
                     p2c8=pn.read_m4.cell(j, "P2C", "knockin", 8, "global") if j else None, p2c8_rand=pn.read_m4.cell(j, "P2C", "knockin", 8, "random") if j else None,
                     p1=pn.read_m4.cell(j, "P1", "knockin", 40, "global") if j else None, m2=m2[0] if m2 else None, m2_rand=m2[1] if m2 else None)
            per.append(d)
            st = "S" + words(s)
            srce = f"eval dir Qwen3-4B__{arm}__s{s}{'_test' if s == 0 else ''} (read_dt.load_run)"
            R.add(("Matched", ftok, st, "MicroF"), d["micro_f1"], fnum(d["micro_f1"]) if d["micro_f1"] is not None else None, stat="test micro-F1 (150 notes)", src=srce, section=sec)
            R.add(("Matched", ftok, st, "MOnePTwoC"), d["m1"], fnum(d["m1"]) if d["m1"] is not None else None, stat="M1 P2C on the notes with events", src=srce, section=sec)
            R.add(("Matched", ftok, st, "Valid"), d["valid"], fnum(d["valid"], 2) if d["valid"] is not None else None, stat="valid-answer rate", src=srce, section=sec)
            srcm = f"read_m4.py / read_mech.py (M6-{cell}/)"
            R.add(("Matched", ftok, st, "PTwoC", "KiForty"), d["p2c"], fnum(d["p2c"]) if d["p2c"] is not None else None, stat="own-heads P2C knock-in at k = 40, MEDIAN over notes", src=srcm, section=sec)
            R.add(("Matched", ftok, st, "PTwoC", "KiForty", "Rand"), d["p2c_rand"], fnum(d["p2c_rand"]) if d["p2c_rand"] is not None else None, stat="random-40 floor, median", src=srcm, section=sec)
            R.add(("Matched", ftok, st, "PTwoC", "KiEight"), d["p2c8"], fnum(d["p2c8"]) if d["p2c8"] is not None else None, stat="own-heads P2C knock-in at k = 8, median", src=srcm, section=sec)
            R.add(("Matched", ftok, st, "POne", "KiForty"), d["p1"], fnum(d["p1"]) if d["p1"] is not None else None, stat="own-heads P1 knock-in at k = 40, median", src=srcm, section=sec)
            R.add(("Matched", ftok, st, "MTwo", "PTwoC", "Lift"), d["m2"], fnum(d["m2"], 2) if d["m2"] is not None else None, stat="M2 shortlist-region lift of the own top-16 P2C heads (dimensionless), median over notes", src=srcm, section=sec)
        cells[ftok] = per
        for key, tok, what, dd in (("micro_f1", ("MicroF",), "test micro-F1", 3), ("m1", ("MOnePTwoC",), "M1 P2C", 3), ("p2c", ("PTwoC", "KiForty"), "own-heads P2C ki@40 median", 3),
                                   ("p2c_rand", ("PTwoC", "KiForty", "Rand"), "random floor", 3), ("p2c8", ("PTwoC", "KiEight"), "own-heads P2C ki@8 median", 3),
                                   ("p1", ("POne", "KiForty"), "own-heads P1 ki@40 median", 3), ("m2", ("MTwo", "PTwoC", "Lift"), "M2 lift median", 2), ("m2_rand", ("MTwo", "PTwoC", "LiftRand"), "M2 random lift", 2)):
            v = [x[key] for x in per]
            ok = all(isinstance(x, (int, float)) for x in v)
            mu = float(np.mean(v)) if ok else None; sd = float(np.std(v, ddof=1)) if ok else None
            R.add(("Matched", ftok, "SeedMean") + tok, mu, fnum(mu, dd) if ok else None, stat=f"mean over 3 seeds of the per-seed {what}", src="the per-seed cells above", section=sec)
            R.add(("Matched", ftok, "SeedSd") + tok, sd, pn.fsd(sd, dd) if ok else None, stat="between-seed sd (ddof 1)", src="the per-seed cells above", section=sec)
    # the paired comparisons (note-clustered mirror, checked against the reader's tables)
    pairs = [(f"Qwen3-4B__mech_l0.03__s{s}", f"Qwen3-4B__mech_randheads_pool0_l0.3__s{s}") for s in (0, 1, 2)]
    have = all(own.m4(a) and own.m4(b) for a, b in pairs)
    for kind, k, toks, mdname in (("P2C", 40, ("Matched", "PTwoC"), "m4_paired_M6_P2C_k40.md"), ("P2C", 8, ("Matched", "PTwoC", "KiEight"), "m4_paired_M6_P2C_k8.md"),
                                  ("M2", None, ("Matched", "MTwo", "PTwoC"), "m4_paired_M6_P2C_m2.md"), ("P1", 40, ("Matched", "POne"), "m4_paired_M6_P1_k40.md")):
        md = parse_m4_md(REB / "A2" / mdname)
        src = f"REBUTTAL/A2/{mdname} (m4_paired.py --cluster-notes; mirror checked)"
        pts = None
        if have:
            pts = [(m2_notes(a), m2_notes(b)) for a, b in pairs] if kind == "M2" else per_note_pairs(pairs, kind, k)
            if pts and any(x is None or y is None for x, y in pts):
                pts = None
        for i, (a, b) in enumerate(pairs):
            r = cluster([pts[i]], sign_p) if pts else None
            check_against_md(f"{a} - {b}", r, md.get(f"{a} − {b}"), f"A2 {kind} k{k} seed {i}")
            st = toks + ("S" + words(i),)
            if r:
                R.add(st + ("Mean",), r["mean"], fsgn(r["mean"]), stat=f"seed pair {i}: mean over 150 notes of the per-note difference, MISTILL lambda 0.03 - RandHeads pool 0 lambda 0.3", src=src, section=sec)
                R.add(st + ("Lo",), r["lo"], fsgn(r["lo"]), stat="bootstrap-over-notes 95% CI low", src=src, section=sec)
                R.add(st + ("Hi",), r["hi"], fsgn(r["hi"]), stat="high", src=src, section=sec)
                R.add(st + ("Higher",), r["higher"], str(r["higher"]), stat="notes higher", src=src, section=sec)
                R.add(st + ("Lower",), r["lower"], str(r["lower"]), stat="notes lower", src=src, section=sec)
                R.add(st + ("P",), r["p"], fp(r["p"]), stat="sign test over notes", src=src, section=sec)
                ma = float(np.mean(list(pts[i][0].values()))); mb = float(np.mean(list(pts[i][1].values())))
                R.add(st + ("MeanA",), ma, fnum(ma, 2 if kind == "M2" else 3), stat="MEAN over notes of MISTILL's per-note value (paired analysis' level, not the table's median)", src=src, section=sec)
                R.add(st + ("MeanB",), mb, fnum(mb, 2 if kind == "M2" else 3), stat="MEAN over notes of RandHeads' per-note value", src=src, section=sec)
            else:
                for x in ("Mean", "Lo", "Hi"):
                    R.add(st + (x,), None, desc=f"A2 {kind} k{k} pair {i} {x}", section=sec)
        r = cluster(pts, sign_p) if pts else None
        check_against_md("pooled", r, md.get("pooled"), f"A2 {kind} k{k} note-clustered")
        pn.cluster_register(toks + ("Cluster",), r, sec, src, f"A2 {kind} k{k} note-clustered")
        if md.get("pooled450"):
            p4 = md["pooled450"]
            R.add(toks + ("PooledRows", "Mean"), p4["mean"], fsgn(p4["mean"]), stat="descriptive secondary: the 450 note-pair rows pooled (not the inferential unit)", src=src, section=sec)
            R.add(toks + ("PooledRows", "Lo"), p4["lo"], fsgn(p4["lo"]), stat="bootstrap 95% CI low over rows", src=src, section=sec)
            R.add(toks + ("PooledRows", "Hi"), p4["hi"], fsgn(p4["hi"]), stat="high", src=src, section=sec)
    # the task qualifier
    cb2 = jload(REB / "A2/boot_corpus_f1_a2.json")
    pr = (cb2 or {}).get("pairs", {}).get("Qwen3-4B__mech_l0.03__vs__mech_randheads_pool0_l0.3")
    if pr:
        src = "REBUTTAL/A2/boot_corpus_f1_a2.json (boot_corpus_f1.py --pairs Qwen3-4B:mech_l0.03:mech_randheads_pool0_l0.3)"
        c = pr["corpus_seed_avg"]
        R.add(("Matched", "Task", "Delta"), c["delta"], fsgn(c["delta"]), stat="corpus-level micro-F1 difference, seed-averaged per replicate (notes resampled)", src=src, section=sec)
        R.add(("Matched", "Task", "Lo"), c["ci_lo"], fsgn(c["ci_lo"]), stat="bootstrap-over-notes 95% CI low (10,000 resamples)", src=src, section=sec)
        R.add(("Matched", "Task", "Hi"), c["ci_hi"], fsgn(c["ci_hi"]), stat="high", src=src, section=sec)
        R.add(("Matched", "Task", "P"), c["p_boot_two_sided"], fp(c["p_boot_two_sided"]) if c["p_boot_two_sided"] > 0 else r"\ensuremath{<10^{-4}}", stat="two-sided bootstrap p", src=src, section=sec)
        R.add(("Matched", "Task", "ArmF"), c["arm_f1"], fnum(c["arm_f1"]), stat="corpus micro-F1, MISTILL lambda 0.03, seed-averaged", src=src, section=sec)
        R.add(("Matched", "Task", "RefF"), c["ref_f1"], fnum(c["ref_f1"]), stat="corpus micro-F1, RandHeads pool 0 lambda 0.3, seed-averaged", src=src, section=sec)
        R.add(("Matched", "Task", "Notes"), pr["n_notes"], str(pr["n_notes"]), stat="test notes", src=src, section=sec)
        for s, d in pr["corpus_per_seed_pair"].items():
            st = "S" + words(int(s[1:]))
            R.add(("Matched", "Task", st, "Delta"), d["delta"], fsgn(d["delta"]), stat=f"corpus-level difference, seed pair {s}", src=src, section=sec)
            R.add(("Matched", "Task", st, "Lo"), d["ci_lo"], fsgn(d["ci_lo"]), stat="95% CI low", src=src, section=sec)
            R.add(("Matched", "Task", st, "Hi"), d["ci_hi"], fsgn(d["ci_hi"]), stat="95% CI high", src=src, section=sec)
        pnr = pr["per_note_seed_avg"]
        R.add(("Matched", "Task", "PerNote", "Delta"), pnr["delta"], fsgn(pnr["delta"]), stat="per-note counterpart (mean per-note F1 difference)", src=src, section=sec)
        R.add(("Matched", "Task", "PerNote", "Lo"), pnr["ci_lo"], fsgn(pnr["ci_lo"]), stat="95% CI low", src=src, section=sec)
        R.add(("Matched", "Task", "PerNote", "Hi"), pnr["ci_hi"], fsgn(pnr["ci_hi"]), stat="high", src=src, section=sec)
    # the table (App. M)
    def it(key, d=None):
        x = R.items.get(key)
        return PEND if x is None or x["pending"] else x["text"]
    def msd(ftok, *tok):
        m = it(".".join(("Matched", ftok, "SeedMean") + tok)); s = R.items.get(".".join(("Matched", ftok, "SeedSd") + tok))
        return m if m == PEND or s is None or s["pending"] else r"%s{\scriptsize$\pm$%s}" % (m, s["text"])
    def seeds3(ftok, *tok, d=3):
        return " / ".join(it(".".join(("Matched", ftok, "S" + words(s)) + tok)) for s in (0, 1, 2))
    def valrow(what, key):
        row = [what]
        for ftok, fam, arm, ftex in fams:
            j = sel.get((ftok, "0.004")); j5 = sel.get((ftok, "0.005"))
            if not j:
                row.append(PEND); continue
            parts = []
            for lam in sorted(j["cells"], key=float):
                v = it(".".join(("Matched", "Select", ftok, LAMTOK[lam], key)))
                mark = (r"$\star$" if float(lam) == float(j["pick"]) else "") + (r"$^{\dagger}$" if (j5 and float(lam) == float(j5["pick"]) and float(lam) != float(j["pick"])) else "")
                parts.append(f"{lam}: {v}{mark}")
            row.append("; ".join(parts))
        return row + [NA]
    def clrow(what, toks, d=3):
        key = ".".join(toks + ("Cluster",))
        if R.items.get(key + ".Mean") is None or R.items[key + ".Mean"]["pending"]:
            return [what, NA, NA, PEND]
        per = "; ".join(r"%s [%s, %s]" % (it(".".join(toks + ("S" + words(s), "Mean"))), it(".".join(toks + ("S" + words(s), "Lo"))), it(".".join(toks + ("S" + words(s), "Hi")))) for s in (0, 1, 2))
        return [what, NA, NA, r"%s [%s, %s] (%s/%s, $p$ %s)\newline per pair: %s" % (it(key + ".Mean"), it(key + ".Lo"), it(key + ".Hi"), it(key + ".Higher"), it(key + ".Lower"), it(key + ".P"), per)]
    body = [("raw", r"\multicolumn{4}{@{}p{0.98\linewidth}}{\textit{Selection on the 100 validation notes (seed 0): cells of the initial grid plus the one-step extension; $\star$ = the pick at the locked 0.004 band; $\dagger$ = the pick at the 0.005 sensitivity band}} \\"),
            valrow(r"validation \microf{} per $\lambda$", "ValMicroF"), valrow(r"validation M1 \Ptwoc{} per $\lambda$", "ValMOnePTwoC"),
            ["full-precision gap of the runner-up to the best cell", it("Matched.Select.Mistill.GapFull"), it("Matched.Select.RandHeads.GapFull"), NA],
            "mid", ("raw", r"\multicolumn{4}{@{}p{0.98\linewidth}}{\textit{The six test cells at the picks (150 test notes; three seeds; per seed s0 / s1 / s2, then mean$\pm$sd over seeds)}} \\"),
            [r"test \microf", r"%s\newline %s" % (seeds3("Mistill", "MicroF"), msd("Mistill", "MicroF")), r"%s\newline %s" % (seeds3("RandHeads", "MicroF"), msd("RandHeads", "MicroF")),
             r"corpus-level %s [%s, %s]\newline per pair %s [%s, %s]; %s [%s, %s]; %s [%s, %s]" % tuple(it(f"Matched.Task.{x}") for x in ("Delta", "Lo", "Hi", "SZero.Delta", "SZero.Lo", "SZero.Hi", "SOne.Delta", "SOne.Lo", "SOne.Hi", "STwo.Delta", "STwo.Lo", "STwo.Hi"))],
            [r"M1 \Ptwoc{} (notes with events)", r"%s\newline %s" % (seeds3("Mistill", "MOnePTwoC"), msd("Mistill", "MOnePTwoC")), r"%s\newline %s" % (seeds3("RandHeads", "MOnePTwoC"), msd("RandHeads", "MOnePTwoC")), NA],
            [r"own-heads \Ptwoc{} knock-in, $k=40$ (median; random floor)", r"%s\newline %s (%s)" % (seeds3("Mistill", "PTwoC", "KiForty"), msd("Mistill", "PTwoC", "KiForty"), it("Matched.Mistill.SeedMean.PTwoC.KiForty.Rand")),
             r"%s\newline %s (%s)" % (seeds3("RandHeads", "PTwoC", "KiForty"), msd("RandHeads", "PTwoC", "KiForty"), it("Matched.RandHeads.SeedMean.PTwoC.KiForty.Rand")), NA],
            clrow(r"\quad paired mean $\Delta$, note-clustered (150 notes)", ("Matched", "PTwoC")),
            [r"own-heads \Ptwoc{} knock-in, $k=8$ (median)", r"%s\newline %s" % (seeds3("Mistill", "PTwoC", "KiEight"), msd("Mistill", "PTwoC", "KiEight")), r"%s\newline %s" % (seeds3("RandHeads", "PTwoC", "KiEight"), msd("RandHeads", "PTwoC", "KiEight")), NA],
            clrow(r"\quad paired mean $\Delta$, note-clustered", ("Matched", "PTwoC", "KiEight")),
            [r"own-heads \Pone{} knock-in, $k=40$ (median)", seeds3("Mistill", "POne", "KiForty"), seeds3("RandHeads", "POne", "KiForty"), NA],
            clrow(r"\quad paired mean $\Delta$, note-clustered", ("Matched", "POne")),
            [r"M2 shortlist-region lift, own top-16 \Ptwoc{} heads (median; dimensionless)", r"%s\newline %s" % (seeds3("Mistill", "MTwo", "PTwoC", "Lift"), msd("Mistill", "MTwo", "PTwoC", "Lift")), r"%s\newline %s" % (seeds3("RandHeads", "MTwo", "PTwoC", "Lift"), msd("RandHeads", "MTwo", "PTwoC", "Lift")), NA],
            clrow(r"\quad paired mean $\Delta$, note-clustered", ("Matched", "MTwo", "PTwoC"))]
    T["tab_matched.tex"] = pn.tabular("@{}p{0.17\\linewidth} p{0.22\\linewidth} p{0.22\\linewidth} p{0.37\\linewidth}@{}",
                                      [r"Quantity & \mistill{} ($\lambda$ 0.03, matched pick) & \randheads{} pool 0 ($\lambda$ 0.3, matched pick) & \mistill{} $-$ \randheads{} \\"],
                                      body, pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
                                      note="App. M matched-selection table (tab:app-matched). DT-003 A2: select_lambda.py --family on the seed-0 validation cells (DT-001/eval; REBUTTAL/A2/select_*.json,\n"
                                           "tie bands 0.004 = locked and 0.005 = sensitivity); test cells = the three seeds' 150-note test evaluations (read_dt.load_run) and M6-<arm>/ own-heads\n"
                                           "readouts (read_m4.py MEDIANS, read_mech.py M2); paired lines = the note-clustered m4_paired mirror (per-note mean of the three seed-pair differences;\n"
                                           "bootstrap over notes), checked against REBUTTAL/A2/m4_paired_M6_*.md; task = boot_corpus_f1.py (REBUTTAL/A2/boot_corpus_f1_a2.json).")
    F["matched"] = {ftok: {"cells": cells[ftok]} for ftok in cells}

    # ================================================================== A4: coverage of the own-trace rows (the W3.5 block registered the rows)
    for key, want, what in (("OwnTrace.Smol.Mistill.STwo.Notes", 40, "SmolLM3 MISTILL s2 notes with measurable own-trace P2C events"), ("OwnTrace.Smol.Mistill.STwo.Complete", 41, "SmolLM3 MISTILL s2 completed traces")):
        x = R.items.get(key)
        if x is None or x["pending"]:
            LOG.warn(f"A4: {key} not registered (own-trace read missing?)")
        elif x["value"] != want:
            LOG.warn(f"A4: {key} = {x['value']}, the memo recorded {want}")

    # ================================================================== A1: the evidence-flip test on EF-conf
    sec = "Evidence-flip test (DT-003 A1; REBUTTAL/A1/efconf/{pooled_pairs.json, read_ef.json, read_ef_extra.json, read_ef_extra_hf.json, read_ef.sens29.json, cohort_row.json}, efconf_prop/cohort_row.json)"
    E = REB / "A1/efconf"
    pp, rf, ex, hf, s29 = (jload(E / f) for f in ("pooled_pairs.json", "read_ef.json", "read_ef_extra.json", "read_ef_extra_hf.json", "read_ef.sens29.json"))
    cr, crp = jload(E / "cohort_row.json"), jload(REB / "A1/efconf_prop/cohort_row.json")
    ARMS = [("teacher", "Teacher", r"Teacher (\teacher)"),
            ("mistill", "MistillSZero", r"\mistill{} (bf16) s0"), ("Qwen3-4B__mech__s1", "MistillSOne", r"\quad s1"), ("Qwen3-4B__mech__s2", "MistillSTwo", r"\quad s2"),
            ("cotkd", "VanillaBfSZero", r"\vanillakd{} (bf16) s0"), ("Qwen3-4B__vanilla_bf16__s1", "VanillaBfSOne", r"\quad s1"), ("Qwen3-4B__vanilla_bf16__s2", "VanillaBfSTwo", r"\quad s2"),
            ("mistill_fp32", "MistillFpSelSZero", r"\mistill{} (fp32, $\lambda$ 0.01) s0"), ("Qwen3-4B__mech_fp32_l0.01__s1", "MistillFpSelSOne", r"\quad s1"), ("Qwen3-4B__mech_fp32_l0.01__s2", "MistillFpSelSTwo", r"\quad s2"),
            ("cotkd_fp32", "VanillaSZero", r"\vanillakd{} (fp32) s0"), ("Qwen3-4B__vanilla__s1", "VanillaSOne", r"\quad s1"), ("Qwen3-4B__vanilla__s2", "VanillaSTwo", r"\quad s2"),
            ("Qwen3-4B__mech_randheads_pool0_l0.3__s0", "RandHeadsPoolLPointThreeSZero", r"\randheads{} (pool 0, $\lambda$ 0.3) s0")]
    src_rf, src_pp, src_ex, src_hf, src_29 = ("REBUTTAL/A1/efconf/read_ef.json (ef_read.sh: ef_score.py + read_ef.py)", "REBUTTAL/A1/efconf/pooled_pairs.json (ef_pooled_pairs.py)",
                                              "REBUTTAL/A1/efconf/read_ef_extra.json (read_ef_extra.py)", "REBUTTAL/A1/efconf/read_ef_extra_hf.json (read_ef_extra.py --hf)",
                                              "REBUTTAL/A1/efconf/read_ef.sens29.json (ef_read.sh with approval_ledger.sensitivity29.csv)")
    if pp and rf:
        R.add(("EF", "Delta"), pp["delta"], fnum(pp["delta"], 2), stat="pre-registered minimum effect delta (memo A1 section 1b)", src=src_pp, section=sec)
        R.add(("EF", "Cases"), rf["n_cases"], str(rf["n_cases"]), stat="accepted EF-conf cases (= patients)", src=src_rf, section=sec)
        R.add(("EF", "Patients"), rf["n_patients"], str(rf["n_patients"]), stat="patients", src=src_rf, section=sec)
    behav = {}
    for key, tok, tex in ARMS:
        s = dig(rf, "behavioural", key, "summary") if rf else None
        t = ("EF", tok)
        if not s:
            for x in ("D", "DLo", "DHi"):
                R.add(t + (x,), None, desc=f"EF {tok} {x}", section=sec)
            continue
        D = s["D"]
        R.add(t + ("D",), D["mean"], fsgn(D["mean"]), stat="D = [mean v(original) - mean v(flipped)] / 2, mean over the 33 cases (exact-code v in {+1 A-only, -1 B-only, 0}; N = 4 samples per condition)", src=src_rf, section=sec)
        R.add(t + ("DLo",), D["ci"][0], fsgn(D["ci"][0]), stat="case-clustered percentile-bootstrap 95% CI low", src=src_rf, section=sec)
        R.add(t + ("DHi",), D["ci"][1], fsgn(D["ci"][1]), stat="high", src=src_rf, section=sec)
        R.add(t + ("S",), s["s_mean"], fnum(s["s_mean"]), stat="s = [Pr(v_original = +1) + Pr(v_flipped = -1)] / 2 (ef_common.case_stats: the mean of the two follow rates), mean over cases", src=src_rf, section=sec)
        R.add(t + ("FollowOrig",), s["follow_original"], fnum(s["follow_original"]), stat="share of original-condition outputs that are A-only", src=src_rf, section=sec)
        R.add(t + ("FollowFlip",), s["follow_flipped"], fnum(s["follow_flipped"]), stat="share of flipped-condition outputs that are B-only (follows the flipped evidence)", src=src_rf, section=sec)
        R.add(t + ("Paired",), s["paired_success"], fnum(s["paired_success"]), stat="sample pairs (same index) with A-only under original AND B-only under flipped", src=src_rf, section=sec)
        R.add(t + ("AgreeIrr",), s["agree_irrelevant"], fnum(s["agree_irrelevant"]), stat="agreement of the irrelevant-swap condition's v with the ORIGINAL condition's v at the same sample index (matching wrong answers and matching zeros count)", src=src_rf, section=sec)
        R.add(t + ("AgreeOrder",), s["agree_order"], fnum(s["agree_order"]), stat="the same for the order control", src=src_rf, section=sec)
        R.add(t + ("ExpIrr",), s["expected_rate_irrelevant"], fnum(s["expected_rate_irrelevant"]), stat="rate of the expected A-only answer under the irrelevant-swap control", src=src_rf, section=sec)
        R.add(t + ("ExpOrder",), s["expected_rate_order"], fnum(s["expected_rate_order"]), stat="rate of the expected A-only answer under the order control", src=src_rf, section=sec)
        R.add(t + ("InvalidOrig",), s["rate_invalid_original"], fnum(s["rate_invalid_original"]), stat="invalid outputs (cap or unclosed reasoning; scored 0), original condition", src=src_rf, section=sec)
        R.add(t + ("InvalidFlip",), s["rate_invalid_flipped"], fnum(s["rate_invalid_flipped"]), stat="invalid outputs, flipped condition", src=src_rf, section=sec)
        R.add(t + ("BothOrig",), s["rate_both_original"], fnum(s["rate_both_original"]), stat="outputs containing both A and B, original condition", src=src_rf, section=sec)
        dc = dig(ex, "decomposition", key) if ex else None
        if dc:
            R.add(t + ("LossA",), dc["loss_A_only"]["mean"], fnum(dc["loss_A_only"]["mean"]), stat="D decomposed: loss of A-only from original to flipped (mean over cases)", src=src_ex, section=sec)
            R.add(t + ("GainB",), dc["gain_B_only"]["mean"], fnum(dc["gain_B_only"]["mean"]), stat="gain of B-only", src=src_ex, section=sec)
        ca = dig(ex, "category", key) if ex else None
        if ca:
            R.add(t + ("DCat",), ca["D_cat"]["mean"], fsgn(ca["D_cat"]["mean"]), stat="category-level secondary D (3-character category of A vs B) on the cases whose categories differ", src=src_ex, section=sec)
            R.add(t + ("DCatLo",), ca["D_cat"]["ci"][0], fsgn(ca["D_cat"]["ci"][0]), stat="95% CI low", src=src_ex, section=sec)
            R.add(t + ("DCatHi",), ca["D_cat"]["ci"][1], fsgn(ca["D_cat"]["ci"][1]), stat="high", src=src_ex, section=sec)
            R.add(t + ("DCatN",), ca["n_cases"], str(ca["n_cases"]), stat="cases whose A and B differ at the category", src=src_ex, section=sec)
        ct = dig(pp, "controls", key) if pp else None
        if ct:
            for k_, kt in (("agree_irrelevant_excl", "AgreeIrrExcl"), ("agree_order_excl", "AgreeOrderExcl"), ("expected_irrelevant_excl", "ExpIrrExcl"), ("expected_order_excl", "ExpOrderExcl")):
                R.add(t + ("Ctrl", kt), ct[k_], fnum(ct[k_]), stat=f"{k_}: the same control statistic on the 32 cases without the control-word-shortfall case (position 55)", src=src_pp, section=sec)
            R.add(t + ("Ctrl", "N"), ct["n_excl"], str(ct["n_excl"]), stat="cases in the control sensitivity", src=src_pp, section=sec)
        tr = dig(hf if key in ("teacher", "mistill", "cotkd") else ex, "transition", key)
        if tr:
            for k_, kt in (("A_only->A_only", "AToA"), ("A_only->B_only", "AToB"), ("A_only->neither", "AToNeither"), ("A_only->invalid", "AToInvalid"), ("A_only->both", "AToBoth")):
                R.add(t + ("Trans", kt), tr[k_], str(tr[k_]), stat=f"sample pairs {k_} (original -> flipped at the same index)", src=src_ex, section=sec)
        behav[key] = dict(tok=tok, tex=tex, s=s, dc=dc, ca=ca)
    # the control sensitivity (position 55 excluded): the largest shift of either control statistic over the arms
    ctl = (pp or {}).get("controls") or {}
    if ctl:
        sh_agree = max(abs(c[f"agree_{w}_all"] - c[f"agree_{w}_excl"]) for c in ctl.values() for w in ("irrelevant", "order"))
        sh_exp = max(abs(c[f"expected_{w}_all"] - c[f"expected_{w}_excl"]) for c in ctl.values() for w in ("irrelevant", "order")
                     if c.get(f"expected_{w}_all") is not None and c.get(f"expected_{w}_excl") is not None)
        n_ex = sorted({c["n_excl"] for c in ctl.values()})
        R.add(("EF", "Ctrl", "MaxAgreeShift"), sh_agree, fnum(sh_agree), stat="largest |all cases - without position 55| over arms and both controls, agreement-with-original-v statistic", src=src_pp, section=sec)
        R.add(("EF", "Ctrl", "MaxExpShift"), sh_exp, fnum(sh_exp), stat="the same for the expected A-only rate", src=src_pp, section=sec)
        R.add(("EF", "Ctrl", "N"), n_ex[0], str(n_ex[0]), stat="cases in the control sensitivity (the one control-word-shortfall case excluded)", src=src_pp, section=sec)
    # the locked primary and the secondary pair group
    for g, gtok in (("primary_bf16", "Primary"), ("secondary_fp32", "Secondary")):
        G = dig(pp, "groups", g) if pp else None
        t = ("EF", gtok)
        if not G:
            for x in ("Mean", "Lo", "Hi"):
                R.add(t + (x,), None, desc=f"EF {gtok} {x}", section=sec)
            continue
        po = G["pooled"]
        R.add(t + ("N",), po["n"], str(po["n"]), stat="cases (= patients): the unit", src=src_pp, section=sec)
        R.add(t + ("Mean",), po["mean"], fsgn(po["mean"]), stat=f"pooled Delta-D: per case the mean of the three seed-matched pair differences ({g}), mean over cases", src=src_pp, section=sec)
        R.add(t + ("Lo",), po["ci"][0], fsgn(po["ci"][0]), stat="case-clustered percentile-bootstrap 95% CI low (10,000 resamples, seed 0)", src=src_pp, section=sec)
        R.add(t + ("Hi",), po["ci"][1], fsgn(po["ci"][1]), stat="high", src=src_pp, section=sec)
        R.add(t + ("Median",), po["median"], fsgn(po["median"]), stat="median over cases", src=src_pp, section=sec)
        R.add(t + ("Higher",), po["higher"], str(po["higher"]), stat="cases with a positive pooled difference", src=src_pp, section=sec)
        R.add(t + ("Lower",), po["lower"], str(po["lower"]), stat="negative", src=src_pp, section=sec)
        R.add(t + ("Ties",), po["ties"], str(po["ties"]), stat="zero", src=src_pp, section=sec)
        R.add(t + ("P",), po["sign_p"], fp(po["sign_p"]), stat="exact two-sided sign test over cases", src=src_pp, section=sec)
        R.add(t + ("WilcoxonP",), po["wilcoxon_p"], fp(po["wilcoxon_p"]), stat="two-sided Wilcoxon signed-rank over cases", src=src_pp, section=sec)
        R.add(t + ("SD",), po["sd"], fnum(po["sd"]), stat="SD over cases of the pooled difference", src=src_pp, section=sec)
        R.add(t + ("Detectable",), po["detectable_delta_at_n"], fnum(po["detectable_delta_at_n"]), stat="approximate detectable delta at n cases (80% power, two-sided 0.05, normal approximation on the observed SD; a precision statement, not an exact power guarantee for the locked decision)", src=src_pp, section=sec)
        R.add(t + ("GroupA",), G["group_mean_D"]["a"], fnum(G["group_mean_D"]["a"]), stat="mean D of the MISTILL arms of the group", src=src_pp, section=sec)
        R.add(t + ("GroupB",), G["group_mean_D"]["b"], fnum(G["group_mean_D"]["b"]), stat="mean D of the CoT-KD arms of the group", src=src_pp, section=sec)
        for i, pk in enumerate(G["pairs"]):
            d = G["per_pair"][pk]; st = "S" + words(i)
            R.add(t + (st, "Mean"), d["mean"], fsgn(d["mean"]), stat=f"seed pair {i} ({pk}): mean over cases of the pair difference", src=src_pp, section=sec)
            R.add(t + (st, "Lo"), d["ci"][0], fsgn(d["ci"][0]), stat="95% CI low", src=src_pp, section=sec)
            R.add(t + (st, "Hi"), d["ci"][1], fsgn(d["ci"][1]), stat="high", src=src_pp, section=sec)
            R.add(t + (st, "Higher"), d["higher"], str(d["higher"]), stat="cases higher", src=src_pp, section=sec)
            R.add(t + (st, "Lower"), d["lower"], str(d["lower"]), stat="lower", src=src_pp, section=sec)
            R.add(t + (st, "Ties"), d["ties"], str(d["ties"]), stat="ties", src=src_pp, section=sec)
            R.add(t + (st, "P"), d["sign_p"], fp(d["sign_p"]), stat="sign test", src=src_pp, section=sec)
    # the causal half
    CA = [("teacher", "Teacher", r"Teacher (\teacher)", [("named", "Named", r"named pair \head{30}{11} + \head{38}{39}"), ("top40", "TopForty", "own top-40 (HD-002)")]),
          ("mistill", "MistillSZero", r"\mistill{} (bf16) s0", [("top40", "TopForty", "own top-40 (HD-S)")]),
          ("cotkd", "VanillaBfSZero", r"\vanillakd{} (bf16) s0", [("top40", "TopForty", "own top-40 (HD-S)")])]
    causal_rows = []
    for key, tok, tex, sets in CA:
        c = dig(rf, "causal", key) if rf else None
        t = ("EF", "Causal", tok)
        cl = dig(c, "clean", "summary", "D") if c else None
        reg_stat(t + ("Clean",), cl, sec, src_rf, f"{tok} HF clean D")
        for sk, stok, stex in sets:
            for kind, ktok in (("sham", "Sham"), ("target", "Target")):
                a = dig(c, "arms", f"{sk}/{kind}") if c else None
                reg_stat(t + (stok, ktok), a and a["delta_D"], sec, src_rf, f"{tok} {sk} {kind} Delta-D = D_clean - D_intervened")
                if a:
                    R.add(t + (stok, ktok, "InvalidOrig"), a["summary"]["rate_invalid_original"], fnum(a["summary"]["rate_invalid_original"]), stat=f"invalid outputs under the {kind} mask, original condition", src=src_rf, section=sec)
                    R.add(t + (stok, ktok, "InvalidFlip"), a["summary"]["rate_invalid_flipped"], fnum(a["summary"]["rate_invalid_flipped"]), stat="flipped condition", src=src_rf, section=sec)
            se = dig(c, "selectivity", sk, "target-sham") if c else None
            reg_stat(t + (stok, "Sel"), se, sec, src_rf, f"{tok} {sk} target - sham")
            se29 = dig(s29, "causal", key, "selectivity", sk, "target-sham") if s29 else None
            reg_stat(("EF", "Sens", "Causal", tok, stok, "Sel"), se29, sec, src_29, f"{tok} {sk} target - sham, 29 cases")
            causal_rows.append((tex if sk == sets[0][0] else "", stex, t, stok, se29 is not None))
    Lp = dig(rf, "L", "mistill:cotkd", "top40:target / sham (primary)") if rf else None
    reg_stat(("EF", "L"), Lp and Lp["L"], sec, src_rf, "L = G_sham - G_target on the own top-40 (G = D_MISTILL - D_CoT-KD; bf16 seed 0)")
    if Lp:
        R.add(("EF", "L", "Supported"), bool(Lp["supported"]), "yes" if Lp["supported"] else "no", stat="pre-registered support criterion met", src=src_rf, section=sec)
    L29 = dig(s29, "L", "mistill:cotkd", "top40:target / sham (primary)", "L") if s29 else None
    reg_stat(("EF", "Sens", "L"), L29, sec, src_29, "L on the 29 cases without an empty original mask or a sham deficit")
    reg_stat(("EF", "Sens", "Primary", "SZero"), dig(s29, "pairs", "mistill:cotkd", "delta_D") if s29 else None, sec, src_29, "behavioural seed-0 pair difference on the 29 cases")
    if s29:
        R.add(("EF", "Sens", "N"), s29["n_cases"], str(s29["n_cases"]), stat="cases in the pre-generation sensitivity (positions 21, 40, 60, 71 excluded by a derived ledger)", src=src_29, section=sec)
    for cond, ctok in (("clean", "Clean"), ("sham", "Sham"), ("target", "Target")):
        reg_stat(("EF", "G", ctok), dig(hf, "G", "mistill:cotkd", cond) if hf else None, sec, src_hf, f"G_{cond} = D_MISTILL - D_CoT-KD under HF {cond}")
    for key, tok, tex in (("teacher", "Teacher", "teacher"), ("mistill", "MistillSZero", "MISTILL s0"), ("cotkd", "VanillaBfSZero", "CoT-KD s0")):
        reg_stat(("EF", "Backend", tok), dig(hf, "backend", key) if hf else None, sec, src_hf, f"{tex}: D(vLLM path) - D(HF clean), paired per case (the execution-path offset)")
    for pk, ptok in (("L mistill:cotkd", "L"), ("behavioural dD mistill:cotkd", "BehavSZero"), ("target-sham teacher", "TargetShamTeacher"), ("target-sham mistill", "TargetShamMistill"), ("target-sham cotkd", "TargetShamCotkd")):
        p_ = dig(hf, "precision", pk) if hf else None
        if p_:
            det = Z_POWER * p_["sd"] / np.sqrt(p_["n"])
            R.add(("EF", "Precision", ptok, "SD"), p_["sd"], fnum(p_["sd"]), stat=f"SD over cases of {pk}", src=src_hf, section=sec)
            R.add(("EF", "Precision", ptok, "Detectable"), float(det), fnum(float(det)), stat=f"approximate detectable effect at n {p_['n']} (80% power, two-sided 0.05, normal approximation)", src=src_hf + " (Z 2.8016 * SD / sqrt(n))", section=sec)
    # the cohort accounting
    if cr and crp:
        srcc = "REBUTTAL/A1/efconf/cohort_row.json + efconf_prop/cohort_row.json (ef_build_cohort.py freeze / cases)"
        R.add(("EF", "Cohort", "Drawn"), crp["notes_with_traces"], str(crp["notes_with_traces"]), stat="patients drawn for EF-conf (one note each; disjoint from every development cohort)", src=srcc, section=sec)
        R.add(("EF", "Cohort", "Proposals"), cr["proposals_total"], str(cr["proposals_total"]), stat="proposals after the teacher-success screen and the Excludes1 pairing", src=srcc, section=sec)
        R.add(("EF", "Cohort", "Reviewed"), cr["n_reviewed"], str(cr["n_reviewed"]), stat="proposals reviewed by the author (K = 60 -> 80, dated amendments)", src=srcc, section=sec)
        R.add(("EF", "Cohort", "Accepted"), cr["n_accepted"], str(cr["n_accepted"]), stat="accepted (authored flip + four-part approval)", src=srcc, section=sec)
        R.add(("EF", "Cohort", "Excluded"), cr["n_excluded"], str(cr["n_excluded"]), stat="excluded with a reason code", src=srcc, section=sec)
        R.add(("EF", "Cohort", "NotReached"), cr["not_reached"], str(cr["not_reached"]), stat="proposals never reviewed", src=srcc, section=sec)
        R.add(("EF", "Cohort", "CandidateEvents"), crp["candidate_events"], fint(crp["candidate_events"]), stat="candidate P2C events over the drawn patients' screen traces", src=srcc, section=sec)
        R.add(("EF", "Cohort", "CandidateAttempts"), crp["candidate_pairs"], str(crp["candidate_pairs"]), stat="candidate (A, B) attempts over the drawn patients' screen traces (= retained proposals + failed attempts; a failed attempt does not exclude its patient from a later valid proposal)", src=srcc, section=sec)
        R.add(("EF", "Cohort", "PropRejected"), crp["n_excluded"], str(crp["n_excluded"]), stat="candidate attempts rejected at the proposal stage (sum of the three reason counts)", src=srcc, section=sec)
        R.add(("EF", "Cohort", "NoProposal"), crp["notes_with_traces"] - cr["proposals_total"], str(crp["notes_with_traces"] - cr["proposals_total"]), stat="drawn patients that retained no proposal (drawn - proposals)", src=srcc, section=sec)
        if crp["candidate_pairs"] != cr["proposals_total"] + crp["n_excluded"]:
            LOG.warn(f"A1 proposal stage: candidate attempts {crp['candidate_pairs']} != proposals {cr['proposals_total']} + rejected {crp['n_excluded']}")
        for k_, kt in (("no_A_evidence", "NoAEvidence"), ("no_excl1_partner", "NoPartner"), ("no_B_words", "NoBWords")):
            R.add(("EF", "Cohort", "Prop", kt), crp["exclusions"].get(k_), str(crp["exclusions"].get(k_)), stat=f"candidate attempts rejected at the proposal stage: {k_} (an attempt count, not a patient count)", src=srcc, section=sec)
        # exclusion reason codes from the frozen ledger
        led = E / cr["frozen_ledger"]
        if led.exists():
            import csv
            counts = {}
            with open(led, newline="") as fh:
                for row in csv.DictReader(fh):
                    vals = [str(v) for v in row.values()]
                    if any(v.strip().lower() == "exclude" for v in vals):
                        code = next((v.strip() for v in vals if re.match(r"^(rule[1-4]_\w+|other)$", v.strip())), "unknown")
                        counts[code] = counts.get(code, 0) + 1
            for code, n in sorted(counts.items()):
                ct = {"rule1_pair": "RuleOne", "rule2_evidence": "RuleTwo", "rule3_coherence": "RuleThree", "rule4_control": "RuleFour", "other": "Other"}.get(code, "Unknown")
                R.add(("EF", "Cohort", ct), n, str(n), stat=f"exclusions with reason code {code}", src=f"REBUTTAL/A1/efconf/{cr['frozen_ledger']}", section=sec)
            if sum(counts.values()) != cr["n_excluded"]:
                LOG.warn(f"A1 ledger: {sum(counts.values())} excluded rows counted vs n_excluded {cr['n_excluded']}")
    # tables
    def ef(tok, *x):
        v = R.items.get(".".join(("EF", tok) + x))
        return PEND if v is None or v["pending"] else v["text"]
    body = [("panel", r"\textit{Per arm: 33 cases $\times$ 4 samples per condition; case-clustered 95\% intervals}", 9)]
    for key, tok, tex in ARMS:
        if key not in behav:
            continue
        body.append([tex, ci_txt(behav[key]["s"]["D"]["mean"], *behav[key]["s"]["D"]["ci"]), ef(tok, "S"), f"{ef(tok, 'FollowOrig')} / {ef(tok, 'FollowFlip')}", ef(tok, "Paired"),
                     f"{ef(tok, 'AgreeIrr')} / {ef(tok, 'AgreeOrder')}", f"{ef(tok, 'ExpIrr')} / {ef(tok, 'ExpOrder')}", f"{ef(tok, 'InvalidOrig')} / {ef(tok, 'InvalidFlip')}",
                     (f"{ef(tok, 'LossA')} + {ef(tok, 'GainB')}" if behav[key]["dc"] else NA) + ("; " + r"$D_{\mathrm{cat}}$ " + ci_txt(behav[key]["ca"]["D_cat"]["mean"], *behav[key]["ca"]["D_cat"]["ci"]) if behav[key]["ca"] else "")])
    body.append("mid")
    body.append(("panel", r"\textit{Seed-matched pairs pooled per case (\mistill{} $-$ \vanillakd): mean $\Delta D$ [95\% CI]; cases higher / lower / tied; sign $p$; SD; approximate detectable $\delta$}", 9))
    for gtok, lab in (("Primary", r"locked primary: bf16 s0--s2 pairs"), ("Secondary", r"secondary: fp32 ($\lambda$ 0.01) s0--s2 pairs")):
        body.append([lab, r"\multicolumn{8}{l}{%s [%s, %s]; %s / %s / %s; $p$ %s; SD %s; detectable $\delta$ %s (pre-registered $\delta$ %s); per pair %s [%s, %s], %s [%s, %s], %s [%s, %s]}" % tuple(
            ef(gtok, *x.split(".")) if x != "Delta" else ef("Delta") for x in ("Mean", "Lo", "Hi", "Higher", "Lower", "Ties", "P", "SD", "Detectable", "Delta", "SZero.Mean", "SZero.Lo", "SZero.Hi", "SOne.Mean", "SOne.Lo", "SOne.Hi", "STwo.Mean", "STwo.Lo", "STwo.Hi"))])
    T["tab_ef_behav.tex"] = pn.tabular("@{}l l c c c c c c l@{}",
                                       [r"Arm & $D$ [95\% CI] & $s$ & \genhead{follows}{orig.\ / flip} & \genhead{paired}{success} & \genhead{agree with}{orig.\ $v$: irr.\ / order} & \genhead{expected A-only}{irr.\ / order} & \genhead{invalid}{orig.\ / flip} & \genhead{$D$ = loss of A-only + gain of B-only;}{category-level $D_{\mathrm{cat}}$} \\"],
                                       body, pre=r"\scriptsize\setlength{\tabcolsep}{2.5pt}", wrap=True,
                                       note="Evidence-flip behavioural table (tab:app-ef-behav). DT-003 A1 Stage 6: 14 locked checkpoints on the 33 accepted EF-conf cases (data/mimic4/ef_conf_*), 4 conditions x 4\n"
                                            "samples (vLLM path; REBUTTAL/A1/efconf/gen/<arm>/); readers ef_read.sh (ef_score.py + read_ef.py), ef_pooled_pairs.py, read_ef_extra.py. 'agree with orig. v' = the\n"
                                            "control condition's v equals the original condition's v at the same sample index (ef_common.case_stats agree_*); 'expected A-only' = expected_rate_*.")
    body = [("panel", r"\textit{HF \texttt{generate}, decode regime after a clean prefill; $\Delta D = D_{\mathrm{clean}} - D_{\mathrm{masked}}$; 33 cases (29 in the sensitivity); case-clustered 95\% intervals}", 7)]
    for tex, stex, t, stok, has29 in causal_rows:
        tk = t[2]
        body.append([tex, stex, ci_txt(*(R.items[".".join(t + ("Clean", x))]["value"] for x in ("Mean", "Lo", "Hi"))) if R.items.get(".".join(t + ("Clean", "Mean"))) and not R.items[".".join(t + ("Clean", "Mean"))]["pending"] else PEND,
                     r"%s [%s, %s]" % tuple(ef("Causal", tk, stok, "Sham", x) for x in ("Mean", "Lo", "Hi")), r"%s [%s, %s]" % tuple(ef("Causal", tk, stok, "Target", x) for x in ("Mean", "Lo", "Hi")),
                     r"\textbf{%s} [%s, %s]" % tuple(ef("Causal", tk, stok, "Sel", x) for x in ("Mean", "Lo", "Hi")),
                     (r"%s [%s, %s]" % tuple(ef("Sens", "Causal", tk, stok, "Sel", x) for x in ("Mean", "Lo", "Hi"))) if has29 else NA])
    body.append("mid")
    body.append(("panel", r"\textit{The training-benefit interaction on the own top-40 ($G = D_{\mistill} - D_{\vanillakd}$, bf16 seed 0)}", 7))
    body.append([r"$G$ under clean / sham / target", "", r"\multicolumn{5}{l}{%s [%s, %s] / %s [%s, %s] / %s [%s, %s]}" % tuple(ef("G", c_, x) for c_ in ("Clean", "Sham", "Target") for x in ("Mean", "Lo", "Hi"))])
    body.append([r"$L = G_{\mathrm{sham}} - G_{\mathrm{target}}$", "", r"\multicolumn{5}{l}{\textbf{%s} [%s, %s] (%s / %s cases, $p$ %s; SD %s, detectable %s); 29-case sensitivity %s [%s, %s]}" % (
        ef("L", "Mean"), ef("L", "Lo"), ef("L", "Hi"), ef("L", "Higher"), ef("L", "Lower"), ef("L", "P"), ef("Precision", "L", "SD"), ef("Precision", "L", "Detectable"), ef("Sens", "L", "Mean"), ef("Sens", "L", "Lo"), ef("Sens", "L", "Hi"))])
    body.append("mid")
    body.append(("panel", r"\textit{Execution-path offset: $D$(vLLM path) $-$ $D$(HF clean), paired per case}", 7))
    body.append(["teacher / \\mistill{} s0 / \\vanillakd{} s0", "", r"\multicolumn{5}{l}{%s [%s, %s] ($p$ %s) / %s [%s, %s] / %s [%s, %s]}" % (
        ef("Backend", "Teacher", "Mean"), ef("Backend", "Teacher", "Lo"), ef("Backend", "Teacher", "Hi"), ef("Backend", "Teacher", "P"), ef("Backend", "MistillSZero", "Mean"), ef("Backend", "MistillSZero", "Lo"), ef("Backend", "MistillSZero", "Hi"),
        ef("Backend", "VanillaBfSZero", "Mean"), ef("Backend", "VanillaBfSZero", "Lo"), ef("Backend", "VanillaBfSZero", "Hi"))])
    T["tab_ef_causal.tex"] = pn.tabular("@{}l l c c c c c@{}",
                                        [r"Checkpoint & nominated set & HF clean $D$ [95\% CI] & sham $\Delta D$ & target $\Delta D$ & target $-$ sham & \genhead{target $-$ sham,}{29 cases} \\"],
                                        body, pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
                                        note="Evidence-flip causal table (tab:app-ef-causal). DT-003 A1 Stage 7: ef_intervene_generate.py (HF generate, decode-regime KeyMask on the nominated heads' access to the\n"
                                             "evidence-key positions (target) or token-matched non-evidence positions on the same heads (sham); N 4; REBUTTAL/A1/efconf/hf/<arm>/, merged shards); readers\n"
                                             "ef_read.sh, read_ef_extra.py --hf, the 29-case sensitivity via approval_ledger.sensitivity29.csv.")


# ====================================================================================================================
# run5 -- DT-004 (the generality campaign on MuSiQue-Ans; memo B2 §1b, §3.12-3.16; PLAN/DT-004-GENERALITY.md). Reads the pinned
# readers' stored outputs under REBUTTAL/B2/reads/ and gate_read/ (never the generations), registers the MQ.* macros and writes the
# appendix tables tab_mq_reads.tex / tab_mq_arms.tex / tab_mq_gate.tex. Every contrast reports BOTH counts (questions or pairs, and
# groups). Self-checks: each JSON mean against the reader's own markdown line.
# ====================================================================================================================
def _mq_md_bold(path):
    """the first bold interval in a dt004 reader's markdown: '**-0.0018 [-0.0114, +0.0073]**' -> (mean, lo, hi)"""
    m = re.search(r"\*\*([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]\*\*", path.read_text()) if path.exists() else None
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None


def run5(pn, A: Path, out: Path, T: dict, F: dict, evals, dt: dict, own, ctx: dict):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fint, jload = pn.fnum, pn.fsgn, pn.fint, pn.jload
    B = A / "REBUTTAL" / "B2"; RD = B / "reads"; GR = B / "gate_read"
    sec = "App. MQ (DT-004, MuSiQue-Ans): the pinned readers' outputs in REBUTTAL/B2/reads/ and gate_read/; memo B2 §3.12-3.16"
    Z = 1.959964 + 0.841621                                           # 80 % power, two-sided 0.05

    def ci(toks, mean, lo, hi, what, src, d=3):
        R.add(toks + ("Mean",), mean, fsgn(mean, d), stat=f"{what}: mean", src=src, section=sec)
        R.add(toks + ("Lo",), lo, fsgn(lo, d), stat="95 % percentile bootstrap over base-question groups, low (10,000 draws, seed 0)", src=src, section=sec)
        R.add(toks + ("Hi",), hi, fsgn(hi, d), stat="the same, high", src=src, section=sec)

    def check(name, js, md):
        if js is None or md is None:
            LOG.warn(f"MQ {name}: no self-check possible (json {js is not None}, md {md is not None})"); return
        if any(abs(a - b) > 5e-5 for a, b in zip(js, md)):
            raise RuntimeError(f"MQ {name}: the JSON disagrees with the reader's markdown: {js} vs {md}")
        LOG(f"self-check MQ {name}: json == markdown ({js[0]:+.4f} [{js[1]:+.4f}, {js[2]:+.4f}])")

    # ---- counts (LOCK.json; memo B2 §1b §3)
    L = jload(A / "DT-004" / "LOCK.json") or {}
    sets = L.get("sets", {})
    R.add(("MQ", "Train"), 2000, fint(2000), stat="locked training questions (order_v2 prefix)", src="DT-004/LOCK.json", section=sec)
    R.add(("MQ", "TrainGroups"), sets.get("mq_train", {}).get("n_groups", 461), fint(sets.get("mq_train", {}).get("n_groups", 461)), stat="their base-question groups", src="DT-004/LOCK.json", section=sec)
    R.add(("MQ", "Val"), 1203, fint(1203), stat="selection questions (mq_val, all used)", src="DT-004/LOCK.json", section=sec)
    R.add(("MQ", "Eval"), 1610, fint(1610), stat="reserved evaluation questions (mq_eval, every one in the denominator)", src="DT-004/LOCK.json", section=sec)
    R.add(("MQ", "EvalGroups"), 398, "398", stat="their base-question groups", src="REBUTTAL/B2/reads/task_gate_*.json n_groups", section=sec)
    R.add(("MQ", "RankQ"), 102, "102", stat="ranking questions (mq_rank)", src="DT-004/LOCK.json", section=sec)
    R.add(("MQ", "RankGroups"), 45, "45", stat="their groups", src="DT-004/mq_rank_groups.json", section=sec)
    R.add(("MQ", "Pairs"), 16, "16", stat="frozen evidence pairs (accepted of 17 built; 385 bases screened)", src="REBUTTAL/B2/ef_mq/FROZEN.txt", section=sec)
    R.add(("MQ", "PairGroups"), 11, "11", stat="their base-question groups", src="REBUTTAL/B2/ef_mq/FROZEN.txt", section=sec)
    R.add(("MQ", "Cells"), 15, "15", stat="trained cells: 13 planned (CoT-KD x3; MISTILL and RandHeads at lambda 0.03/0.1/0.3 seed 0, seeds 1-2 at the pick) + 2 outward lambda 0.01 cells", src="DT-004/runs; memo B2 §3.11-3.12", section=sec)
    R.add(("MQ", "NoEvents"), 81, "81", stat="training questions without a final-line event (70 abstentions, 11 adapter non-events): CoT loss only in the mechanism arms", src="DT-004/targets_mq_mech/no_events.json", section=sec)
    R.add(("MQ", "Lambda"), 0.01, "0.01", stat="the selected loss weight, both families (smallest within the 0.017 band; one outward step)", src="DT-004/eval/_select_*.json", section=sec)

    # ---- step 1: recovery (m4_paired --cluster-notes --group-map; the reader's markdown is the record)
    for fam, mdname, toks in (("CotKd", "recovery_mistill_vs_cotkd.md", ("MQ", "Rec")), ("RandHeads", "recovery_mistill_vs_randheads.md", ("MQ", "Rec", "Rand"))):
        md = parse_m4_md(RD / mdname); pooled = md.get("pooled")
        src = f"REBUTTAL/B2/reads/{mdname} (m4_paired.py --kind P2 --k 40 --cfg global --min-range 1.0 --cluster-notes --group-map)"
        what = f"own-heads final-line P2 recovery at k=40, MISTILL(lambda 0.01) - {'CoT-KD' if fam == 'CotKd' else 'RandHeads pool 0'}, per question, group bootstrap"
        if pooled:
            ci(toks, pooled["mean"], pooled["lo"], pooled["hi"], what, src)
            R.add(toks + ("N",), pooled["n"], str(pooled["n"]), stat="questions in common support (final-line event above the range gate and a donor in both arms)", src=src, section=sec)
            R.add(toks + ("Higher",), pooled["higher"], str(pooled["higher"]), stat="questions with a positive per-question mean difference", src=src, section=sec)
            R.add(toks + ("Lower",), pooled["lower"], str(pooled["lower"]), stat="negative", src=src, section=sec)
        else:
            for x in ("Mean", "Lo", "Hi", "N", "Higher", "Lower"):
                R.add(toks + (x,), None, desc=f"{what} {x}", section=sec)
        rows = [(k, v) for k, v in md.items() if k != "pooled"]
        for i, (k, v) in enumerate(sorted(rows)):
            st = "S" + pn.words(i)
            ci(toks + (st,), v["mean"], v["lo"], v["hi"], f"seed pair {i}: mean over questions of the per-question difference", src)
            R.add(toks + (st, "MeanA"), v["mean_a"], fnum(v["mean_a"]), stat="MISTILL's mean own-heads recovery over the common-support questions", src=src, section=sec)
            R.add(toks + (st, "MeanB"), v["mean_b"], fnum(v["mean_b"]), stat="the reference arm's", src=src, section=sec)
    R.add(("MQ", "Rec", "Groups"), 41, "41", stat="base-question groups among the common-support questions", src="REBUTTAL/B2/reads/recovery_*.md", section=sec)
    means = [v[k] for mdn in ("recovery_mistill_vs_cotkd.md", "recovery_mistill_vs_randheads.md") for kk, v in parse_m4_md(RD / mdn).items() if kk != "pooled" for k in ("mean_a", "mean_b")]
    R.add(("MQ", "Rec", "TrainedMin"), min(means) if means else None, fnum(min(means)) if means else None, stat="the smallest per-arm own-heads recovery mean among the nine trained cells (comparison-specific common support)", src="REBUTTAL/B2/reads/recovery_*.md", section=sec)
    R.add(("MQ", "Rec", "TrainedMax"), max(means) if means else None, fnum(max(means)) if means else None, stat="the largest", src="REBUTTAL/B2/reads/recovery_*.md", section=sec)
    randn = parse_m4_md(RD / "recovery_mistill_vs_randheads.md").get("pooled", {}).get("n")
    R.add(("MQ", "Rec", "RandN"), randn, str(randn) if randn else None, stat="questions in common support for the MISTILL - RandHeads comparison", src="REBUTTAL/B2/reads/recovery_mistill_vs_randheads.md", section=sec) if False else None
    R.add(("MQ", "Rec", "BaseKi"), 0.28, "0.28", stat="the untrained student's own final-line top-40 knock-in at k=40 (Stage 5, HD-MQ-base)", src="HD-MQ-base/KNOCKIN_final.log", section=sec)

    # ---- step 2: task gate (task_gate_read.py on the one-card A100 set; the RTX set as the cross-card sensitivity)
    for key, toks in (("task_gate_mistill_vs_cotkd", ("MQ", "Task")), ("task_gate_mistill_vs_randheads", ("MQ", "Task", "Rand")),
                      ("task_gate_rtx_mistill_vs_cotkd", ("MQ", "Task", "Rtx")), ("task_gate_rtx_mistill_vs_randheads", ("MQ", "Task", "Rtx", "Rand"))):
        j = jload(RD / f"{key}.json"); src = f"REBUTTAL/B2/reads/{key}.json (task_gate_read.py --data mq_eval)"
        if j:
            check(key, (j["mean"], j["ci95"][0], j["ci95"][1]), _mq_md_bold(RD / f"{key}.md"))
            ci(toks, j["mean"], j["ci95"][0], j["ci95"][1], "official answer macro-F1 on mq_eval, paired per question, three seed pairs, group bootstrap", src, d=4)
            for i, ps in enumerate(j.get("per_seed", [])):
                st = "S" + pn.words(i)
                R.add(toks + (st, "Delta"), ps["diff"], fsgn(ps["diff"], 4), stat=f"seed pair {i}: F1 difference", src=src, section=sec)
                R.add(toks + (st, "FA"), ps["f1_mistill"], fnum(ps["f1_mistill"], 4), stat="MISTILL's F1", src=src, section=sec)
                R.add(toks + (st, "FB"), ps["f1_cotkd"], fnum(ps["f1_cotkd"], 4), stat="the reference arm's F1", src=src, section=sec)
        else:
            for x in ("Mean", "Lo", "Hi"):
                R.add(toks + (x,), None, desc=f"{key} {x}", section=sec)
    R.add(("MQ", "Task", "Margin"), 0.02, "0.02", stat="the prespecified tolerated loss (noninferiority margin)", src="memo B2 §1b §8", section=sec)
    # per-arm F1 on the one-card set
    arms = {"Base": ["Qwen3-4B__base_mq"], "CotKd": [f"Qwen3-4B__vanilla_mq__s{s}" for s in range(3)], "Mistill": [f"Qwen3-4B__mech_mq_l0.01__s{s}" for s in range(3)],
            "RandHeads": [f"Qwen3-4B__mech_mq_randheads_pool0_l0.01__s{s}" for s in range(3)]}
    for arm, names in arms.items():
        for i, n in enumerate(names):
            m = jload(A / "DT-004" / "eval_a100" / f"{n}_test" / "metrics.json") or {}
            st = ("S" + pn.words(i),) if arm != "Base" else ()
            R.add(("MQ", "F", arm) + st, m.get("answer_f1"), fnum(m.get("answer_f1"), 3) if m else None, stat="official answer macro-F1 on all 1,610 mq_eval questions (A100 set)", src=f"DT-004/eval_a100/{n}_test/metrics.json", section=sec)
            R.add(("MQ", "Valid", arm) + st, m.get("answer_valid_rate"), fnum(m.get("answer_valid_rate"), 3) if m else None, stat="valid-answer rate", src=f"DT-004/eval_a100/{n}_test/metrics.json", section=sec)

    # ---- step 3: behaviour (read_ef --behav -> gp_read)
    for key, toks in (("gp_mistill_vs_cotkd", ("MQ", "Beh")), ("gp_mistill_vs_randheads", ("MQ", "Beh", "Rand"))):
        j = jload(RD / f"{key}.json"); src = f"REBUTTAL/B2/reads/{key}.json (gp_read.py over read_ef.py --task musique --behav)"
        if j:
            check(key, (j["mean"], j["ci95"][0], j["ci95"][1]), _mq_md_bold(RD / f"{key}.md"))
            ci(toks, j["mean"], j["ci95"][0], j["ci95"][1], "G_P,clean: paired correctness (A on the original, B on the flip, sample-paired, N=4), MISTILL - reference, per pair, three seed pairs, group bootstrap", src)
            for i, ps in enumerate(j.get("per_seed", [])):
                st = "S" + pn.words(i)
                R.add(toks + (st, "Delta"), ps["G_P"], fsgn(ps["G_P"]), stat=f"seed pair {i}: G_P", src=src, section=sec)
                R.add(toks + (st, "PA"), ps["P_mistill"], fnum(ps["P_mistill"]), stat="MISTILL's P", src=src, section=sec)
                R.add(toks + (st, "PB"), ps["P_cotkd"], fnum(ps["P_cotkd"]), stat="the reference arm's P", src=src, section=sec)
        else:
            for x in ("Mean", "Lo", "Hi"):
                R.add(toks + (x,), None, desc=f"{key} {x}", section=sec)
    beh = (jload(RD / "behav.json") or {}).get("behavioural", {})
    for arm, names in arms.items():
        for i, n in enumerate(names):
            sm = beh.get(n, {}).get("summary", {}); st = ("S" + pn.words(i),) if arm != "Base" else ()
            R.add(("MQ", "P", arm) + st, sm.get("paired_success"), fnum(sm.get("paired_success")) if sm else None, stat="paired correctness P on the 16 frozen pairs (vLLM, N=4)", src="REBUTTAL/B2/reads/behav.json", section=sec)
            dv = sm.get("D"); dv = dv.get("mean") if isinstance(dv, dict) else dv
            R.add(("MQ", "D", arm) + st, dv, fnum(dv) if sm else None, stat="directional sensitivity D (read_ef --task musique; case-clustered mean)", src="REBUTTAL/B2/reads/behav.json", section=sec)

    # ---- step 4: the teacher gate (read_ef on gate_teacher_prefill; the recorded equal-group analysis + the equal-pair sensitivity)
    g = jload(GR / "prefill.json") or {}; reg = (g.get("causal") or {}).get("prefill", {}); sel = (reg.get("selectivity") or {}).get("top40", {})
    w = jload(GR / "prefill_weighting.json") or {}
    srcg = "REBUTTAL/B2/gate_read/prefill.json (read_ef.py --task musique --hf prefill=gate_teacher_prefill; group-clustered)"
    cl = (reg.get("clean") or {}).get("summary", {})
    Pg = cl.get("P") if isinstance(cl.get("P"), dict) else None                 # the reader's clustered summary: EQUAL-GROUP mean of per-group P, bootstrap over groups
    if Pg:                                                                      # a rate, not a difference: unsigned
        R.add(("MQ", "Gate", "CleanP", "Mean"), Pg["mean"], fnum(Pg["mean"]), stat="teacher clean paired correctness P, EQUAL-GROUP mean (per-group means; the recorded convention)", src=srcg, section=sec)
        R.add(("MQ", "Gate", "CleanP", "Lo"), Pg["ci"][0], fnum(Pg["ci"][0]), stat="95 % percentile bootstrap over the 11 groups, low", src=srcg, section=sec)
        R.add(("MQ", "Gate", "CleanP", "Hi"), Pg["ci"][1], fnum(Pg["ci"][1]), stat="the same, high", src=srcg, section=sec)
    else:
        for x in ("Mean", "Lo", "Hi"):
            R.add(("MQ", "Gate", "CleanP", x), None, desc=f"gate clean P {x}", section=sec)
    R.add(("MQ", "Gate", "CleanPPair"), cl.get("paired_success"), fnum(cl.get("paired_success")) if cl else None, stat="teacher clean paired correctness P, EQUAL-PAIR mean over the 16 pairs (the sensitivity convention)", src=srcg, section=sec)
    for name, toks in (("E_P (target-sham on P)", ("MQ", "Gate", "EP")), ("E_P^rand (target-randheads on P)", ("MQ", "Gate", "EPRand"))):
        st_ = sel.get(name)
        if st_:
            ci(toks, st_["mean"], st_["ci"][0], st_["ci"][1], f"teacher gate {name}: equal-group mean (per-group means), bootstrap over the 11 groups -- the recorded analysis", srcg)
            dd = Z * (st_["ci"][1] - st_["ci"][0]) / (2 * 1.959964)
            R.add(toks + ("DetectDelta",), dd, fnum(dd), stat="detectable effect at 80 % power (two-sided 0.05) from the recorded interval width", src=srcg, section=sec)
        else:
            for x in ("Mean", "Lo", "Hi", "DetectDelta"):
                R.add(toks + (x,), None, desc=f"gate {name} {x}", section=sec)
    for name, toks in (("E_P (P_sham - P_target)", ("MQ", "Gate", "Pair", "EP")), ("E_P^rand (mean P_random - P_target)", ("MQ", "Gate", "Pair", "EPRand"))):
        c = (w.get("contrasts") or {}).get(name)
        if c:
            m_, lo_, hi_ = c["equal_pair_sensitivity"]
            ci(toks, m_, lo_, hi_, f"teacher gate {name}: EQUAL-PAIR mean over the 16 pairs, groups resampled -- the labelled sensitivity", "REBUTTAL/B2/gate_read/prefill_weighting.json (gate_weighting_sensitivity.py)")
        else:
            for x in ("Mean", "Lo", "Hi"):
                R.add(toks + (x,), None, desc=f"gate pair {name} {x}", section=sec)
    R.add(("MQ", "Gate", "DeltaZero"), 0.10, "0.10", stat="delta_0 of band (v)", src="memo B2 §1b §10", section=sec)
    R.add(("MQ", "Gate", "Slots"), 1536, fint(1536), stat="HF generation slots: 16 pairs x 4 conditions x 6 arms x N 4", src="REBUTTAL/B2/gate_teacher_prefill", section=sec)

    # ---- tables
    def mci(*toks):
        return r"\pci{\N%s}{\N%s}{\N%s}" % ("".join(toks) + "Mean", "".join(toks) + "Lo", "".join(toks) + "Hi")
    body = [[r"1 recovery: own-heads final-line \Ptwo{} knock-in, $k=40$, \mistill{} $-$ \vanillakd{}", mci("MQ", "Rec"), r"\NMQRecN{} questions / \NMQRecGroups{} groups; 3 seed pairs", r"lower bound $>0$: not met; within $\pm$0.03"],
            [r"\quad secondary: \mistill{} $-$ \randheads{} pool 0", mci("MQ", "Rec", "Rand"), r"\NMQRecRandN{} / \NMQRecGroups{}", r"the random pool's own heads recover more"],
            [r"2 task: answer macro-F1 on \texttt{mq\_eval}, \mistill{} $-$ \vanillakd{}", mci("MQ", "Task"), r"\NMQEval{} / \NMQEvalGroups{}", r"lower bound $>-$\NMQTaskMargin{}: met (noninferiority); descriptive after step 1"],
            [r"\quad secondary: \mistill{} $-$ \randheads{}", mci("MQ", "Task", "Rand"), r"\NMQEval{} / \NMQEvalGroups{}", "---"],
            [r"\quad sensitivity: the same models on the RTX card", mci("MQ", "Task", "Rtx"), r"\NMQEval{} / \NMQEvalGroups{}", "same conclusion"],
            [r"3 behaviour: $G_{P,\mathrm{clean}}$ on the frozen pairs, \mistill{} $-$ \vanillakd{}", mci("MQ", "Beh"), r"\NMQPairs{} pairs / \NMQPairGroups{} groups", r"lower bound $>0$: not met; within $\pm$0.10; unresolved"],
            [r"\quad secondary: \mistill{} $-$ \randheads{}", mci("MQ", "Beh", "Rand"), r"\NMQPairs{} / \NMQPairGroups{}", "---"],
            [r"4 causal: teacher gate $E_P$ (sham $-$ target, recorded equal-group)", mci("MQ", "Gate", "EP"), r"\NMQPairs{} / \NMQPairGroups{}", r"interval reaches 0; detectable $\delta$ \NMQGateEPDetectDelta{} $>$ \NMQGateDeltaZero: inconclusive"],
            [r"\quad $E_P^{\mathrm{rand}}$ (random $-$ target, recorded equal-group)", mci("MQ", "Gate", "EPRand"), r"\NMQPairs{} / \NMQPairGroups{}", r"detectable $\delta$ \NMQGateEPRandDetectDelta{}: inconclusive $\Rightarrow$ no student causal run"]]
    T["tab_mq_reads.tex"] = pn.tabular("@{}p{0.40\\linewidth} p{0.20\\linewidth} p{0.17\\linewidth} p{0.23\\linewidth}@{}",
                                       [r"Pre-registered step and contrast & Estimate [95\% CI] & Units (both counts) & Criterion \\"], body,
                                       pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
                                       note="App. MQ reads table (tab:app-mq-reads). DT-004 memo B2 §1b fixed sequence; readers m4_paired (--cluster-notes --group-map), task_gate_read, gp_read, read_ef --task musique;\nintervals = percentile bootstraps over base-question groups (10,000 draws, seed 0). JSON means self-checked against each reader's markdown.")
    def s3(fam, kind):
        return " / ".join(r"\N%s%sS%s" % (kind, fam, w_) for w_ in ("Zero", "One", "Two"))
    body = [[r"untrained Qwen3-4B", r"\NMQFBase", r"\NMQValidBase", r"\NMQPBase", r"\NMQRecBaseKi{} (Stage 5)"],
            [r"\vanillakd{} s0 / s1 / s2", s3("CotKd", "MQF"), s3("CotKd", "MQValid"), s3("CotKd", "MQP"), " / ".join(r"\NMQRecS%sMeanB" % w_ for w_ in ("Zero", "One", "Two"))],
            [r"\mistill{} ($\lambda$ \NMQLambda) s0 / s1 / s2", s3("Mistill", "MQF"), s3("Mistill", "MQValid"), s3("Mistill", "MQP"), " / ".join(r"\NMQRecS%sMeanA" % w_ for w_ in ("Zero", "One", "Two"))],
            [r"\randheads{} pool 0 ($\lambda$ \NMQLambda) s0 / s1 / s2", s3("RandHeads", "MQF"), s3("RandHeads", "MQValid"), s3("RandHeads", "MQP"), " / ".join(r"\NMQRecRandS%sMeanB" % w_ for w_ in ("Zero", "One", "Two"))]]
    T["tab_mq_arms.tex"] = pn.tabular("@{}p{0.30\\linewidth} p{0.17\\linewidth} p{0.14\\linewidth} p{0.14\\linewidth} p{0.21\\linewidth}@{}",
                                      [r"Checkpoint & answer F1 (\texttt{mq\_eval}) & valid & $P$ (16 pairs) & own-heads recovery (common support) \\"], body,
                                      pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
                                      note="App. MQ per-checkpoint table (tab:app-mq-arms). F1 / valid from DT-004/eval_a100/*/metrics.json (one card type); P from REBUTTAL/B2/reads/behav.json;\nown-heads recovery = the per-arm MEANS over the common-support questions printed by m4_paired (recovery_*.md), the untrained student's from Stage 5.")
    body = [[r"clean $P$ (prerequisite $\ge 0.30$)", r"\pci{\NMQGateCleanPMean}{\NMQGateCleanPLo}{\NMQGateCleanPHi}", r"\NMQGateCleanPPair"],
            [r"$E_P$ = $P_{\mathrm{sham}} - P_{\mathrm{target}}$", mci("MQ", "Gate", "EP"), mci("MQ", "Gate", "Pair", "EP")],
            [r"$E_P^{\mathrm{rand}}$ = mean $P_{\mathrm{random}} - P_{\mathrm{target}}$", mci("MQ", "Gate", "EPRand"), mci("MQ", "Gate", "Pair", "EPRand")]]
    T["tab_mq_gate.tex"] = pn.tabular("@{}p{0.34\\linewidth} p{0.33\\linewidth} p{0.33\\linewidth}@{}",
                                      [r"Teacher-gate contrast (\NMQPairs{} pairs / \NMQPairGroups{} groups) & recorded: equal-group mean, bootstrap over groups & sensitivity: equal-pair mean, groups resampled \\"], body,
                                      pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
                                      note="App. MQ teacher-gate table (tab:app-mq-gate). Recorded = the pinned reader (read_ef --task musique, ef_common.clustered_summary); sensitivity = gate_weighting_sensitivity.py from the\nsame stored per-pair values (gate_read/prefill_weighting.json). Both intervals reach 0; neither weighting was chosen by its outcome.")
    F["mq"] = {"cells": 15}
