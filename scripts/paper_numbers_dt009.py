#!/usr/bin/env python3
r"""The paper's numbers for the later controls on SmolLM3-3B (revision, Appendix V "Later controls on
SmolLM3-3B: random placement, the teacher's pools, and a positive control"): DT-008 (random student heads at random positions,
RandBoth, two pools), DT-009 (the teacher's ranked event pools replaced by unselected heads, the student's side unchanged: three
control targets, read in two scopes, seven cells) and DT-010 (the positive control: MISTILL seed 0's stored weights read again, and
MISTILL seed 0 retrained, through the code that ran those cells). Called by paper_numbers.main() after paper_numbers_dt007; never
run on its own.

Macro family \NTp<Cell><Field> and \NTp<Summary>. Cells: RbSZero, RbSOne (DT-008); TuASZero, TuASOne, TuF, TrZeroA, TrZeroF,
TrOneA, TrOneF (DT-009: uniform / random pool 0 / random pool 1; A = attention scope, F = full scope); PcR, PcT (DT-010).
Per cell: Med (own-heads P2C knock-in recovery, top-40, median over the 150 test notes), LowerS{Zero,One,Two} (notes on which the
cell is lower than MISTILL seed 0 / 1 / 2, paired per note), BfDelta / BfP and BaseDelta / BaseP (median per-note difference from
bf16 CoT-KD seed 0 and from the untrained student, two-sided sign test), KEight (P2C top-8 median), PTwo (P2 top-40 median),
TaskDelta / TaskLo / TaskHi (micro-F1 minus MISTILL's seed-averaged notes, paired bootstrap), LowerPcR / LowerPcT (notes lower than
each positive-control cell). Table: tab_teacherpool.tex (Table tab:app-teacherpool).

No statistic is re-implemented. Medians: read_m4 (M6-<cell>/faithfulness2.json). Per-note pairs: the pipeline's mirror of
m4_paired.py (Own.pair; self-checked against the CLI in paper_numbers.main). Task: read_dt.py --reference mech over the cell's
evaluation and MISTILL's three seeds, as scripts/dt009/read_task.sh links them. Target divergence: the JSON written by
scripts/dt009/target_divergence.py before any student was trained. Training logs: DT-001/runs/<cell>/metrics.jsonl.

Two task reads come from the stored read file, not from an evaluation: RandBoth seed 1 and TU-A seed 0 were evaluated on Explorer,
and evaluations (model generations over the notes) are not copied between clusters. Where the evaluation is on this cluster the
pipeline recomputes the read and requires it to equal the stored read file as printed; where it is not, the stored read file
(read_dt.py --compact, written where the cell was evaluated) is the source, and the macro's comment says so.

Checks (the run fails rather than print numbers beside a sentence they contradict):
  - completeness: every cell's M4 readout covers 150 notes and every pair 150 shared notes; every stored per-note dump
    (reads/dump_<cell>_P2C_k{40,8}.json) equals the per-note values read here;
  - wording: by the paper's reading rule (below / above when every MISTILL seed pair has more notes lower / higher with sign-test
    p < 0.05, level otherwise) each of the nine control cells is BELOW and each positive-control cell is LEVEL; DT-010's frozen
    reader (scripts/dt010/pc_outcome.py, reads/<pc>.json) says REPRODUCES for both, and its nine comparisons equal the pairs read
    here; every nine-cell comparison against a positive-control cell has more notes lower with p < 0.05;
  - divergence: 493 notes, no missing or mismatched record, no control "barely differs", one ranked reference in all three files;
  - the two positive-control cells print the same per-note correlation with MISTILL seed 0 (one macro, \NTpPcCorr).

Sources (under artifacts/):
  M6-SmolLM3-3B__<arm>__s<seed>/                       the own-heads M4 cell of every arm (faithfulness2.json, per-note patch files)
  DT-008/reads/, DT-009/reads/, DT-010/reads/          the stored reads: dump_*.json (per-note values), task_*.md, <pc>.json
  DT-009/divergence_{tuni,trand0,trand1}.json          the pre-registered divergence check
  DT-001/eval/SmolLM3-3B__<arm>__s<seed>/              the evaluations (task reads; where present on this cluster)
  DT-001/runs/SmolLM3-3B__<arm>__s<seed>/metrics.jsonl the logged training losses
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

S = "SmolLM3-3B"
N = 150
# token, arm, seed, campaign, table label, human label
CELLS = (("RbSZero", "mech_randboth_t1", 0, "DT-008", "RandBoth, seed 0", "RandBoth seed 0"),
         ("RbSOne", "mech_randboth_t1", 1, "DT-008", "RandBoth, seed 1", "RandBoth seed 1"),
         ("TuASZero", "mech_tuniA_t1", 0, "DT-009", "uniform, attention, seed 0", "TU-A seed 0 (uniform pools, attention scope; primary)"),
         ("TuASOne", "mech_tuniA_t1", 1, "DT-009", "uniform, attention, seed 1", "TU-A seed 1 (uniform pools, attention scope)"),
         ("TuF", "mech_tuni_t1", 0, "DT-009", "uniform, full", "TU-F (uniform pools, full scope)"),
         ("TrZeroA", "mech_trand0A_t1", 0, "DT-009", "random pool 0, attention", "TR0-A (random pool 0, attention scope)"),
         ("TrZeroF", "mech_trand0_t1", 0, "DT-009", "random pool 0, full", "TR0-F (random pool 0, full scope)"),
         ("TrOneA", "mech_trand1A_t1", 0, "DT-009", "random pool 1, attention", "TR1-A (random pool 1, attention scope)"),
         ("TrOneF", "mech_trand1_t1", 0, "DT-009", "random pool 1, full", "TR1-F (random pool 1, full scope)"))
PCS = (("PcR", "mech_pcread", 0, "DT-010", "PC-R: stored weights, read again", "PC-R (MISTILL seed 0's stored weights, read again)"),
       ("PcT", "mech_pctrain_t1", 0, "DT-010", "PC-T: retrained", "PC-T (MISTILL seed 0 retrained at the current commit)"))
RB = ("RbSZero", "RbSOne")
SEVEN = ("TuASZero", "TuASOne", "TuF", "TrZeroA", "TrZeroF", "TrOneA", "TrOneF")
SPW = ("Zero", "One", "Two")
SCOPES = (("uniform", "TuASZero", "TuF"), ("random pool 0", "TrZeroA", "TrZeroF"), ("random pool 1", "TrOneA", "TrOneF"))   # attention scope, full scope
UNI_RAND = (("TuASZero", "TrZeroA"), ("TuASZero", "TrOneA"), ("TuF", "TrZeroF"), ("TuF", "TrOneF"))                        # uniform minus random, same scope
DIVERG = (("Uni", "tuni", "the uniform control pools"), ("RandZero", "trand0", "random pool 0"), ("RandOne", "trand1", "random pool 1"))
FITS = (("Mistill", "mech", 0, "MISTILL seed 0"), ("Uni", "mech_tuniA_t1", 0, "TU-A seed 0"), ("RandZero", "mech_trand0A_t1", 0, "TR0-A"),
        ("RandOne", "mech_trand1A_t1", 0, "TR1-A"))
PC_TERMS = ("loss", "ce", "kl", "P1_attn", "P2_attn", "P2_inter")   # the logged loss and the terms DT-010's hourly checks compared
TASK_ROW = r"^\|\s*%s\s*\|\s*(\d+)\s*\|.*\|\s*([+-]\d+\.\d{3}) \[([+-]\d+\.\d{3}), ([+-]\d+\.\d{3})\]\s*\|\s*(\S+)\s*\|\s*$"


def run(pn, A: Path, out: Path, T: dict, F: dict, evals, dt: dict, own):
    R, LOG = pn.R, pn.LOG
    fnum, fsgn, fp, jload, read_m4 = pn.fnum, pn.fsgn, pn.fp, pn.jload, pn.read_m4
    sec = ("App. V (DT-008, DT-009, DT-010): the later controls on SmolLM3-3B -- RandBoth, the teacher's pools replaced, the positive "
           "control; artifacts/M6-SmolLM3-3B__<arm>__s<seed>/, DT-008/, DT-009/, DT-010/, DT-001/{eval,runs}/")
    mis = [f"{S}__mech__s{s}" for s in pn.MECH_SEEDS[S]]
    if len(mis) != 3:
        raise RuntimeError(f"TP: expected three MISTILL seeds on {S}, got {mis}")
    BF, BASE, RH = f"{S}__vanilla_bf16__s0", f"{S}__base", f"{S}__mech_randheads_t1__s0"
    name = {tok: f"{S}__{arm}__s{seed}" for tok, arm, seed, *_ in CELLS + PCS}
    camp = {tok: c for tok, _, _, c, *_ in CELLS + PCS}
    human = {tok: h for tok, *_, h in CELLS + PCS}

    def add(toks, value, text, stat, src):
        R.add(("Tp",) + tuple(toks), value, text, stat=stat, src=src, section=sec)

    # ---------------------------------------------------------------- the M4 cells
    def m4(cell):
        m = own.m4(cell)
        if not m:
            raise RuntimeError(f"TP: M6-{cell}/faithfulness2.json absent or empty")
        j, n = m
        if n != N:
            raise RuntimeError(f"TP: M6-{cell} read on {n} notes, not {N}")
        return j

    def med(cell, ph, k):
        v = read_m4.cell(m4(cell), ph, "knockin", k, "global")
        if not pn.isnum(v):
            raise RuntimeError(f"TP: no {ph} knock-in at k = {k} in M6-{cell}/faithfulness2.json")
        return v

    def pair(a, b, kind="P2C", k=40):
        m4(a), m4(b)
        got = own.pair([(a, b)], kind, k)
        if not got:
            raise RuntimeError(f"TP: no per-note M4 for {a} or {b} ({kind}, k = {k})")
        r = got[0][0]
        if r["n"] != N:
            raise RuntimeError(f"TP: {a} - {b} ({kind}, k = {k}) paired on {r['n']} notes, not {N}")
        return r

    def rule(rows):
        """The paper's reading rule over the three MISTILL seed pairs."""
        if all(r["lower"] > r["higher"] and r["p"] < 0.05 for r in rows):
            return "below"
        if all(r["higher"] > r["lower"] and r["p"] < 0.05 for r in rows):
            return "above"
        return "level"

    def corr(a, b, k=40):
        pa, pb = own.per_note(a, "P2C", k), own.per_note(b, "P2C", k)
        shared = sorted(set(pa) & set(pb))
        if len(shared) != N:
            raise RuntimeError(f"TP: {a} / {b} share {len(shared)} notes, not {N}")
        return float(np.corrcoef([pa[n] for n in shared], [pb[n] for n in shared])[0, 1])

    # ---------------------------------------------------------------- the stored per-note dumps equal what is read here
    n_dump = 0
    for tok in name:
        for k in (40, 8):
            f = A / camp[tok] / "reads" / f"dump_{name[tok]}_P2C_k{k}.json"
            d = jload(f)
            if d is None:
                raise RuntimeError(f"TP: stored per-note dump {f} absent or unreadable")
            for cell, vals in d.items():
                if not isinstance(vals, dict):
                    continue
                m4(cell)
                pnote = own.per_note(cell, "P2C", k)
                if set(vals) != set(pnote) or max(abs(vals[n] - pnote[n]) for n in vals) > 1e-9:
                    raise RuntimeError(f"TP: {f.name}: the stored per-note values of {cell} differ from M6-{cell} as read here")
                n_dump += 1
    LOG(f"TP: {n_dump} stored per-note dump columns equal the M6 cells read here (P2C, k = 40 and 8)")

    # ---------------------------------------------------------------- figure data: the control cells (ICML Figure 2)
    fs = F.get("ablation", {}).get(S, {}).get("arms")
    if fs is None:
        raise RuntimeError(f"TP: fig_data ablation[{S}] absent; mech_table must run before the later controls")
    for tok, arm, seed, *_ in CELLS:
        j = m4(name[tok])
        fs.setdefault(arm, [])
        if not any(x["seed"] == seed for x in fs[arm]):
            fs[arm].append(dict(seed=seed, p2c=read_m4.cell(j, "P2C", "knockin", 40, "global"),
                                rand=read_m4.cell(j, "P2C", "knockin", 40, "random"),
                                p2=read_m4.cell(j, "P2", "knockin", 40, "global")))
        fs[arm].sort(key=lambda x: x["seed"])

    # ---------------------------------------------------------------- the task reads
    def stored_task(tok):
        """The stored read file's row for this cell (read_dt.py --compact): (delta, lo, hi) as printed, or None."""
        for c in dict.fromkeys((camp[tok], "DT-009", "DT-008", "DT-010")):
            f = A / c / "reads" / f"task_{name[tok]}.md"
            if not f.is_file():
                continue
            txt = f.read_text()
            arm = name[tok].rsplit("__s", 1)[0]
            linked = [ln.split("linked:", 1)[1].strip() for ln in txt.splitlines() if ln.startswith("linked:")]
            mine = [x for x in linked if x.rsplit("__s", 1)[0] == arm]
            m = re.search(TASK_ROW % re.escape(arm), txt, re.M)
            if mine != [name[tok]] or not m or m.group(1) != "1":
                raise RuntimeError(f"TP: {f}: expected one linked seed ({name[tok]}) and its row; found linked {mine}")
            return f"{c}/reads/{f.name}", m.group(2), m.group(3), m.group(4)
        return None

    def task(tok):
        """(delta, lo, hi, source) of micro-F1 minus MISTILL's seed-averaged notes; recomputed where the evaluation is here."""
        st = stored_task(tok)
        if name[tok] in evals.runs:
            miss = [r for r in mis if r not in evals.runs]
            if miss:
                raise RuntimeError(f"TP: MISTILL evaluations missing for the task read: {miss}")
            with tempfile.TemporaryDirectory(prefix="paper_numbers_tp_") as tmp:
                for r in mis + [name[tok]]:
                    os.symlink(evals.runs[r].resolve(), Path(tmp) / r)
                js = Path(tmp) / "_dt_mech.json"
                pn.run_cmd([sys.executable, pn.SCRIPTS / "read_dt.py", "--eval-dir", tmp, "--reference", "mech", "--student", S, "--out", js],
                           "read_dt_teacherpool.log", out)
                t = pn.dig(json.loads(js.read_text()), name[tok].rsplit("__s", 1)[0], "micro_f1_vs_mech")
            if not t or t.get("n_notes") != N:
                raise RuntimeError(f"TP: read_dt.py gave no paired micro-F1 over {N} notes for {name[tok]}")
            got = tuple(f"{t[x]:+.3f}" for x in ("delta", "ci_lo", "ci_hi"))
            if st and got != st[1:]:
                raise RuntimeError(f"TP: task read of {name[tok]} recomputed {got} differs from the stored read {st[0]} {st[1:]}")
            src = f"read_dt.py --reference mech (DT-001/eval/{name[tok]} against MISTILL's three seeds)" + (f"; equals the stored read {st[0]}" if st else "")
            return t["delta"], t["ci_lo"], t["ci_hi"], src
        if st is None:
            raise RuntimeError(f"TP: {name[tok]} has no evaluation on this cluster and no stored task read")
        LOG(f"TP: task read of {name[tok]} taken from the stored read {st[0]} (its evaluation is not on this cluster)")
        return float(st[1]), float(st[2]), float(st[3]), (f"stored read {st[0]} (read_dt.py --compact where the cell was evaluated; "
                                                         "the evaluation is not on this cluster, values as printed there)")

    # ---------------------------------------------------------------- per cell
    P, lower_mis, lower_pc, task_d, medv = {}, {}, {}, {}, {}
    for tok, arm, seed, c, _, hl in CELLS + PCS:
        cell = name[tok]
        is_pc = tok in ("PcR", "PcT")
        what = f"{hl}, {S}"
        srcm = f"read_m4.py (M6-{cell}/faithfulness2.json)"
        srcp = "m4_paired (per-note means, paired; the pipeline's mirror of scripts/m4_paired.py)"
        medv[tok] = med(cell, "P2C", 40)
        add((tok, "Med"), medv[tok], fnum(medv[tok]), f"own-heads P2C knock-in recovery, top-40, median over the {N} test notes: {what}", srcm)
        rows = [pair(cell, m_) for m_ in mis]
        P[tok] = rows
        lower_mis[tok] = [r["lower"] for r in rows]
        for w, m_, r in zip(SPW, mis, rows):
            add((tok, "LowerS" + w), r["lower"], str(r["lower"]),
                f"notes (of {N}) on which the cell is lower than {m_} at P2C top-40, paired per note ({r['higher']} higher, sign p {r['p']:.2g}): {what}", srcp)
        got = rule(rows)
        if got != ("level" if is_pc else "below"):
            raise RuntimeError(f"TP: {cell} reads {got} against the MISTILL seeds by the reading rule; the paper says "
                               f"{'level' if is_pc else 'below'} ({[(r['higher'], r['lower'], r['p']) for r in rows]})")
        if not is_pc:
            for x, ref, rl in (("Bf", BF, "bf16 Vanilla CoT-KD seed 0"), ("Base", BASE, "the untrained student")):
                r = pair(cell, ref)
                add((tok, x + "Delta"), r["median"], fsgn(r["median"]),
                    f"median per-note difference from {rl} at P2C top-40 ({r['higher']} higher / {r['lower']} lower): {what}", srcp)
                add((tok, x + "P"), r["p"], fp(r["p"]), f"its two-sided sign-test p: {what}", srcp)
        v = med(cell, "P2C", 8)
        add((tok, "KEight"), v, fnum(v), f"P2C top-8 knock-in recovery, median over notes: {what}", srcm)
        v = med(cell, "P2", 40)
        add((tok, "PTwo"), v, fnum(v), f"P2 top-40 knock-in recovery, median over notes: {what}", srcm)
        if tok != "PcR":                                         # PC-R is a stored checkpoint read again: no new evaluation
            d, lo, hi, srct = task(tok)
            task_d[tok] = d
            add((tok, "TaskDelta"), d, fsgn(d), f"micro-F1 minus MISTILL's seed-averaged notes, mean paired difference over {N} notes: {what}", srct)
            add((tok, "TaskLo"), lo, fsgn(lo), f"its 95% paired-bootstrap interval, low: {what}", srct)
            add((tok, "TaskHi"), hi, fsgn(hi), f"the same, high: {what}", srct)
    for tok, *_ in CELLS:                                        # the nine cells against each positive-control cell
        lower_pc[tok] = []
        for pt, pl in (("PcR", "PC-R"), ("PcT", "PC-T")):
            r = pair(name[tok], name[pt])
            if not (r["lower"] > r["higher"] and r["p"] < 0.05):
                raise RuntimeError(f"TP: {name[tok]} is not below {name[pt]} ({r['higher']} / {r['lower']}, p {r['p']:.2g}); the paper says each is")
            lower_pc[tok].append(r["lower"])
            add((tok, "Lower" + pt), r["lower"], str(r["lower"]),
                f"notes (of {N}) on which the cell is lower than {pl} ({name[pt]}) at P2C top-40, paired per note: {human[tok]}",
                "m4_paired (per-note means, paired); equals DT-010/reads/" + name[pt] + ".json")

    # ---------------------------------------------------------------- DT-010's frozen reader agrees
    for pt in ("PcR", "PcT"):
        f = A / "DT-010" / "reads" / f"{name[pt]}.json"
        j = jload(f)
        if j is None:
            raise RuntimeError(f"TP: {f} absent or unreadable")
        if j.get("label") != "REPRODUCES" or j.get("n_notes") != N or abs(j.get("level", -1) - medv[pt]) > 1e-9:
            raise RuntimeError(f"TP: {f.name}: label {j.get('label')}, level {j.get('level')}, notes {j.get('n_notes')}; the paper says REPRODUCES at {medv[pt]:.3f}")
        nine = {x["cell"]: x for x in j.get("nine", [])}
        for i, (tok, arm, seed, *_) in enumerate(CELLS):
            x = nine.get(f"{arm}__s{seed}")
            k = ("PcR", "PcT").index(pt)
            if not x or x.get("lower") != lower_pc[tok][k] or x.get("dir") != "below" or abs(x.get("level", -1) - medv[tok]) > 1e-9:
                raise RuntimeError(f"TP: {f.name}: the frozen reader's comparison for {arm}__s{seed} ({x}) differs from the pair read here")
    LOG("TP: nine cells below every MISTILL seed and below both positive-control cells; PC-R and PC-T level with MISTILL; "
        "pc_outcome.py's stored outcomes (REPRODUCES, the nine comparisons) equal the pairs read here")

    # ---------------------------------------------------------------- summaries over the cells
    srcp = "m4_paired (per-note means, paired; the pipeline's mirror of scripts/m4_paired.py)"
    v = min(medv[t] for t in SEVEN)
    add(("CtlMin",), v, fnum(v), "lowest P2C top-40 median of the seven teacher-side control cells (" + min(SEVEN, key=lambda t: medv[t]) + ")", "read_m4.py over the seven M6 cells")
    v = max(medv[t] for t in SEVEN)
    add(("CtlMax",), v, fnum(v), "highest P2C top-40 median of the seven teacher-side control cells (" + max(SEVEN, key=lambda t: medv[t]) + ")", "read_m4.py over the seven M6 cells")
    v = min(x for t in SEVEN for x in lower_mis[t])
    add(("CtlMinLower",), v, str(v), f"fewest notes (of {N}) lower than a MISTILL seed over the seven teacher-side cells and three seeds", srcp)
    v = min(x for t in RB for x in lower_mis[t])
    add(("RbMinLower",), v, str(v), f"fewest notes (of {N}) lower than a MISTILL seed over the two RandBoth runs and three seeds", srcp)
    for t in RB:
        r = pair(name[t], RH)
        add((t + "VsRandHeadsDelta",), r["median"], fsgn(r["median"]),
            f"{human[t]} minus RandHeads seed 0, P2C top-40, median per note ({r['higher']} / {r['lower']}, sign p {r['p']:.2g})", srcp)
        add((t + "VsRandHeadsLower",), r["lower"], str(r["lower"]), f"notes (of {N}) on which {human[t]} is lower than RandHeads seed 0", srcp)
    r = pair(name["RbSOne"], name["RbSZero"])
    add(("RbSeedsP",), r["p"], fp(r["p"]), f"RandBoth seed 1 minus seed 0 at P2C top-40: median {r['median']:+.3f}, {r['higher']} / {r['lower']}, two-sided sign p", srcp)

    # ---------------------------------------------------------------- the pre-registered divergence check
    dv = {}
    for tk, s, hl in DIVERG:
        f = A / "DT-009" / f"divergence_{s}.json"
        j = jload(f)
        if j is None:
            raise RuntimeError(f"TP: {f} absent or unreadable")
        cnt = j.get("counts", {})
        if cnt.get("notes") != 493 or any(cnt.get(x) for x in ("missing_in_ranked", "phase_layout_mismatch", "m_c_length_mismatch", "attn_scope_missing")):
            raise RuntimeError(f"TP: {f.name}: counts {cnt}; the pre-registered read is on 493 notes with nothing missing or mismatched")
        if j.get("barely_differs") is not False:
            raise RuntimeError(f"TP: {f.name}: barely_differs = {j.get('barely_differs')}; the paper says every control differs from the ranked target")
        dv[tk] = j["pools"]["P2C"]
    ref = dv["Uni"]
    if any(abs(dv[tk][x] - ref[x]) > 1e-12 for tk in dv for x in ("m_median_ranked", "abs_c_median_ranked")):
        raise RuntimeError("TP: the three divergence files do not share one ranked reference at P2C")
    srcd = "scripts/dt009/target_divergence.py --require-notes 493 (DT-009/divergence_{tuni,trand0,trand1}.json, pools.P2C; 493 training notes)"
    add(("RegionRanked",), ref["m_median_ranked"], fnum(ref["m_median_ranked"]),
        "median share of the teacher's pooled attention on the decision's region (m) at P2C events, the ranked pools", srcd)
    for tk, s, hl in DIVERG:
        add(("Region" + tk,), dv[tk]["m_median_control"], fnum(dv[tk]["m_median_control"]), f"the same for {hl}", srcd.replace("{tuni,trand0,trand1}", s))
    add(("WriteRanked",), ref["abs_c_median_ranked"], fnum(ref["abs_c_median_ranked"]),
        "median |c| (the pooled heads' direct contribution to the margin, as a share) at P2C events, the ranked pools", srcd)
    cs = {tk: dv[tk]["abs_c_median_control"] for tk in dv}
    lo, hi = min(cs, key=cs.get), max(cs, key=cs.get)
    add(("WriteCtlMin",), cs[lo], fnum(cs[lo]), f"lowest median |c| at P2C events over the three control pools ({lo})", srcd)
    add(("WriteCtlMax",), cs[hi], fnum(cs[hi]), f"highest median |c| at P2C events over the three control pools ({hi})", srcd)
    for tk, s, hl in DIVERG:
        v = dv[tk]["kl_q25_med_q75"][1]
        add(("Kl" + tk,), v, fnum(v), f"median KL(ranked || control) in nats between the bucket distributions at P2C rows, {hl}", srcd.replace("{tuni,trand0,trand1}", s))

    # ---------------------------------------------------------------- post-hoc summaries (PLAN/DT-009 Section 6, points 1, 2, 4, 5)
    sd = {pool: pair(name[a], name[f])["median"] for pool, a, f in SCOPES}
    worst = max(sd, key=lambda p_: abs(sd[p_]))
    add(("ScopeMaxDiff",), abs(sd[worst]), fnum(abs(sd[worst])),
        f"largest absolute median per-note difference between the two scopes of one control pool at P2C top-40 ({worst}; attention minus full: "
        + ", ".join(f"{p_} {sd[p_]:+.3f}" for p_ in sd) + ")", srcp)
    sc = {pool: corr(name[a], name[f]) for pool, a, f in SCOPES}
    add(("ScopeCorrMin",), min(sc.values()), fnum(min(sc.values()), 2), "lowest per-note Pearson correlation between the two scopes of one pool, P2C top-40 ("
        + ", ".join(f"{p_} {sc[p_]:.3f}" for p_ in sc) + ")", "per-note means (m4_paired.per_note), numpy.corrcoef")
    add(("ScopeCorrMax",), max(sc.values()), fnum(max(sc.values()), 2), "highest per-note Pearson correlation between the two scopes of one pool, P2C top-40",
        "per-note means (m4_paired.per_note), numpy.corrcoef")
    ur = {f"{a} - {b}": pair(name[a], name[b])["median"] for a, b in UNI_RAND}
    add(("UniOverRandMin",), min(ur.values()), fsgn(min(ur.values())), "uniform minus random pool, same scope, P2C top-40: smallest median per-note difference ("
        + ", ".join(f"{k} {v:+.3f}" for k, v in ur.items()) + ")", srcp)
    add(("UniOverRandMax",), max(ur.values()), fsgn(max(ur.values())), "uniform minus random pool, same scope, P2C top-40: largest median per-note difference", srcp)

    def log_rows(cell):
        f = A / "DT-001" / "runs" / cell / "metrics.jsonl"
        if not f.is_file():
            raise RuntimeError(f"TP: {f} absent")
        return [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()]

    for tk, arm, seed, hl in FITS:
        cell = f"{S}__{arm}__s{seed}"
        rows = log_rows(cell)
        first = [r["P2_attn"] for r in rows if r.get("step") == 5]
        late = [r["P2_attn"] for r in rows if 111 <= r.get("step", -1) <= 124]
        if not first or not late or max(first) - min(first) > 1e-9:
            raise RuntimeError(f"TP: {cell}/metrics.jsonl: step-5 rows {first}, rows in steps 111 to 124 {len(late)}")
        srcl = f"DT-001/runs/{cell}/metrics.jsonl (P2_attn)"
        add(("Fit" + tk + "Start",), first[0], fnum(first[0]), f"{hl}: logged P2 attention loss at step 5", srcl)
        add(("Fit" + tk + "End",), float(np.mean(late)), fnum(float(np.mean(late))), f"{hl}: mean logged P2 attention loss over the {len(late)} rows of steps 111 to 124", srcl)

    v = min(task_d[t] for t in SEVEN)
    add(("TaskDeltaMin",), v, fsgn(v), "lowest micro-F1 difference from MISTILL's seed-averaged notes over the seven teacher-side cells (" + min(SEVEN, key=lambda t: task_d[t]) + ")",
        "the seven task reads above")
    v = max(task_d[t] for t in SEVEN)
    add(("TaskDeltaMax",), v, fsgn(v), "highest (" + max(SEVEN, key=lambda t: task_d[t]) + ")", "the seven task reads above")

    def neg_share(cell):
        pnote = own.per_note(cell, "P2C", 8)
        if len(pnote) != N:
            raise RuntimeError(f"TP: {cell} has {len(pnote)} notes at P2C top-8, not {N}")
        return sum(1 for x in pnote.values() if x < 0) / N

    ns = {t: neg_share(name[t]) for t in SEVEN}
    srcn = "per-note means at P2C top-8 (m4_paired.per_note over the M6 cells)"
    add(("NegShareMin",), 100 * min(ns.values()), f"{100 * min(ns.values()):.0f}", f"lowest share (%) of the {N} notes with negative P2C top-8 recovery over the seven teacher-side cells", srcn)
    add(("NegShareMax",), 100 * max(ns.values()), f"{100 * max(ns.values()):.0f}", "highest share (%)", srcn)
    v = neg_share(mis[0])
    add(("NegShareMistill",), 100 * v, f"{100 * v:.0f}", "the same share (%) for MISTILL seed 0", srcn)

    # ---------------------------------------------------------------- the positive control, beside
    allpc = [x for t in lower_pc for x in lower_pc[t]]
    add(("PcLowerMin",), min(allpc), str(min(allpc)), f"fewest notes (of {N}) on which one of the nine cells is lower than a positive-control cell", srcp)
    add(("PcLowerMax",), max(allpc), str(max(allpc)), "most", srcp)
    for tk, a, b, hl in (("PcRVsSZeroDelta", name["PcR"], mis[0], "PC-R minus stored MISTILL seed 0"), ("PcTVsSZeroDelta", name["PcT"], mis[0], "PC-T minus stored MISTILL seed 0"),
                         ("PcTVsPcRDelta", name["PcT"], name["PcR"], "PC-T minus PC-R")):
        r = pair(a, b)
        add((tk,), r["median"], fsgn(r["median"]), f"{hl}, P2C top-40, median per note ({r['higher']} / {r['lower']}, sign p {r['p']:.2g})", srcp)
    pc_corr = {pt: corr(name[pt], mis[0]) for pt in ("PcR", "PcT")}
    if fnum(pc_corr["PcR"]) != fnum(pc_corr["PcT"]):
        raise RuntimeError(f"TP: the two positive-control cells' per-note correlations with MISTILL seed 0 print differently ({pc_corr}); the paper quotes one value")
    add(("PcCorr",), pc_corr["PcR"], fnum(pc_corr["PcR"]),
        f"per-note Pearson correlation of each positive-control cell with stored MISTILL seed 0 at P2C top-40 (PC-R {pc_corr['PcR']:.4f}, PC-T {pc_corr['PcT']:.4f}; both print alike)",
        "per-note means (m4_paired.per_note), numpy.corrcoef")
    a_rows = {r["step"]: r for r in log_rows(name["PcT"]) if 5 <= r.get("step", -1) <= 110}
    b_rows = {r["step"]: r for r in log_rows(mis[0]) if 5 <= r.get("step", -1) <= 110}
    if set(a_rows) != set(b_rows) or len(a_rows) < 20:
        raise RuntimeError(f"TP: PC-T and MISTILL seed 0 log different steps in 5 to 110 ({sorted(a_rows)} / {sorted(b_rows)})")
    rel = {t: max(abs(a_rows[s][t] - b_rows[s][t]) / abs(b_rows[s][t]) for s in a_rows) for t in PC_TERMS}
    wt = max(rel, key=rel.get)
    add(("PcTrainMaxRel",), 100 * rel[wt], fnum(100 * rel[wt], 2),
        f"largest relative difference (%) of a logged loss term between PC-T and MISTILL seed 0 over the {len(a_rows)} logged steps 5 to 110 ({wt}; "
        + ", ".join(f"{t} {100 * rel[t]:.2f}" for t in PC_TERMS) + ")", f"DT-001/runs/{{{name['PcT']},{mis[0]}}}/metrics.jsonl")
    row = evals.row(name["PcT"])
    v = row.get("micro_f1") if row else None
    if not pn.isnum(v):
        raise RuntimeError(f"TP: no evaluation of {name['PcT']} on this cluster (micro-F1)")
    add(("PcTMicroF",), v, fnum(v), f"PC-T micro-F1 on the {N} test notes", f"eval dir {name['PcT']} (metrics.json)")

    # ---------------------------------------------------------------- Table tab:app-teacherpool
    def refrow(label, arm, seed):
        t = pn.own_tokens(S, arm, seed)
        cells = []
        for ph, k in (("P2C", 40), ("P2C", 8), ("P2", 40)):
            key = ".".join(t + (pn.PH_TOK[ph], "Ki" + pn.words(k)))
            if key not in R.items or R.items[key]["pending"]:
                raise RuntimeError(f"TP: the reference cell {key} is not registered (Table tab:app-teacherpool needs it)")
            cells.append("\\" + R.items[key]["macro"])
        return [label, cells[0], "---", "---", "---", cells[1], cells[2], "---"]

    def cellrow(tok, label):
        m = lambda x: r"\NTp" + tok + x
        full = tok not in ("PcR", "PcT")
        tk = "---" if tok == "PcR" else r"\pci{%s}{%s}{%s}" % (m("TaskDelta"), m("TaskLo"), m("TaskHi"))
        return [label, m("Med"), r"\,/\,".join(m("LowerS" + w) for w in SPW),
                (m("LowerPcR") + r"\,/\," + m("LowerPcT")) if full else "---",
                (m("BfDelta") + "{} (" + m("BfP") + ")") if full else "---", m("KEight"), m("PTwo"), tk]

    lab = {tok: l for tok, _, _, _, l, _ in CELLS + PCS}
    body = [("panel", r"\emph{References (stored reads)}", 8),
            refrow(r"\mistill, seed 0", "mech", 0), refrow(r"\mistill, seed 1", "mech", 1), refrow(r"\mistill, seed 2", "mech", 2),
            refrow(r"\vanillakd{} (bf16)", "vanilla_bf16", 0), refrow("untrained", "base", None),
            refrow(r"\randheads{} (at the events)", "mech_randheads_t1", 0), "mid",
            ("panel", r"\emph{Random student heads at random positions; the teacher's ranked target}", 8)]
    body += [cellrow(t, lab[t]) for t in RB] + ["mid", ("panel", r"\emph{The student's side as in \mistill; the teacher's event pools replaced (pools, scope)}", 8)]
    body += [cellrow(t, lab[t]) for t in SEVEN] + ["mid", ("panel", r"\emph{Positive control: \mistill{} seed 0 through the later code}", 8)]
    body += [cellrow(t, lab[t]) for t in ("PcR", "PcT")]
    T["tab_teacherpool.tex"] = pn.tabular(
        "@{}l c c c c c c c@{}",
        [r" & \Ptwoc{} & lower than & lower than & $\Delta$ \vanillakd{} & \Ptwoc{} & \Ptwo{} & \\",
         r"Cell & top-40 & \mistill & PC & (bf16) ($p$) & top-8 & top-40 & $\Delta$ \microf \\"],
        body, pre=r"\setlength{\tabcolsep}{4pt}", wrap=True,
        note="The later controls on SmolLM3-3B (DT-008 RandBoth, DT-009 the teacher's pools replaced, DT-010 the positive control).\n"
             "P2C top-40 / top-8 and P2 top-40: read_m4.py MEDIANS over the 150 test notes (own heads). Lower than MISTILL (seed 0 / 1 / 2)\n"
             "and lower than PC (PC-R / PC-T): notes on which the cell is lower, m4_paired per-note pairs. Delta CoT-KD: median per-note\n"
             "difference from bf16 CoT-KD seed 0 (two-sided sign test). Delta micro-F1: read_dt.py, paired against MISTILL's seed-averaged\n"
             "notes [95% CI]; RandBoth seed 1 and TU-A seed 0 from the stored read files of the cluster that evaluated them.")
    LOG(f"TP: {sum(1 for k in R.items if k.startswith('Tp.'))} numbers; nine control cells and two positive-control cells complete; table tab_teacherpool.tex")
