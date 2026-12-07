#!/usr/bin/env python3
"""DT-007 Stage B -- THE read (PLAN/DT-007-EXPLAIN.md §4, pre-registered 2026-11-01 before any output). Numbers only.

From evidence_heads.py's per-input records, for every (pool, role) and event:
  s_note  = m(doc) / m(all)                                   how much of the pooled attention reads the case text
  L_x     = [m(x) / m(doc)] / [n(x) / n(doc)]                 within-note lift (1 = attention in proportion to length),
                                                              x in {gwin (the loss's 32-word windows), gold (token spans), other}
  spec    = L_gold - L_other                                  this code's evidence against the document's other codes' evidence
per input the mean over its events of that role (an event without note mass or without tokens of x leaves x undefined).
PRIMARY: bf16 MISTILL - bf16 CoT-KD, pool `sup`, role `window`, L_gwin, on conf -- the §6 statistic (codiesp_transfer_read.mean_contrast:
per input the seed-averaged difference on the common support of the seed pairs; mean with the 10,000-draw input bootstrap, seed 0;
median; sign test). Detected = interval above 0.
VALIDITY, read first: (i) no input of the batch failed the mapping check (else exit 4); (ii) the teacher's locus pool in the window points
at the gold evidence -- its L_gwin with the input-bootstrap interval above 1. If (ii) fails the primary is labelled "no target".
Secondaries (decide nothing): the other groups (MISTILL - RandHeads, the fp32 pair), MISTILL s0 - no-window s0 (paired) and the three
MISTILL seeds - no-window (unpaired, xtask_read.unpaired_contrast), the P1 / P2C / P2 roles, L_gold, spec, s_note, the own / random pools.
The lock is checked first (exit 3 on a mismatch); an existing output is never overwritten.

  python scripts/dt007/evidence_heads_read.py --root $A/DT-007/B --batch conf --lock $A/DT-007/B/LOCK.json --out $A/DT-007/B_RESULT_conf
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import GROUPS, PRIMARY, SEEDS, boot_idx, mean_contrast   # noqa: E402  (the §6 groups and statistic)
from xtask_read import unpaired_contrast                                           # noqa: E402
import lock as LK                                                                  # noqa: E402

NOWIN = "Qwen3-4B__mech_nowindow_t1__s0"
MISTILL = [f"Qwen3-4B__mech__s{s}" for s in SEEDS]
QUANT = ("L_gwin", "L_gold", "L_other", "spec", "s_note")
# (pool, role, quantity) cells that are contrasted; the first is the primary
CELLS = [("sup", "window", "L_gwin"), ("sup", "window", "L_gold"), ("sup", "window", "spec"), ("sup", "window", "s_note"),
         ("sup", "P1", "L_gwin"), ("sup", "P2C", "L_gwin"), ("sup", "P2", "L_gwin"),
         ("own", "window", "L_gwin"), ("own", "P2C", "L_gwin"), ("random", "window", "L_gwin")]
TEACHER_CELLS = [("teacher", "window", "L_gwin"), ("teacher", "window", "L_gold"), ("teacher", "window", "spec"), ("teacher", "window", "s_note"),
                 ("teacher", "P1", "L_gwin"), ("teacher", "P2C", "L_gwin"), ("random", "window", "L_gwin")]


def event_quantities(m, n):
    """The shares and lifts of one event's pooled masses m and token counts n (None where undefined)."""
    q = {k: None for k in QUANT}
    if m["all"] > 0:
        q["s_note"] = m["doc"] / m["all"]
    if m["doc"] > 0 and n["doc"] > 0:
        for x in ("gwin", "gold", "other"):
            if n[x] > 0:
                q[f"L_{x}"] = (m[x] / m["doc"]) / (n[x] / n["doc"])
    if q["L_gold"] is not None and q["L_other"] is not None:
        q["spec"] = q["L_gold"] - q["L_other"]
    return q


def per_input(recs, pool, role, quant):
    """{input: mean over its events of `role` of quant} for one arm."""
    out = {}
    for r in recs:
        vals = [event_quantities(e["mass"][pool], e["n"])[quant] for e in r.get("events", []) if e["role"] == role and pool in e["mass"]]
        vals = [v for v in vals if v is not None]
        if vals:
            out[r["input"]] = float(np.mean(vals))
    return out


def level(v):
    """Mean with the input bootstrap (10,000, seed 0) and the median, of one arm's per-input values."""
    if not v:
        return {"n_inputs": 0}
    x = np.array(list(v.values())); b = x[boot_idx(len(x))].mean(1)
    return {"n_inputs": len(x), "mean": float(x.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "median": float(np.median(x))}


def load(root, batch):
    arms = {}
    for d in sorted(Path(root).iterdir()):
        bd = d / batch
        if not (bd / "DONE").exists():
            continue
        arms[d.name] = [json.loads(f.read_text()) for f in sorted(bd.glob("*.json")) if f.name != "META.json"]
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--batch", required=True); ap.add_argument("--lock", required=True)
    ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists() or Path(a.out + ".md").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    bad = LK.check(a.lock, a.repo)
    if bad:
        print(f"LOCK MISMATCH: {bad}"); return 3
    arms = load(a.root, a.batch)
    mism = {arm: [r["input"] for r in recs if r.get("skipped")] for arm, recs in arms.items()}
    mism = {k: v for k, v in mism.items() if v}
    if mism:
        print(f"MAPPING MISMATCH in the batch (refused): {mism}"); return 4
    res = {"rule": "PLAN/DT-007-EXPLAIN.md §4 (pre-registered 2026-11-01)", "batch": a.batch, "arms_read": sorted(arms),
           "inputs": {arm: len(r) for arm, r in arms.items()}, "levels": {}, "contrasts": {}, "nowindow": {}, "validity": {}}
    vals = defaultdict(dict)                                              # (pool, role, quant) -> arm -> {input: value}
    for arm, recs in arms.items():
        for cell in set(CELLS) | set(TEACHER_CELLS) | {(p, r, q) for p in ("trained",) for r in ("window",) for q in ("L_gwin",)}:
            v = per_input(recs, *cell)
            if v:
                vals[cell][arm] = v
                res["levels"].setdefault("|".join(cell), {})[arm] = level(v)
    t = vals.get(("teacher", "window", "L_gwin"), {}).get("teacher", {})
    tl = level(t)
    res["validity"] = {"teacher_window_L_gwin": tl, "teacher_points_at_gold": bool(tl.get("n_inputs") and tl["ci95"][0] > 1.0)}
    for cell in CELLS:
        key = "|".join(cell); res["contrasts"][key] = {}
        for g, (pa, pb) in GROUPS.items():
            A = {s: vals[cell][pa.format(s)] for s in SEEDS if pa.format(s) in vals[cell]}
            B = {s: vals[cell][pb.format(s)] for s in SEEDS if pb.format(s) in vals[cell]}
            if set(A) & set(B):
                c = mean_contrast(A, B); c["detected"] = bool(c.get("ci95") and c["ci95"][0] > 0)
            else:
                c = {"n_inputs": 0, "note": "no complete seed pair"}
            res["contrasts"][key][g] = c
        if NOWIN in vals[cell]:
            if MISTILL[0] in vals[cell]:
                c = mean_contrast({0: vals[cell][MISTILL[0]]}, {0: vals[cell][NOWIN]}); c["detected"] = bool(c.get("ci95") and c["ci95"][0] > 0)
                res["nowindow"].setdefault(key, {})["mistill_s0_minus_nowindow_s0"] = c
            u = unpaired_contrast(MISTILL, [NOWIN], vals[cell]); u["detected"] = bool(u.get("ci95") and u["ci95"][0] > 0) if u.get("n_inputs") else None
            res["nowindow"].setdefault(key, {})["mistill_3seeds_minus_nowindow"] = u
    p = res["contrasts"]["|".join(CELLS[0])].get(PRIMARY, {})
    res["decision"] = {"primary": "|".join(CELLS[0]) + " " + PRIMARY, "mean": p.get("mean"), "ci95": p.get("ci95"),
                       "detected": bool(p.get("detected")), "teacher_valid": res["validity"]["teacher_points_at_gold"],
                       "label": ("detected" if p.get("detected") else "not detected") if res["validity"]["teacher_points_at_gold"] else "no target (teacher validity failed)"}
    f3 = lambda c: f"{c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
    md = [f"# DT-007 Stage B — the supervised heads on the CodiEsp-X gold evidence, batch {a.batch} (PLAN §4; the frozen read)\n",
          f"Teacher-forced on the teacher's traces. L = within-note lift (1 = in proportion to length); gwin = the loss's 32-word windows over the gold span. "
          f"Inputs per arm: {res['inputs']}.\n",
          f"**Validity:** teacher locus pool, window, L_gwin = {f3(tl) if tl.get('n_inputs') else '—'} (n {tl.get('n_inputs', 0)}) → "
          f"{'points at the gold evidence (interval above 1)' if res['validity']['teacher_points_at_gold'] else 'FAILS (interval not above 1): no target'}\n",
          f"**Primary ({res['decision']['primary']}):** {f3(p) if p.get('n_inputs') else '—'}; {res['decision']['label']}\n",
          "| cell (pool|role|quantity) | arm levels: mean (n) |", "|---|---|"]
    for key, lv in res["levels"].items():
        md.append(f"| {key} | " + "; ".join(f"{arm.replace('Qwen3-4B__', '')} {v['mean']:.3f} ({v['n_inputs']})" for arm, v in lv.items() if v.get("n_inputs")) + " |")
    md += ["", "| cell | contrast | n inputs | mean [95 %] | median | above / below | sign p | detected |", "|---|---|---|---|---|---|---|---|"]
    for key, cs in res["contrasts"].items():
        for g, c in cs.items():
            if not c.get("n_inputs"):
                md.append(f"| {key} | {g} | — | {c.get('note', 'n/a')} | | | | — |"); continue
            md.append(f"| {key} | {g} | {c['n_inputs']} | {f3(c)} | {c['median']:+.3f} | {c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {'YES' if c['detected'] else 'no'} |")
    for key, cs in res["nowindow"].items():
        for g, c in cs.items():
            if c.get("n_inputs"):
                md.append(f"| {key} | {g} | {c['n_inputs']} | {f3(c)} | {c['median']:+.3f} | {c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {'YES' if c['detected'] else 'no'} |")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
