#!/usr/bin/env python3
"""DT-007 Stage B2 -- THE read (PLAN/DT-007-EXPLAIN.md §4b, pre-registered 2026-11-01 12:55 EST before any B2 output). Numbers only.

The Stage B reader's functions (evidence_heads_read.py: event_quantities, per_input, level, load) applied to the B2 tree (test250), with
the B2 primary:
  PRIMARY  bf16 MISTILL - bf16 CoT-KD, pool `own` (each arm's own CodiEsp heads), role `window`, L_gwin -- the §6 statistic
           (codiesp_transfer_read.mean_contrast). Detected = interval above 0.
  POSITIVE (the author's condition for the gold-evidence deletion test, on own heads) = the primary detected AND the teacher validity met.
  VALIDITY the teacher's locus pool, window, L_gwin with the input-bootstrap interval above 1 -- read first; a failure labels the primary
           "no target" (not positive).
Secondaries (decide nothing): the absolute share a_gwin = m(gwin) / m(all) on own heads; MISTILL - RandHeads; the fp32 pair; MISTILL s0 -
no-window s0 (paired) and the three MISTILL seeds - no-window (unpaired); the `sup` cells of B; the own P1 and P2C roles; s_note.
The lock is checked first (exit 3 on a mismatch), a mapping-mismatched input refuses the batch (exit 4), an output is never overwritten.

  python scripts/dt007/evidence_heads_b2_read.py --root $A/DT-007/B2 --batch test250 --lock $A/DT-007/B2/LOCK.json --out $A/DT-007/B2_RESULT_test250
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import GROUPS, PRIMARY, SEEDS, mean_contrast           # noqa: E402
from xtask_read import unpaired_contrast                                          # noqa: E402
from evidence_heads_read import MISTILL, NOWIN, level, load, per_input            # noqa: E402  (the Stage B reader, unchanged)
import lock as LK                                                                 # noqa: E402

PRIMARY_CELL = ("own", "window", "L_gwin")
CELLS = [PRIMARY_CELL, ("own", "window", "a_gwin"), ("own", "window", "s_note"), ("own", "P1", "L_gwin"), ("own", "P2C", "L_gwin"),
         ("sup", "window", "L_gwin"), ("sup", "window", "s_note"), ("sup", "window", "a_gwin"), ("random", "window", "L_gwin")]
TEACHER = [("teacher", "window", "L_gwin"), ("teacher", "window", "s_note"), ("teacher", "window", "a_gwin")]


def per_input_any(recs, pool, role, quant):
    """L_* / s_note through the Stage B reader; the absolute share a_gwin = m(gwin) / m(all) per event (mean over the role's events)."""
    if quant != "a_gwin":
        return per_input(recs, pool, role, quant)
    out = {}
    for r in recs:
        v = [e["mass"][pool]["gwin"] / e["mass"][pool]["all"] for e in r.get("events", []) if e["role"] == role and pool in e["mass"] and e["mass"][pool]["all"] > 0]
        if v:
            out[r["input"]] = float(np.mean(v))
    return out


def detected(c):
    return bool(c.get("n_inputs") and c.get("ci95") and c["ci95"][0] > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--batch", default="test250"); ap.add_argument("--lock", required=True)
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
    res = {"rule": "PLAN/DT-007-EXPLAIN.md §4b (pre-registered 2026-11-01 12:55 EST)", "batch": a.batch, "arms_read": sorted(arms),
           "inputs": {arm: len(r) for arm, r in arms.items()}, "levels": {}, "contrasts": {}, "nowindow": {}}
    vals = defaultdict(dict)
    for arm, recs in arms.items():
        for cell in CELLS + TEACHER:
            v = per_input_any(recs, *cell)
            if v:
                vals[cell][arm] = v; res["levels"].setdefault("|".join(cell), {})[arm] = level(v)
    tl = level(vals.get(("teacher", "window", "L_gwin"), {}).get("teacher", {}))
    valid = bool(tl.get("n_inputs") and tl["ci95"][0] > 1.0)
    res["validity"] = {"teacher_window_L_gwin": tl, "teacher_points_at_gold": valid}
    for cell in CELLS:
        key = "|".join(cell); res["contrasts"][key] = {}
        for g, (pa, pb) in GROUPS.items():
            A = {s: vals[cell][pa.format(s)] for s in SEEDS if pa.format(s) in vals[cell]}
            B = {s: vals[cell][pb.format(s)] for s in SEEDS if pb.format(s) in vals[cell]}
            c = mean_contrast(A, B) if set(A) & set(B) else {"n_inputs": 0, "note": "no complete seed pair"}
            c["detected"] = detected(c); res["contrasts"][key][g] = c
        if NOWIN in vals[cell] and MISTILL[0] in vals[cell]:
            c = mean_contrast({0: vals[cell][MISTILL[0]]}, {0: vals[cell][NOWIN]}); c["detected"] = detected(c)
            u = unpaired_contrast(MISTILL, [NOWIN], vals[cell]); u["detected"] = detected(u)
            res["nowindow"][key] = {"mistill_s0_minus_nowindow_s0": c, "mistill_3seeds_minus_nowindow": u}
    p = res["contrasts"]["|".join(PRIMARY_CELL)][PRIMARY]
    res["decision"] = {"primary": "|".join(PRIMARY_CELL) + " " + PRIMARY, "mean": p.get("mean"), "ci95": p.get("ci95"), "median": p.get("median"),
                       "detected": p["detected"], "teacher_valid": valid, "positive": bool(p["detected"] and valid),
                       "label": ("POSITIVE (primary detected)" if p["detected"] else "not detected") if valid else "no target (teacher validity failed)"}
    f3 = lambda c: f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    md = [f"# DT-007 Stage B2 — the students' OWN heads on the CodiEsp-X gold evidence, {a.batch} (PLAN §4b; the frozen read)\n",
          "Teacher-forced on the teacher's own test250 generations; the locked Stage B instrument. L = within-note lift; a = absolute share of all the pooled attention.\n",
          f"**Validity:** teacher locus pool, window, L_gwin = {f3(tl) if tl.get('n_inputs') else '—'} (n {tl.get('n_inputs', 0)}) → {'met' if valid else 'FAILS: no target'}\n",
          f"**Primary ({res['decision']['primary']}):** {f3(p) if p.get('n_inputs') else '—'} (median {p.get('median', float('nan')):+.4f}"
          f"{', ' + str(p['sign']['pos']) + ' / ' + str(p['sign']['neg']) if p.get('sign') else ''}) → **{res['decision']['label']}**\n",
          "| cell (pool|role|quantity) | arm levels: mean (n) |", "|---|---|"]
    for key, lv in res["levels"].items():
        md.append(f"| {key} | " + "; ".join(f"{arm.replace('Qwen3-4B__', '')} {v['mean']:.4f} ({v['n_inputs']})" for arm, v in lv.items() if v.get("n_inputs")) + " |")
    md += ["", "| cell | contrast | n inputs | mean [95 %] | median | above / below | sign p | detected |", "|---|---|---|---|---|---|---|---|"]
    for key, cs in list(res["contrasts"].items()) + [(k, v) for k, v in res["nowindow"].items()]:
        for g, c in cs.items():
            if not c.get("n_inputs"):
                md.append(f"| {key} | {g} | — | {c.get('note', 'n/a')} | | | | — |"); continue
            md.append(f"| {key} | {g} | {c['n_inputs']} | {f3(c)} | {c['median']:+.4f} | {c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {'YES' if c['detected'] else 'no'} |")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
