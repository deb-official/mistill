#!/usr/bin/env python3
"""DT-011-USE -- the AMENDMENT 5 reading (PLAN/DT-011-USE.md, AMENDMENT 5): MISTILL - RandHeads at EQUAL lambda, three points.
Numbers only; secondary, descriptive. Every RandHeads run here uses the same random pool (pool_seed 0).

  eq_l0.1   Qwen3-4B__mech__s<k>          - Qwen3-4B__mech_randheads_pool0_t1__s<k>   k = 1, 2 (the pool0 runs at lambda 0.1)
  eq_l0.3   Qwen3-4B__mech_l0.3__s0       - Qwen3-4B__mech_randheads_pool0_l0.3__s0   k = 0
  eq_l0.03  Qwen3-4B__mech_l0.03__s0      - Qwen3-4B__mech_randheads_pool0_l0.03__s0  k = 0
  eq_l0.03_mis3  Qwen3-4B__mech_l0.03__s0..s2 averaged - Qwen3-4B__mech_randheads_pool0_l0.03__s0 (its one seed repeated)
Part A (MDACE) only: cells own|window|AP (first), own|window|R@3, own|P1|AP, own|P2C|AP; statistic codiesp_transfer_read.mean_contrast
(per input the seed-averaged difference on the common support; 10,000-draw input bootstrap, seed 0). Labels "above" / "below" by the
interval, else "not distinguished". Changes no §4 reading and not the PRIMARY.
The lock is checked first (exit 3); an existing output is never overwritten.

  python scripts/dt011/use_read_amend5.py --root $A/DT-011/USE_read_amend5 --lock <lock> --out $A/DT-011/USE_RESULT_AMEND5
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve()
for p in (HERE.parent, HERE.parents[1] / "dt007", HERE.parents[1] / "dt006"):
    sys.path.insert(0, str(p))
from codiesp_transfer_read import mean_contrast                       # noqa: E402
import lock as LK                                                      # noqa: E402
from use_read import load_a, per_input_metric                           # noqa: E402

POINTS = {  # name: {seed: (MISTILL run, RandHeads run)}
    "eq_l0.1": {k: (f"Qwen3-4B__mech__s{k}", f"Qwen3-4B__mech_randheads_pool0_t1__s{k}") for k in (1, 2)},
    "eq_l0.3": {0: ("Qwen3-4B__mech_l0.3__s0", "Qwen3-4B__mech_randheads_pool0_l0.3__s0")},
    "eq_l0.03": {0: ("Qwen3-4B__mech_l0.03__s0", "Qwen3-4B__mech_randheads_pool0_l0.03__s0")},
    "eq_l0.03_mis3": {k: (f"Qwen3-4B__mech_l0.03__s{k}", "Qwen3-4B__mech_randheads_pool0_l0.03__s0") for k in (0, 1, 2)},
}
CELLS = [("own", "window", "AP"), ("own", "window", "R@3"), ("own", "P1", "AP"), ("own", "P2C", "AP")]


def label(ci):
    return "above" if ci[0] > 0 else "below" if ci[1] < 0 else "not distinguished"


def read_a(root):
    arms = load_a(root, "mdace"); out = {}
    for name, pairs in POINTS.items():
        miss = sorted({r for pr in pairs.values() for r in pr if r not in arms})
        if miss:
            out[name] = {"missing": miss}; continue
        for pool, role, metric in CELLS:
            A = {k: per_input_metric(arms[m], pool, role, metric) for k, (m, _) in pairs.items()}
            B = {k: per_input_metric(arms[r], pool, role, metric) for k, (_, r) in pairs.items()}
            c = mean_contrast(A, B)
            out[f"{name}|{pool}|{role}|{metric}"] = {"pairs": {str(k): list(v) for k, v in pairs.items()}, **c,
                                                     "label": label(c["ci95"]) if c.get("n_inputs") else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--lock", required=True); ap.add_argument("--repo", default=str(HERE.parents[2]))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = LK.check(a.lock, a.repo)
    if bad:
        print("LOCK MISMATCH:", *bad, sep="\n  "); return 3
    out = Path(a.out).with_suffix(".json")
    if out.exists():
        print(f"exists, never overwritten: {out}"); return 2
    res = {"rule": "PLAN/DT-011-USE.md AMENDMENT 5 (secondary, descriptive; equal lambda)", "A_mdace": read_a(a.root)}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
