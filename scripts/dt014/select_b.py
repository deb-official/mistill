#!/usr/bin/env python3
"""DT-014 run B, the selection (PLAN/DT-014-R2-RUNS.md §B.2, written before any of its inputs exist): which fp32 SmolLM3-3B
lambda the aim-aligned rule picks, from VALIDATION notes only. No test output is read here.

  Arms        SmolLM3-3B__mech_fp32_l{0.001,0.003,0.01,0.03,0.1}__s0; reference fp32 CoT-KD SmolLM3-3B__vanilla__s0.
  Val gain    per arm, own-heads normalised P2C recovery at k 40 on the V2 half (MV2-<arm>/: heads ranked on V1 = HDV1-<arm>),
              arm - CoT-KD paired per example (m4_paired.per_note, cfg global, min-range 1.0), mean over the shared examples.
  Constraint  validation micro-F1 (DT-001/eval/<arm>_val, the 100 val examples) >= CoT-KD's validation micro-F1 - 0.02.
  Pick        the eligible arm with the largest val gain; an arm within 0.01 of the best is tied with it; among tied arms the
              higher validation micro-F1 wins, and arms within 0.004 of each other there (W1.2's band) go to the smaller lambda.
              No eligible arm -> pick none.
  Written to <out>.json, which the B read lock names before read_b.py runs.

  python scripts/dt014/select_b.py --artifacts <tree>/artifacts --lock <selection lock> --out <tree>/artifacts/DT-014/B_SELECTION
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from m4_paired import per_note  # noqa: E402

LAMBDAS = ("0.001", "0.003", "0.01", "0.03", "0.1")
REF = "SmolLM3-3B__vanilla__s0"
MARGIN, TIE_GAIN, TIE_F1 = 0.02, 0.01, 0.004


def arm(l):
    return f"SmolLM3-3B__mech_fp32_l{l}__s0"


def v2(art, run, k=40, kind="P2C"):
    d = art / f"MV2-{run}"
    n = sum(1 for p in d.iterdir() if (p / "pass2.done").exists()) if d.is_dir() else 0
    if n < 50:
        raise SystemExit(f"{d}: {n}/50 V2 examples")
    return per_note(d, kind, k, "global", 1.0)


def val_f1(art, run):
    m = json.loads((art / "DT-001" / "eval" / f"{run}_val" / "metrics.json").read_text())
    if m.get("split") != "val" or m.get("n") != 100:
        raise SystemExit(f"{run}_val: split {m.get('split')} n {m.get('n')}")
    return float(m["micro_f1"]), m.get("answer_valid_rate")


def pick(rows, ref_f1):
    elig = [r for r in rows if r["val_micro_f1"] >= ref_f1 - MARGIN]
    if not elig:
        return None, "no arm within the task margin"
    best = max(r["val_gain_P2C_k40"] for r in elig)
    tied = [r for r in elig if r["val_gain_P2C_k40"] >= best - TIE_GAIN]
    top = max(r["val_micro_f1"] for r in tied)
    tied2 = [r for r in tied if r["val_micro_f1"] >= top - TIE_F1]
    w = min(tied2, key=lambda r: float(r["lambda"]))
    return w["lambda"], f"{len(elig)} eligible; {len(tied)} within {TIE_GAIN} of the best gain; {len(tied2)} within {TIE_F1} F1 -> smallest lambda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lock", required=True); ap.add_argument("--repo", default=str(HERE.parents[2]))
    a = ap.parse_args()
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    art = Path(a.artifacts)
    ref40, ref8 = v2(art, REF), v2(art, REF, 8)
    ref_f1, ref_valid = val_f1(art, REF)
    rows = []
    for l in LAMBDAS:
        r40, r8 = v2(art, arm(l)), v2(art, arm(l), 8)
        sh = sorted(set(r40) & set(ref40)); sh8 = sorted(set(r8) & set(ref8))
        f, valid = val_f1(art, arm(l))
        rows.append({"lambda": l, "arm": arm(l), "val_gain_P2C_k40": float(np.mean([r40[n] - ref40[n] for n in sh])),
                     "n_examples": len(sh), "level_P2C_k40": float(np.mean([r40[n] for n in sh])),
                     "val_gain_P2C_k8": float(np.mean([r8[n] - ref8[n] for n in sh8])) if sh8 else None,
                     "val_micro_f1": f, "val_answer_valid_rate": valid,
                     "eligible": f >= ref_f1 - MARGIN})
    lam, why = pick(rows, ref_f1)
    res = {"rule": "PLAN/DT-014-R2-RUNS.md §B.2", "lock": a.lock, "reference": REF, "reference_val_micro_f1": ref_f1,
           "reference_val_answer_valid_rate": ref_valid, "reference_level_P2C_k40": float(np.mean(list(ref40.values()))),
           "rows": rows, "pick": lam, "why": why,
           "pick_position": None if lam is None else ("edge" if lam in (LAMBDAS[0], LAMBDAS[-1]) else "interior")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
