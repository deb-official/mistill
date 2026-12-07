#!/usr/bin/env python3
"""Project a head-set file (a teacher's `head_sets_contrast.json`) into a smaller model's shape for a TIMING smoke: per
kind, the ranking restricted to heads with l < n_layers and h < n_heads, the importances re-attached as a dict (which
mistill.mech.importances accepts) and the stored `weights` dropped so head_pool recomputes the pool from the kept heads.
Smoke only -- a student's supervised pool is its OWN ranking (HD-MQ-base / HD-S); this file must never feed a reported run.

  python scripts/dt004/project_head_set.py --sets $S/HD-MQ-smoke/head_sets_contrast.json --n-layers 36 --n-heads 32 --out $S/HD-MQ-smoke/head_sets_student_SMOKE_ONLY.json
"""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve(); sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.mech import importances   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", required=True); ap.add_argument("--n-layers", type=int, required=True)
    ap.add_argument("--n-heads", type=int, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sets = json.loads(Path(a.sets).read_text()); out = {"_note": f"SMOKE ONLY: {Path(a.sets).name} projected into a {a.n_layers}x{a.n_heads} model; never a reported pool"}
    for kind, rec in sets.items():
        if not isinstance(rec, dict) or "ranking_contrast" not in rec:
            continue
        order, I = importances(rec)
        keep = [h for h in order if (lambda m: int(m.group(1)) < a.n_layers and int(m.group(2)) < a.n_heads)(re.fullmatch(r"L(\d+)H(\d+)", h))]
        out[kind] = {"ranking_contrast": keep, "I_contrast": {h: float(I[h]) for h in keep}, "projected_from": a.sets, "kept": len(keep), "of": len(order)}
        print(f"{kind}: kept {len(keep)} of {len(order)} heads; top {keep[:3]}")
    Path(a.out).write_text(json.dumps(out, indent=1)); print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
