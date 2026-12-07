#!/usr/bin/env python3
"""W1.2: paired per-note task comparison of one eval directory against reference eval directories, by path (the
lambda-sweep test cells carry a `_test` suffix that the arm-name readers do not parse). Per note: F1 (set_prf);
paired sign test and Wilcoxon over the 150 notes, mean per-note delta with a paired bootstrap CI, and the corpus-level
micro-F1 difference with a bootstrap-over-notes CI (W0.1's estimand).

  python scripts/rebuttal/w12_paired_test.py --eval artifacts/DT-001/eval/Qwen3-4B__mech_fp32_l0.03__s0_test \
      --refs artifacts/DT-000/eval/Qwen3-4B__vanilla__s0 artifacts/DT-000/eval/Qwen3-4B__vanilla__s1 ... [--out ...json]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mistill.metrics import set_prf, micro_f1, paired_bootstrap, wilcoxon_p  # noqa: E402
from read_mech import sign_p  # noqa: E402


def load(d):
    rows = {r["example_id"]: r for r in map(json.loads, Path(d, "predictions.jsonl").read_text().splitlines())}
    return rows


def corpus_f1(rows, ids):
    return micro_f1([rows[i]["pred"] for i in ids], [rows[i]["gold"] for i in ids])["micro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    A = load(args.eval); rng = np.random.default_rng(0); res = {"eval": args.eval, "refs": {}}
    print(f"{Path(args.eval).name}: corpus micro-F1 {corpus_f1(A, sorted(A)):.4f} on {len(A)} notes")
    for r in args.refs:
        B = load(r); ids = sorted(set(A) & set(B))
        fa = np.array([set_prf(A[i]["pred"], A[i]["gold"])[5] for i in ids]); fb = np.array([set_prf(B[i]["pred"], B[i]["gold"])[5] for i in ids])
        d = fa - fb; w, l = int((d > 0).sum()), int((d < 0).sum())
        pb = paired_bootstrap(fb, fa, n_boot=args.n_boot)
        ca, cb = corpus_f1(A, ids), corpus_f1(B, ids)
        boots = []
        for _ in range(args.n_boot):
            s = [ids[k] for k in rng.integers(0, len(ids), len(ids))]
            boots.append(corpus_f1(A, s) - corpus_f1(B, s))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wp = wilcoxon_p(fb, fa)
        print(f"  vs {Path(r).name}: corpus Δ {ca - cb:+.4f} [{lo:+.4f}, {hi:+.4f}] ({ca:.4f} vs {cb:.4f}); per-note ΔF1 mean {d.mean():+.4f} "
              f"[{pb['ci_lo']:+.4f}, {pb['ci_hi']:+.4f}], higher on {w}/{w + l} notes, sign p {sign_p(max(w, l), w + l):.2g}, Wilcoxon p {wp:.2g}")
        res["refs"][Path(r).name] = {"n": len(ids), "corpus_f1": ca, "ref_corpus_f1": cb, "corpus_delta": ca - cb, "corpus_ci": [float(lo), float(hi)],
                                     "note_delta_mean": float(d.mean()), "note_ci": [pb["ci_lo"], pb["ci_hi"]], "higher": w, "lower": l,
                                     "sign_p": sign_p(max(w, l), w + l), "wilcoxon_p": wp}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
