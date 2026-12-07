#!/usr/bin/env python3
"""W0.7: is the interaction term's contribution proxy faithful to exact per-head effects?

The interaction target's `c` (mistill.mech.set_contribution) is the pool-weighted sum of per-head direct-logit
effects divided by max(|margin|, MARGIN_FLOOR); per head that numerator is exactly attr.npz's `DLA` (the head's
write projected on the margin direction, attribute_heads.py). The exact per-head effect of mean-ablating a head is
`EX` (patched margin - clean margin; importance I = -EX), refined for P2C in exact2.npz (the nominees patched at
every P2C event). This script correlates, on the teacher's characterization notes, c_h = DLA_h / max(|m|, floor)
and m*c_h with I_h, per event across the patched heads (median over events) and per head pooled over events; the
first-order attribution A is reported beside as the reference App. C already quotes.

  python scripts/proxy_faithfulness.py --run-dir artifacts/HD-001 --out artifacts/REBUTTAL/W0.7/proxy_faithfulness.json
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.mech import MARGIN_FLOOR  # noqa: E402


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y).correlation
    return float(r) if r == r else float("nan")


def pearson(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kind", default="P2C")
    ap.add_argument("--min-heads", type=int, default=4, help="events with fewer exact-patched heads are skipped")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    per_event = defaultdict(list)                       # stat -> per-event values
    pooled = defaultdict(lambda: defaultdict(list))     # head -> quantity -> per-event values
    n_notes = n_events = 0
    labels = None
    for d in sorted(p for p in run.iterdir() if (p / "exact2.npz").exists() and (p / "attr.npz").exists()):
        z1, z2 = np.load(d / "attr.npz"), np.load(d / "exact2.npz")
        if labels is None:
            labels = [f"L{l}H{h}" for l, h in z1["layer_head"]]
        kind = z2["kind"].astype(str)
        EX, A, DLA, m = z2["EX"], z1["A"], z1["DLA"], z1["margin"].astype(float)
        assert (z1["kind"].astype(str) == kind).all() and (z1["q"] == z2["q"]).all()
        used = False
        for i in np.nonzero(kind == args.kind)[0]:
            f = np.isfinite(EX[i])
            if f.sum() < args.min_heads:
                continue
            I = -EX[i][f]
            c = DLA[i][f] / max(abs(m[i]), MARGIN_FLOOR)
            mc = m[i] * c
            a = A[i][f]
            per_event["spearman_c"].append(spearman(c, I)); per_event["spearman_mc"].append(spearman(mc, I))
            per_event["spearman_A"].append(spearman(a, I))
            per_event["pearson_c"].append(pearson(c, I)); per_event["pearson_mc"].append(pearson(mc, I))
            per_event["pearson_A"].append(pearson(a, I))
            per_event["sign_agree_mc"].append(float(np.mean(np.sign(mc) == np.sign(I))))
            per_event["sign_agree_A"].append(float(np.mean(np.sign(a) == np.sign(I))))
            per_event["abs_ratio_DLA_over_I"].append(float(np.median(np.abs(DLA[i][f])) / max(np.median(np.abs(I)), 1e-9)))
            per_event["margin"].append(float(m[i])); per_event["n_heads"].append(int(f.sum()))
            for j in np.nonzero(f)[0]:
                pooled[labels[j]]["I"].append(float(-EX[i][j])); pooled[labels[j]]["c"].append(float(DLA[i][j] / max(abs(m[i]), MARGIN_FLOOR)))
                pooled[labels[j]]["mc"].append(float(m[i] * DLA[i][j] / max(abs(m[i]), MARGIN_FLOOR))); pooled[labels[j]]["A"].append(float(A[i][j]))
            n_events += 1; used = True
        n_notes += used
    heads = [h for h, v in pooled.items() if len(v["I"]) >= 10]
    hI = np.array([np.mean(pooled[h]["I"]) for h in heads]); hc = np.array([np.mean(pooled[h]["c"]) for h in heads])
    hmc = np.array([np.mean(pooled[h]["mc"]) for h in heads]); hA = np.array([np.mean(pooled[h]["A"]) for h in heads])
    res = {"kind": args.kind, "n_notes": n_notes, "n_events": n_events, "n_heads_pooled": len(heads), "floor": MARGIN_FLOOR,
           "per_event_median": {k: float(np.nanmedian(v)) for k, v in per_event.items()},
           "per_event_iqr": {k: [float(np.nanpercentile(v, 25)), float(np.nanpercentile(v, 75))] for k, v in per_event.items()},
           "pooled_over_events": {"spearman_c": spearman(hc, hI), "spearman_mc": spearman(hmc, hI), "spearman_A": spearman(hA, hI),
                                  "pearson_c": pearson(hc, hI), "pearson_mc": pearson(hmc, hI), "pearson_A": pearson(hA, hI),
                                  "sign_agree_mc": float(np.mean(np.sign(hmc) == np.sign(hI))), "sign_agree_A": float(np.mean(np.sign(hA) == np.sign(hI)))},
           "top_heads": [{"head": heads[j], "I": float(hI[j]), "c": float(hc[j]), "mc": float(hmc[j]), "A": float(hA[j]), "n": len(pooled[heads[j]]["I"])}
                         for j in np.argsort(-hI)[:20]]}
    print(f"{args.kind}: {n_events} events on {n_notes} notes with exact patches; {len(heads)} heads with >= 10 patched events")
    print(f"  per event (median [IQR] over events; {int(np.median(per_event['n_heads']))} heads per event):")
    for k in ("spearman_c", "spearman_mc", "spearman_A", "pearson_c", "pearson_mc", "pearson_A", "sign_agree_mc", "sign_agree_A", "abs_ratio_DLA_over_I"):
        lo, hi = res["per_event_iqr"][k]
        print(f"    {k:22s} {res['per_event_median'][k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  pooled over events, across {len(heads)} heads:")
    for k, v in res["pooled_over_events"].items():
        print(f"    {k:22s} {v:+.3f}")
    print(f"  {'head':8s} {'I exact':>8s} {'c':>8s} {'m*c':>8s} {'A':>8s} {'n':>4s}")
    for t in res["top_heads"]:
        print(f"  {t['head']:8s} {t['I']:+8.3f} {t['c']:+8.3f} {t['mc']:+8.3f} {t['A']:+8.3f} {t['n']:4d}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
