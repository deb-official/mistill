#!/usr/bin/env python3
"""Component statistics of a mech-target set (PLAN/DT-002-QWQ.md §6.3, the D1' gate): per supervised event, the pooled
attention's region mass m, the pooled set's margin contribution c, their product (the interaction target), the pooled
attention's entropy over buckets, and the pool weights' concentration from mech_config.json. Medians over the first N
train notes. --gate applies the pre-registered thresholds (P2 region-mass median >= 0.2 and |c| median >= 0.5, DT-001's
range) and exits 0 / 1; --compare prints a second set beside the first.

  python scripts/dt002/target_stats.py --targets $D/artifacts/DT-002/targets_mech_dtk_short --compare $D/artifacts/DT-001/targets_mech_dtk --gate
"""
import argparse, glob, json, math, sys
from pathlib import Path

import torch


def q(xs, k):
    xs = sorted(xs); return xs[int(k * (len(xs) - 1))] if xs else float("nan")


def stats(d, n_notes):
    cfg = json.loads((Path(d) / "mech_config.json").read_text())
    pools = {}
    for kind, w in cfg["pools"].items():
        ws = sorted(w.values(), reverse=True); tot = sum(ws); ws = [x / tot for x in ws]
        top = max(w, key=w.get)
        pools[kind] = {"n": len(ws), "top1": ws[0], "top8": sum(ws[:8]), "entropy": -sum(x * math.log(x) for x in ws if x > 0), "top_head": top}
    acc = {}
    for f in sorted(glob.glob(f"{d}/dt_train_*.mech.pt"))[:n_notes]:
        r = torch.load(f, weights_only=False, map_location="cpu")
        for ph, st in r["phases"].items():
            p = st["p"].float(); m = st["m"].float(); c = st["c"].float()
            ent = -(p.clamp_min(1e-9) * p.clamp_min(1e-9).log()).sum(-1)
            a = acc.setdefault(ph, {"m": [], "c": [], "mc": [], "ent": [], "ev": 0})
            a["m"] += m.tolist(); a["c"] += c.tolist(); a["mc"] += (m * c).tolist(); a["ent"] += ent.tolist(); a["ev"] += int(m.numel())
    out = {"model": cfg.get("model"), "head_sets": cfg.get("head_sets"), "pools": pools, "phases": {}}
    for ph, a in acc.items():
        out["phases"][ph] = {"events": a["ev"], "m_median": q(a["m"], .5), "absc_median": q([abs(x) for x in a["c"]], .5), "absc_p90": q([abs(x) for x in a["c"]], .9),
                             "mc_median": q(a["mc"], .5), "absmc_p90": q([abs(x) for x in a["mc"]], .9), "entropy_median": q(a["ent"], .5)}
    return out


def show(name, o):
    print(f"== {name}: model {Path(str(o['model'])).name}, head sets {o['head_sets']}")
    for kind, p in o["pools"].items():
        print(f"   pool {kind:5s} n {p['n']:2d} top1 {p['top1']:.3f} ({p['top_head']}) top8 mass {p['top8']:.3f} entropy {p['entropy']:.2f}")
    for ph, s in o["phases"].items():
        print(f"   {ph}: events {s['events']:6d} | region mass m median {s['m_median']:.3f} | |c| median {s['absc_median']:.3f} p90 {s['absc_p90']:.3f} | m*c median {s['mc_median']:+.4f} |m*c| p90 {s['absmc_p90']:.3f} | attn entropy median {s['entropy_median']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True); ap.add_argument("--compare", default=""); ap.add_argument("--n-notes", type=int, default=60)
    ap.add_argument("--gate", action="store_true"); ap.add_argument("--min-m", type=float, default=0.2); ap.add_argument("--min-c", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    o = stats(args.targets, args.n_notes); show(args.targets, o)
    if args.compare:
        show(args.compare, stats(args.compare, args.n_notes))
    if args.out:
        Path(args.out).write_text(json.dumps(o, indent=1))
    if args.gate:
        p2 = o["phases"].get("P2", {}); ok = p2.get("m_median", 0) >= args.min_m and p2.get("absc_median", 0) >= args.min_c
        print(f"GATE (P2 region mass >= {args.min_m}, |c| >= {args.min_c}): m {p2.get('m_median', float('nan')):.3f}, |c| {p2.get('absc_median', float('nan')):.3f} -> {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
