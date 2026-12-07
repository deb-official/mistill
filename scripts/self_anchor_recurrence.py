"""Do the SAME heads carry the self-anchor effect across examples?

The positive control fires in every example, but per-example significance selected from
1,572 heads is not a head discovery. The mechanistic claim needs a stable set. Same two
tests as before, and the same guard: a symmetric negative tail means the combination is
amplifying per-head idiosyncrasy rather than finding signal.
"""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

VARIANTS = ("full", "nosink", "block")


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def binom_ge(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-block-mass", type=float, default=1e-3)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--distinct-notes", action="store_true",
                    help="use only the nodx arm, so each note counts once")
    args = ap.parse_args()
    run = Path(args.run_dir)
    exs = [d for d in sorted(run.iterdir()) if (d / "coarse.jsonl").exists()]
    if args.distinct_notes:
        exs = [d for d in exs if d.name.endswith("_nodx")]
    print(f"{len(exs)} examples: {', '.join(d.name for d in exs)}\n")

    for v in VARIANTS:
        z_by_head, top_counts, pool = defaultdict(list), Counter(), 0
        for d in exs:
            rows = [json.loads(l) for l in (d / "coarse.jsonl").read_text().splitlines()]
            sel = [r for r in rows
                   if r["block_mass"] >= args.min_block_mass and f"self_{v}" in r]
            if not sel:
                continue
            pool = max(pool, len(sel))
            zs = []
            for r in sel:
                z = (r[f"self_{v}"] - r[f"self_{v}_mm_mean"]) \
                    / max(r[f"self_{v}_mm_sd"], 1e-9)
                z_by_head[(r["layer"], r["head"])].append(z)
                zs.append(((r["layer"], r["head"]), z))
            zs.sort(key=lambda x: -x[1])
            top_counts.update(h for h, _ in zs[: args.topk])

        n_ex = len(exs)
        full = {h: zz for h, zz in z_by_head.items() if len(zz) == n_ex}
        if not full:
            continue
        st = {h: sum(zz) / math.sqrt(len(zz)) for h, zz in full.items()}
        m = len(full)
        vals = sorted(st.values())
        pos = sum(1 for z in st.values() if min(1.0, norm_sf(z) * m) < 0.05)
        neg = sum(1 for z in st.values() if min(1.0, norm_sf(-z) * m) < 0.05)
        print(f"=== {v}   {m} heads in all {n_ex} examples")
        print(f"  z: mean {sum(vals)/len(vals):+.2f}  median {vals[len(vals)//2]:+.2f}  "
              f"min {vals[0]:+.2f}  max {vals[-1]:+.2f}")
        print(f"  STOUFFER survivors: {pos} positive / {neg} negative"
              + ("   <- symmetric, suspect" if neg > pos * 0.4 else "   <- one-sided"))
        for h, z in sorted(st.items(), key=lambda x: -x[1])[:5]:
            print(f"    L{h[0]:2d}H{h[1]:2d}  z={z:6.2f}  "
                  f"bonf={min(1.0, norm_sf(z)*m):.2e}")
        p_null = args.topk / max(pool, 1)
        surv = [(h, k) for h, k in top_counts.items()
                if min(1.0, binom_ge(k, n_ex, p_null) * pool) < 0.05]
        print(f"  TOP-{args.topk} RECURRENCE (expected {p_null*n_ex:.2f}): "
              f"{len(surv)} heads survive Bonferroni")
        for h, k in sorted(surv, key=lambda x: -x[1])[:5]:
            print(f"    L{h[0]:2d}H{h[1]:2d}  {k:2d}/{n_ex}  "
                  f"bonf={min(1.0, binom_ge(k, n_ex, p_null)*pool):.2e}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
