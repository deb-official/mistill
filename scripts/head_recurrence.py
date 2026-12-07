"""Do the SAME heads carry CoarseScore across examples?

This is the question the whole campaign turns on. Trace generation is non-deterministic
even at a fixed seed (LOGBOOK §8), so no single trace is reproducible -- but the paper
does not need one to be. It needs a stable SET of heads to do the filtering across
traces. A per-example effect that never recurs is indistinguishable from noise selected
post hoc out of 1,600 candidates.

Two tests, because they fail differently:

  STOUFFER   combines each head's per-example z into sum(z)/sqrt(n). Uses the full
             signal rather than just rank, so it is the more powerful test -- but it
             rewards a head that is weakly positive everywhere as much as one that is
             strong in half the cases.

  TOP-K      counts how often a head lands in an example's top K by z, against a
             binomial null. Insensitive to magnitude, so it catches the "strong in a
             few cases" pattern Stouffer dilutes.

Both are Bonferroni-corrected over the full head pool. The proxy metric returned zero
survivors under exactly this correction; that is the bar.
"""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path

VARIANTS = ("full", "nosink", "block")
NULLS = ("random", "mm")     # mm = another example's gold anchors


def norm_sf(z):
    """P(Z > z) for standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def binom_ge(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-block-mass", type=float, default=1e-3)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--arm", default="nodx")
    args = ap.parse_args()
    run = Path(args.run_dir)

    exs = [d for d in sorted(run.iterdir()) if (d / "coarse.jsonl").exists()]
    if args.arm:
        exs = [d for d in exs if d.name.endswith(args.arm)]
    print(f"{len(exs)} examples (arm={args.arm}), "
          f"block_mass floor {args.min_block_mass}, top-K {args.topk}\n")

    for v, nullkind in [(v, nk) for v in VARIANTS for nk in NULLS]:
        z_by_head = defaultdict(list)
        top_counts = Counter()
        pool = 0
        for d in exs:
            rows = [json.loads(l) for l in (d / "coarse.jsonl").read_text().splitlines()]
            sel = [r for r in rows if r["block_mass"] >= args.min_block_mass]
            pool = max(pool, len(sel))
            zs = []
            if f"coarse_{v}_{nullkind}_mean" not in (sel[0] if sel else {}):
                sel = []
            for r in sel:
                sd = max(r[f"coarse_{v}_{nullkind}_sd"], 1e-9)
                z = (r[f"coarse_{v}_oracle"] - r[f"coarse_{v}_{nullkind}_mean"]) / sd
                z_by_head[(r["layer"], r["head"])].append(z)
                zs.append(((r["layer"], r["head"]), z))
            zs.sort(key=lambda x: -x[1])
            top_counts.update(h for h, _ in zs[: args.topk])

        n_ex = len(exs)
        full = {h: v_ for h, v_ in z_by_head.items() if len(v_) == n_ex}
        print(f"=== {v} vs {nullkind} null   heads in all {n_ex} examples: {len(full)}")
        if not full:
            print("    (null not present in this run's records)\n")
            continue

        stouffer = {h: sum(zz) / math.sqrt(len(zz)) for h, zz in full.items()}
        m = len(full)
        # A per-head effect and a GLOBAL bias look identical in the survivor count.
        # If oracle anchors differ from random ones in some way every head responds to
        # (description length, token frequency, embedding norm), then cos(Delta, oracle)
        # exceeds cos(Delta, random) everywhere for reasons unrelated to filtering, and
        # the whole z distribution shifts. Head-specific selectivity instead leaves the
        # bulk near zero with a positive tail -- and, crucially, a NEGATIVE tail of
        # comparable size, since noise is symmetric.
        vals = sorted(stouffer.values())
        mean_z = sum(vals) / len(vals)
        med_z = vals[len(vals) // 2]
        neg = sum(1 for h, z in stouffer.items() if min(1.0, norm_sf(-z) * m) < 0.05)
        print(f"  z distribution: mean {mean_z:+.2f}  median {med_z:+.2f}  "
              f"min {vals[0]:+.2f}  max {vals[-1]:+.2f}")
        print(f"  survivors: positive tail (reported below) vs negative tail {neg}")
        best = sorted(stouffer.items(), key=lambda x: -x[1])[:5]
        surv = 0
        print(f"  STOUFFER (Bonferroni x{m})")
        for h, z in best:
            p = norm_sf(z)
            bp = min(1.0, p * m)
            surv += bp < 0.05
            print(f"    L{h[0]:2d}H{h[1]:2d}  z={z:6.2f}  p={p:.2e}  "
                  f"bonf={bp:.4f}{'  SURVIVES' if bp < 0.05 else ''}")
        n_surv = sum(1 for h, z in stouffer.items() if min(1.0, norm_sf(z) * m) < 0.05)
        print(f"    -> {n_surv} of {m} heads survive Bonferroni at 0.05")

        p_null = args.topk / max(pool, 1)
        print(f"  TOP-{args.topk} RECURRENCE (p_null={p_null:.4f}, "
              f"expected {p_null*n_ex:.2f})")
        n_surv2 = 0
        for h, k in top_counts.most_common(5):
            pv = binom_ge(k, n_ex, p_null)
            bp = min(1.0, pv * pool)
            n_surv2 += bp < 0.05
            print(f"    L{h[0]:2d}H{h[1]:2d}  {k:2d}/{n_ex}  p={pv:.2e}  "
                  f"bonf={bp:.4f}{'  SURVIVES' if bp < 0.05 else ''}")
        tot = sum(1 for h, k in top_counts.items()
                  if min(1.0, binom_ge(k, n_ex, p_null) * pool) < 0.05)
        print(f"    -> {tot} heads survive Bonferroni at 0.05\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
