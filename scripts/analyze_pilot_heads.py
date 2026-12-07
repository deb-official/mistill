"""Diagnose the per-head attention scores from a TR-005a run.

`gold_lift` is a ratio of two attention sums, so it is only meaningful for heads that
actually attend to the candidate-label block. A head that ignores labels entirely has
label_mass ~ 0, and its gold share is then noise over noise -- free to land anywhere up
to the arithmetic ceiling of 1/chance. Reporting max(gold_lift) without a floor on
label_mass therefore measures degenerate heads, not semantic ones.

This script reports the distribution with and without that floor so the difference is
visible rather than assumed.
"""
import argparse, json, statistics as st
from collections import defaultdict
from pathlib import Path

FLOORS = (0.0, 0.001, 0.01, 0.05, 0.1, 0.25)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--floor", type=float, default=0.01,
                    help="min label_mass for a head to count")
    args = ap.parse_args()

    run = Path(args.run_dir)
    for ex in sorted((run / "examples").iterdir()):
        hs = ex / "head_scores.jsonl"
        rec = ex / "record.json"
        if not hs.exists():
            continue
        r = json.loads(rec.read_text())
        rows = [json.loads(l) for l in hs.read_text().splitlines()]
        chance = r["chance_gold_share"]
        print(f"\n{'='*74}\n{ex.name}  "
              f"F1={r['score']['f1']:.3f} R={r['score']['recall']:.3f}  "
              f"gold_tok={r['gold_tokens']} label_tok={r['label_tokens']:,}")
        print(f"chance gold share = {chance:.6f}  ->  gold_lift ceiling = {1/chance:.1f}")

        phases = list(dict.fromkeys(x["phase"] for x in rows))
        for ph in phases:
            sub = [x for x in rows if x["phase"] == ph]
            lm = [x["label_mass"] for x in sub]
            print(f"\n--- {ph}  (n={len(sub):,} head x pos)")
            print(f"    label_mass: median={st.median(lm):.2e}  "
                  f"p90={sorted(lm)[int(.9*len(lm))]:.2e}  max={max(lm):.3f}")
            print(f"    {'floor':>7} {'n':>7} {'max_lift':>9} {'ceiling%':>9}")
            for f in FLOORS:
                keep = [x for x in sub if x["label_mass"] >= f]
                if not keep:
                    print(f"    {f:7.3f} {0:7d} {'--':>9} {'--':>9}")
                    continue
                mx = max(x["gold_lift"] for x in keep)
                print(f"    {f:7.3f} {len(keep):7d} {mx:9.2f} {mx*chance*100:8.1f}%")
            keep = [x for x in sub if x["label_mass"] >= args.floor]
            if keep and "contrast" in keep[0]:
                cs = sorted(x["contrast"] for x in keep)
                print(f"    contrast (gold_lift/nearmiss_lift): median={cs[len(cs)//2]:.2f} "
                      f"p90={cs[int(.9*len(cs))]:.2f} max={cs[-1]:.2f}")

            keep = [x for x in sub if x["label_mass"] >= args.floor]
            top = sorted(keep, key=lambda x: -x["gold_lift"])[:5]
            if top:
                print(f"    top heads at floor {args.floor}:")
                hdr = ("L", "H", "lift", "label_mass", "gold_mass", "nearmiss", "kurt")
                print("      %3s %3s %8s %11s %10s %10s %8s" % hdr)
                for x in top:
                    print("      %3d %3d %8.2f %11.4f %10.2e %10.2e %8.1f" %
                          (x["layer"], x["head"], x["gold_lift"], x["label_mass"],
                           x["gold_mass"], x["nearmiss_mass"], x["kurtosis"]))

        # directional test, restricted to heads that look at labels in BOTH phases
        by_head = defaultdict(dict)
        for x in rows:
            if x["label_mass"] >= args.floor:
                by_head[(x["layer"], x["head"])].setdefault(x["phase"], []).append(x)
        paired = {k: v for k, v in by_head.items()
                  if "early" in v and "late" in v}
        if paired:
            print(f"\n--- directional tests (label_mass>={args.floor} in early AND late)"
                  f"   n={len(paired)} heads")
            for metric, claim in (("gold_lift", "Phase 1: sharp gold-aligned filtering"),
                                  ("contrast", "Phase 2: gold-vs-nearmiss refinement")):
                if metric not in next(iter(paired.values()))["early"][0]:
                    continue
                deltas = []
                for k, v in paired.items():
                    e = st.mean(x[metric] for x in v["early"])
                    l = st.mean(x[metric] for x in v["late"])
                    deltas.append((l - e, k, e, l))
                deltas.sort(reverse=True)
                up = sum(1 for d, *_ in deltas if d > 0)
                print(f"    {metric:10s} late>early in {up}/{len(paired)} "
                      f"({up/len(paired)*100:.0f}%)   [{claim}]")
                for d, (L, H), e, l in deltas[:3]:
                    print(f"        L{L:2d}H{H:2d} early={e:8.2f} late={l:8.2f} "
                          f"delta={d:+8.2f}")
        else:
            print(f"\n--- directional test: NO heads clear label_mass>={args.floor} "
                  f"in both early and late")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
