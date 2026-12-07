"""The positive control: while the model is about to emit code X, does any head align
with X's own description more than with 20 arbitrary code descriptions?

If nothing registers here, the measurement stack cannot detect alignment at all and no
null it produces means anything -- including the 0/1,572 negative from offset mode.
Same construction on both sides of the comparison (one code's description vs another's),
so stable per-head bias cancels.
"""
import argparse, json, math
from pathlib import Path
from statistics import median

VARIANTS = ("full", "nosink", "block")


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-block-mass", type=float, default=1e-3)
    args = ap.parse_args()
    run = Path(args.run_dir)
    exs = [d for d in sorted(run.iterdir()) if (d / "coarse.jsonl").exists()]
    print(f"{len(exs)} examples\n")

    for d in exs:
        meta = json.loads((d / "meta.json").read_text())
        rows = [json.loads(l) for l in (d / "coarse.jsonl").read_text().splitlines()]
        sel = [r for r in rows if r["block_mass"] >= args.min_block_mass]
        codes = [c for _, c in meta.get("mentions", [])]
        print(f"=== {d.name}  ({meta.get('n_self_positions', 0)} self-anchored positions, "
              f"codes: {', '.join(codes[:6])})")
        if not sel or f"self_full" not in sel[0]:
            print("   (no self-anchor fields)\n")
            continue
        print(f"   {'variant':<8}{'top z':>8}{'heads z>3':>11}{'heads z>4':>11}"
              f"{'self>mm':>10}{'bonf p':>10}")
        for v in VARIANTS:
            z = [(r[f"self_{v}"] - r[f"self_{v}_mm_mean"])
                 / max(r[f"self_{v}_mm_sd"], 1e-9) for r in sel]
            wins = sum(1 for x in z if x > 0)
            m = len(sel)
            bp = min(1.0, norm_sf(max(z)) * m)
            print(f"   {v:<8}{max(z):>8.2f}{sum(1 for x in z if x > 3):>11}"
                  f"{sum(1 for x in z if x > 4):>11}"
                  f"{wins/len(z)*100:>9.1f}%{bp:>10.4f}"
                  + ("  SURVIVES" if bp < 0.05 else ""))
        # for comparison at the SAME positions: the case-level question
        print(f"   {'-- case-level at these positions --':<40}")
        for v in VARIANTS:
            zc = [(r[f"coarse_{v}_oracle"] - r[f"coarse_{v}_mm_mean"])
                  / max(r[f"coarse_{v}_mm_sd"], 1e-9) for r in sel]
            print(f"   {v:<8}{max(zc):>8.2f}{sum(1 for x in zc if x > 3):>11}"
                  f"{sum(1 for x in zc if x > 4):>11}"
                  f"{sum(1 for x in zc if x > 0)/len(zc)*100:>9.1f}%"
                  f"{min(1.0, norm_sf(max(zc))*len(sel)):>10.4f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
