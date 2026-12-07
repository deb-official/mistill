"""Report CoarseScore across its three kurtosis variants, each against its own null.

The comparison that matters is not "is CoarseScore high" -- kappa alone reaches 1e5 --
but "does the oracle anchor beat a random anchor of the same size". z is computed per
head against that head's own 20-sample random-anchor null, so a head is only interesting
if its alignment with the case's clinical semantics exceeds its alignment with arbitrary
clinical semantics.
"""
import argparse, json
from pathlib import Path
from statistics import median

VARIANTS = ("full", "nosink", "block")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-block-mass", type=float, default=1e-3)
    args = ap.parse_args()
    run = Path(args.run_dir)
    exs = [d for d in sorted(run.iterdir()) if (d / "coarse.jsonl").exists()]
    print(f"{len(exs)} examples\n")

    print("--- sharpness: does restricting to candidates change what kappa sees? ---")
    print(f"{'example':<18}{'kurt full':>12}{'kurt nosink':>13}{'kurt block':>12}"
          f"{'n_eff block':>13}{'blk mass':>10}")
    for d in exs:
        rows = [json.loads(l) for l in (d / "coarse.jsonl").read_text().splitlines()]
        print(f"{d.name:<18}"
              + "".join(f"{median(r[f'kurt_{v}'] for r in rows):>12.0f}"
                        if v == 'full' else
                        f"{median(r[f'kurt_{v}'] for r in rows):>13.0f}"
                        if v == 'nosink' else
                        f"{median(r[f'kurt_{v}'] for r in rows):>12.0f}"
                        for v in VARIANTS)
              + f"{median(r['n_eff_block'] for r in rows):>13.1f}"
              + f"{median(r['block_mass'] for r in rows):>10.4f}")

    print(f"\n--- oracle vs random anchor, per variant "
          f"(heads with block_mass >= {args.min_block_mass}) ---")
    print(f"{'example':<18}{'variant':<8}{'top z':>8}{'heads z>3':>11}"
          f"{'oracle>rand':>13}{'n heads':>9}")
    for d in exs:
        rows = [json.loads(l) for l in (d / "coarse.jsonl").read_text().splitlines()]
        sel = [r for r in rows if r["block_mass"] >= args.min_block_mass]
        for v in VARIANTS:
            if not sel:
                continue
            z = [(r[f"coarse_{v}_oracle"] - r[f"coarse_{v}_random_mean"])
                 / max(r[f"coarse_{v}_random_sd"], 1e-9) for r in sel]
            wins = sum(1 for r in sel
                       if r[f"coarse_{v}_oracle"] > r[f"coarse_{v}_random_mean"])
            print(f"{d.name if v == VARIANTS[0] else '':<18}{v:<8}{max(z):>8.2f}"
                  f"{sum(1 for x in z if x > 3):>11}"
                  f"{wins/len(sel)*100:>12.1f}%{len(sel):>9}")
    print("\n50% oracle>rand and z<3 = the alignment term is not tracking case semantics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
