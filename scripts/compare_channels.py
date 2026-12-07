"""Compare the code and description channels on a re-scored run.

The question DIAG-001 raised: earlier mechanism numbers were computed over code
identifier tokens, which carry 2.9% of head attention, while descriptions carry 30.8%.
If Phase-1 filtering is semantic it should appear in the description channel and be
absent or faint in the code channel.

Every lift here is paired with its own permutation null (random same-size code sets),
so `null_pctile` is the honest statistic: 0.5 means a head treats gold exactly like a
random set of the same size, whatever the raw lift happens to be.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
from statistics import median

FLOOR = 0.01
PHASES = ("early", "mid", "late")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--floor", type=float, default=FLOOR)
    args = ap.parse_args()
    run = Path(args.run_dir)

    exs = [d for d in sorted(run.iterdir()) if (d / "rescored.jsonl").exists()]
    print(f"{len(exs)} re-scored examples, label_mass floor {args.floor}\n")

    agg = defaultdict(lambda: defaultdict(list))
    for d in exs:
        rows = [json.loads(l) for l in (d / "rescored.jsonl").read_text().splitlines()]
        for ch in ("code", "desc"):
            for ph in PHASES:
                sel = [r for r in rows
                       if r["phase"] == ph and r[f"{ch}_mass"] >= args.floor]
                if not sel:
                    continue
                agg[(ch, ph)]["mass"].append(median(r[f"{ch}_mass"] for r in sel))
                agg[(ch, ph)]["lift"].append(median(r[f"{ch}_gold_lift"] for r in sel))
                agg[(ch, ph)]["pct"].append(median(r[f"{ch}_null_pctile"] for r in sel))
                agg[(ch, ph)]["null"].append(median(r[f"{ch}_null_mean"] for r in sel))
                agg[(ch, ph)]["n"].append(len(sel))
                # heads that beat 95% of their own null -- 5% expected by chance
                agg[(ch, ph)]["sig"].append(
                    sum(1 for r in sel if r[f"{ch}_null_pctile"] > 0.95) / len(sel))

    print(f"{'channel':<7}{'phase':<7}{'n heads':>9}{'med mass':>10}{'med lift':>10}"
          f"{'null mean':>11}{'med pctile':>12}{'% heads >95th':>15}")
    for ch in ("code", "desc"):
        for ph in PHASES:
            a = agg[(ch, ph)]
            if not a["lift"]:
                continue
            print(f"{ch:<7}{ph:<7}{median(a['n']):>9.0f}{median(a['mass']):>10.4f}"
                  f"{median(a['lift']):>10.3f}{median(a['null']):>11.3f}"
                  f"{median(a['pct']):>12.3f}{median(a['sig'])*100:>14.1f}%")

    print("\nreading: null mean ~1.0 means the analytic chance baseline holds;")
    print("         med pctile ~0.5 means the median head treats gold like a random set;")
    print("         '% heads >95th' should be 5.0% if nothing is happening.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
