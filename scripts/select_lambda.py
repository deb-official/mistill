"""Apply DT-001 §3's pre-registered selection rule to the lambda grid.

The rule, fixed before the grid ran: **the pair with the highest micro-F1 on the 100 VAL notes;
ties broken by M1 P2C** — P2C and not P1, because DT-000's M4 showed Phase-1 recovery is
saturated even in the undistilled students, so a P1 tie-break would be choosing on noise
(PLAN/DT-001 §0.1(1)).

This exists as a script, written before the numbers did, so the choice is mechanical rather
than a judgement made while looking at the surface. It also prints the full 3x3, which is the
lambda-sensitivity the review asked for, and flags the case that would invalidate the grid:
a winner on the EDGE of the swept range, which means the useful region was never bracketed.

  python scripts/select_lambda.py --eval-dir artifacts/DT-001/eval [--markdown]
  python scripts/select_lambda.py --eval-dir artifacts/DT-001/eval --family mech_randheads_pool0 --json <out>   # DT-003 A2
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

NAME = re.compile(r"__mech_l([0-9.]+)_([0-9.]+)__s(\d+)$")
# W1.2 (rebuttal): the fp32 re-selection sweeps a single shared lambda, named __mech_fp32_l<L>__s<seed>;
# the lambda = 0.1 cell is the Stage-1 run's checkpoint evaluated on VAL under __mech_fp32__s<seed>_val.
NAME_FP32 = re.compile(r"__mech_fp32(?:_l([0-9.]+))?__s(\d+)(_val)?$")
# micro-F1 differences below this are a tie. Set from MEASURED run-to-run variation, not assumed:
# the pilot and the grid's identical lambda=(1,1) cell, same seed and code, scored 0.0441 and 0.0481
# on the 100 val notes (LOGBOOK 2026-09-20) -- the generation probe was drawing from the training RNG,
# since fixed, but 0.004 is the only measured number for one seed at this size. The original 1e-4 was
# an assumption and was forty times too tight. Override with --tie once seed repeats exist.
TIE_DEFAULT = 0.004
# DT-004 (PLAN §5.4): the task's primary metric (ICD micro-F1; MuSiQue answer F1) with a validity floor; the tie band is
# MEASURED on that task's validation data and passed as --tie (the clinical 0.004 is never carried over); a cell without the
# M1-type P2C measurement is INCOMPLETE and cannot win a tie.
METRIC_OF = {"icd": "micro_f1", "musique": "answer_f1"}


def load(d: Path, metric="micro_f1"):
    m, mech = d / "metrics.json", d / "mechanism.json"
    if not m.exists():
        return None
    j = json.loads(m.read_text())
    if not j.get("n"):
        return None                     # an eval dir with no scored notes is not a result
    out = {"micro_f1": j.get(metric), "metric": metric, "n": j["n"], "psp15": j.get("PSP@15"),
           "valid": j.get("answer_valid_rate"), "p2c": None, "p1": None}
    if mech.exists():
        k = json.loads(mech.read_text())
        out["p2c"] = (k.get("P2C") or {}).get("frac_positive")
        out["p1"] = (k.get("P1") or {}).get("frac_positive")
    return out


def select_family(root: Path, args) -> int:
    """The pre-registered rule over one family's single-lambda sweep (lambda_P1 = lambda_P2), DT-003 A2."""
    pat = re.compile(r"^" + re.escape(args.student) + r"__" + re.escape(args.family) + r"(?:_l([0-9.]+))?__s(\d+)(_val|_test)?$")
    cells, skipped = {}, []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        mt = pat.search(d.name)
        if not mt or int(mt.group(2)) != args.seed:
            continue
        if mt.group(3) == "_test" or (mt.group(1) is None and mt.group(3) != "_val"):
            skipped.append((d.name, "test eval / unsuffixed lambda-0.1 dir (test by the tier-1 convention)")); continue
        r = load(d, args.metric)
        if not r:
            continue
        split = json.loads((d / "metrics.json").read_text()).get("split")
        if split != "val":
            skipped.append((d.name, f"split {split!r} != 'val'")); continue
        lam = float(mt.group(1)) if mt.group(1) is not None else 0.1
        if lam in cells:
            skipped.append((d.name, f"duplicate lambda {lam:g} cell (kept {cells[lam]['dir']})")); continue
        r["dir"] = d.name
        cells[lam] = r
    for name, why in skipped:
        print(f"  skipped {name}: {why}")
    if not cells:
        print(f"no validation cells for family {args.family!r} (seed {args.seed}) under {root}")
        return 1
    lams = sorted(cells)
    print(f"family {args.student}__{args.family}: single-lambda sweep, {len(cells)} validation cells, seed {args.seed}, "
          f"evaluated on {max(r['n'] for r in cells.values())} val notes; metric {args.metric}, tie band {args.tie}, validity floor {args.valid_floor}\n")
    below = {k: r for k, r in cells.items() if args.valid_floor is not None and (r["valid"] is None or r["valid"] < args.valid_floor)}
    for k, r in below.items():
        print(f"  cell λ {k:g} below the validity floor ({r['valid']} < {args.valid_floor}): not eligible")
    eligible = {k: r for k, r in cells.items() if k not in below}
    if not eligible:
        print("no eligible cells (every cell below the validity floor)"); return 1
    if args.markdown:
        print("| λ | " + " | ".join(f"{a:g}" for a in lams) + " |")
        print("|" + "|".join("---" for _ in range(len(lams) + 1)) + "|")
    row = ["val micro-F1 / M1 P2C"]
    for a in lams:
        r = cells[a]
        row.append(f"{r['micro_f1']:.3f}" + (f" / {r['p2c']:.3f}" if r["p2c"] is not None else ""))
    print(("| " + " | ".join(row) + " |") if args.markdown else "  ".join(x.ljust(14) for x in row))
    best_f1 = max(r["micro_f1"] for r in eligible.values())
    tied = {k: r for k, r in eligible.items() if best_f1 - r["micro_f1"] <= args.tie}
    incomplete = [k for k, r in tied.items() if r["p2c"] is None] if (len(tied) > 1 and args.tie_rule == "m1p2c") else []
    if incomplete:
        print(f"  ** INCOMPLETE: tied cells λ {', '.join(f'{k:g}' for k in incomplete)} lack the M1 P2C tie-break measurement (mechanism.json); no pick until they have it")
    # the tie-break: the M1-type P2C fraction-positive (named exactly so), then the SMALLER lambda (DT-004 §5.4 residual rule)
    pick = (min(tied) if args.tie_rule == "smaller"                 # DT-004 L6 (2026-10-24): ties -> the smaller lambda only
            else max(tied, key=lambda k: ((tied[k]["p2c"] if tied[k]["p2c"] is not None else -1), -k)))
    r = cells[pick]
    edge = pick in (min(lams), max(lams))
    print(f"\nselected: λ = {pick:g}  (val {args.metric} {r['micro_f1']:.4f}, "
          f"M1 P2C {r['p2c'] if r['p2c'] is None else round(r['p2c'], 4)}, valid {r['valid']}; cell {r['dir']})")
    if len(tied) > 1:
        print(f"  {len(tied)} cells within {args.tie} of the best {args.metric}; " + ("the smaller λ wins (tie rule 'smaller', DT-004 L6)" if args.tie_rule == "smaller"
              else "broken by the M1-type P2C fraction-positive as pre-registered, then the smaller λ"))
    if edge:
        print("  ** WARNING: the winner sits on the EDGE of the swept range (not bracketed): the pre-registered boundary\n"
              "     rule is ONE step outward, once, disclosed; the pick is final only after that cell is read.")
    if len(cells) < 3:
        print(f"  ** INCOMPLETE: {len(cells)} of 3 grid cells present; no pick is final until the grid is complete.")
    if args.json:
        out = {"family": args.family, "seed": args.seed, "tie": args.tie, "metric": args.metric, "valid_floor": args.valid_floor,
               "n_val_notes": max(r["n"] for r in cells.values()),
               "cells": {f"{k:g}": v for k, v in cells.items()}, "pick": pick, "tied": [f"{k:g}" for k in tied],
               "below_floor": [f"{k:g}" for k in below], "incomplete_tiebreak": [f"{k:g}" for k in incomplete],
               "edge": edge, "complete": len(cells) >= 3 and not incomplete, "skipped": skipped}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tie", type=float, default=TIE_DEFAULT, help="micro-F1 tie band (measured noise)")
    ap.add_argument("--fp32", action="store_true",
                    help="read the fp32 single-lambda sweep (W1.2) instead of the bf16 grid; the lambda = 0.1 "
                         "cell comes from __mech_fp32__s<seed>_val, the swept ones from __mech_fp32_l<L>__s<seed>")
    ap.add_argument("--family", default="",
                    help="DT-003 A2 (matched selection): apply the same rule to one family's single-lambda sweep, "
                         "arm prefix e.g. mech or mech_randheads_pool0; swept cells are __<family>_l<L>__s<seed> (the "
                         "launcher's EVAL_ON=val evals, unsuffixed), the lambda = 0.1 cell may also be __<family>__s<seed>_val; "
                         "a dir whose metrics.json says split != val is skipped, so a test eval can never enter the selection")
    ap.add_argument("--json", default="", help="write the cells and the pick to this JSON (memo / pipeline input)")
    ap.add_argument("--student", default="Qwen3-4B", help="--family: only dirs of this student (the family regex alone would also match SmolLM3-3B__mech__s0)")
    ap.add_argument("--task", choices=tuple(METRIC_OF), default="icd", help="DT-004: the task fixes the primary metric key (icd micro_f1; musique answer_f1)")
    ap.add_argument("--metric", default="", help="override the metric key read from metrics.json (default: the task's)")
    ap.add_argument("--tie-rule", choices=("m1p2c", "smaller"), default="m1p2c", help="m1p2c: the DT-001 rule (M1 P2C, then the smaller λ); smaller: DT-004 L6 -- the smallest λ within the band")
    ap.add_argument("--valid-floor", type=float, default=None, help="--family: cells whose answer_valid_rate is below this are not eligible (DT-004 §5.4; fixed at the lock)")
    args = ap.parse_args()
    args.metric = args.metric or METRIC_OF[args.task]
    if args.task != "icd" and args.tie == TIE_DEFAULT:
        print(f"  ** NOTE: --tie {TIE_DEFAULT} is the CLINICAL run-to-run band; the {args.task} band must be measured on its own validation repeats and passed explicitly")
    root = Path(args.eval_dir)
    if args.family:
        return select_family(root, args)

    cells = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if args.fp32:
            mt = NAME_FP32.search(d.name)
            if not mt or int(mt.group(2)) != args.seed:
                continue
            if mt.group(1) is None and not mt.group(3):
                continue                    # the lambda = 0.1 TEST eval, not a val cell
            lam = float(mt.group(1)) if mt.group(1) is not None else 0.1
            key = (lam, lam)
        else:
            mt = NAME.search(d.name)
            if not mt or int(mt.group(3)) != args.seed:
                continue
            key = (float(mt.group(1)), float(mt.group(2)))
        r = load(d)
        if r:
            cells[key] = r
    if not cells:
        print(f"no lambda-grid evaluations under {root}")
        return 1

    l1s = sorted({a for a, _ in cells}); l2s = sorted({b for _, b in cells})
    print(f"lambda {'fp32 sweep (lambda_P1 = lambda_P2)' if args.fp32 else 'grid'}, {len(cells)} cells, "
          f"seed {args.seed}, evaluated on {max(r['n'] for r in cells.values())} val notes\n")
    if args.fp32:
        # one shared lambda: print a single row, then apply the same rule over the swept values
        if args.markdown:
            print("| λ | " + " | ".join(f"{a:g}" for a in l1s) + " |")
            print("|" + "|".join("---" for _ in range(len(l1s) + 1)) + "|")
        row = ["val micro-F1 / M1 P2C"]
        for a in l1s:
            r = cells[(a, a)]
            row.append(f"{r['micro_f1']:.3f}" + (f" / {r['p2c']:.3f}" if r["p2c"] is not None else ""))
        print(("| " + " | ".join(row) + " |") if args.markdown else "  ".join(x.ljust(14) for x in row))
        best_f1 = max(r["micro_f1"] for r in cells.values())
        tied = {k: r for k, r in cells.items() if best_f1 - r["micro_f1"] <= args.tie}
        pick = max(tied, key=lambda k: (tied[k]["p2c"] if tied[k]["p2c"] is not None else -1))
        r = cells[pick]
        print(f"\nselected: λ = {pick[0]:g}  (val micro-F1 {r['micro_f1']:.4f}, "
              f"M1 P2C {r['p2c'] if r['p2c'] is None else round(r['p2c'], 4)}, valid {r['valid']})")
        if len(tied) > 1:
            print(f"  {len(tied)} cells within {args.tie} of the best micro-F1; broken by M1 P2C as pre-registered")
        if pick[0] in (min(l1s), max(l1s)):
            print("  ** WARNING: the winner sits on the EDGE of the swept range (not bracketed).")
        return 0
    if args.markdown:
        print("| λ_P1 \\ λ_P2 | " + " | ".join(f"{b:g}" for b in l2s) + " |")
        print("|" + "|".join("---" for _ in range(len(l2s) + 1)) + "|")
    for a in l1s:
        row = [f"{a:g}"]
        for b in l2s:
            r = cells.get((a, b))
            row.append("—" if not r else f"{r['micro_f1']:.3f}" + (f" / {r['p2c']:.3f}" if r["p2c"] is not None else ""))
        print(("| " + " | ".join(row) + " |") if args.markdown else "  ".join(x.ljust(14) for x in row))
    print("\n(cell = val micro-F1 / M1 P2C frac-positive)")

    best_f1 = max(r["micro_f1"] for r in cells.values())
    TIE = args.tie
    tied = {k: r for k, r in cells.items() if best_f1 - r["micro_f1"] <= TIE}
    pick = max(tied, key=lambda k: (tied[k]["p2c"] if tied[k]["p2c"] is not None else -1))
    r = cells[pick]
    print(f"\nselected: λ_P1 = {pick[0]:g}, λ_P2 = {pick[1]:g}  "
          f"(val micro-F1 {r['micro_f1']:.4f}, M1 P2C {r['p2c'] if r['p2c'] is None else round(r['p2c'], 4)}"
          f", valid {r['valid']})")
    if len(tied) > 1:
        print(f"  {len(tied)} cells within {TIE} of the best micro-F1; broken by M1 P2C as pre-registered")
    if pick[0] in (min(l1s), max(l1s)) or pick[1] in (min(l2s), max(l2s)):
        print("  ** WARNING: the winner sits on the EDGE of the swept range. The useful region was\n"
              "     not bracketed, so this is the best of what was tried, not an optimum. Report it\n"
              "     as such, or extend the range and say that the range was extended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
