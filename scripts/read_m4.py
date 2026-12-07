"""M4 causal recovery across arms (DT-000 §0.3), as the paper-facing table.

Reads artifacts/M4-<student>__<arm>/faithfulness2.json -- HD-001's pass-2 readout run on each
arm with THAT ARM'S OWN global head sets, on the held-out test notes -- and prints the
comparison. Teacher reference is HD-002's own faithfulness2.json, so students are read against
the mechanism measured where the targets came from.

Reported per phase: knock-in recovery at the k=8 and k=40 operating points for the global set,
with the random-set value beside it as the control that makes the number interpretable (a
recovery of 0.9 means nothing if random also recovers 0.9). Necessity is reported at k=40.

  python scripts/read_m4.py --artifacts artifacts [--teacher artifacts/HD-002] [--markdown]
"""
from __future__ import annotations

import argparse, json
from pathlib import Path


def load(p: Path):
    f = p / "faithfulness2.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    n = max((j[k].get("n_notes", 0) for k in ("P1", "P2", "P2C") if k in j), default=0)
    return (j, n) if n else None          # a zero-note readout is not a result


def cell(j, phase, kind, k, variant):
    try:
        return j[phase][kind][str(k)][variant]
    except (KeyError, TypeError):
        return None


def fmt(v, dec=3):
    return "—" if v is None else f"{v:.{dec}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--teacher", default="", help="HD-002 dir, for the teacher reference row")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--order", default="")
    ap.add_argument("--prefix", default="M4-", help="artifacts/<prefix><arm>/faithfulness2.json; DT-000's 20-note cells are M4-, DT-001 §6's 150-note cells are M6-")
    ap.add_argument("--only", action="store_true", help="print only the --order arms (then the teacher row), not every other cell found -- so one table's command reproduces exactly that table once more cells exist (the §7 cells share the M6- prefix)")
    args = ap.parse_args()

    root = Path(args.artifacts)
    rows = {}
    if args.teacher:
        t = load(Path(args.teacher))
        if t:
            rows["teacher (HD-002, val)"] = t
    for d in sorted(root.glob(f"{args.prefix}*")):
        r = load(d)
        if r:
            rows[d.name[len(args.prefix):]] = r
        elif (d / "faithfulness2.json").exists():
            print(f"# skipped {d.name}: readout reports 0 notes")

    if not rows:
        print("no M4 results yet")
        return 0

    order = args.order.split(",")
    names = [n for n in order if n in rows]
    if args.only:
        names += [n for n in rows if n.startswith("teacher (") and n not in order]
    else:
        names += [n for n in rows if n not in order]
    hdr = ("| arm | notes | P1 ki@8 | P1 ki@40 | P1 ki@40 rand | P1 nec@40 | "
           "P2C ki@40 | P2C ki@40 rand | P2 ki@40 |")
    print("\n**M4 causal recovery** — knock-in into a donor context at each arm's own global "
          "top-k, held-out test notes; `rand` is the random-set control.\n")
    print(hdr)
    print("|---" * 9 + "|")
    for n in names:
        j, cnt = rows[n]
        print(f"| {n} | {cnt} | "
              f"{fmt(cell(j,'P1','knockin',8,'global'))} | {fmt(cell(j,'P1','knockin',40,'global'))} | "
              f"{fmt(cell(j,'P1','knockin',40,'random'))} | {fmt(cell(j,'P1','necessity',40,'global'))} | "
              f"{fmt(cell(j,'P2C','knockin',40,'global'))} | {fmt(cell(j,'P2C','knockin',40,'random'))} | "
              f"{fmt(cell(j,'P2','knockin',40,'global'))} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
