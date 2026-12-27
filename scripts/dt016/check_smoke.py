#!/usr/bin/env python3
"""Compare DT-016 full and restricted knock-in smoke outputs without exposing note identifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def records(root: Path):
    notes = sorted(p for p in root.iterdir() if (p / "pass2.done").exists())
    if len(notes) != 1:
        raise SystemExit(f"expected exactly one completed note under {root}, found {len(notes)}")
    out = {}
    for line in (notes[0] / "patch2.jsonl").read_text().splitlines():
        row = json.loads(line)
        k = row.get("k")
        config = row["config"]
        if (k is None and config in ("clean", "corr", "all")) or (k == 40 and config == "ki_global"):
            out[(row["event"], k, config)] = float(row["margin"])
    return notes[0].name, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--cross", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-5)
    ap.add_argument("--full-seconds", type=float, default=None)
    ap.add_argument("--cross-seconds", type=float, default=None)
    args = ap.parse_args(argv)
    full_name, full = records(Path(args.full))
    cross_name, cross = records(Path(args.cross))
    if full_name != cross_name:
        raise SystemExit("full and restricted smokes selected different notes")
    if set(full) != set(cross):
        raise SystemExit(f"shared-record keys differ: full {len(full)}, restricted {len(cross)}")
    restricted_rows = [
        json.loads(line)
        for note in Path(args.cross).iterdir() if (note / "pass2.done").exists()
        for line in (note / "patch2.jsonl").read_text().splitlines()
    ]
    forbidden = [r for r in restricted_rows if r["config"].startswith("nec_") or r["config"] in ("ki_random", "ki_bottom", "ki_local")]
    if forbidden:
        raise SystemExit(f"restricted output contains {len(forbidden)} forbidden records")
    delta = np.asarray([abs(full[key] - cross[key]) for key in sorted(full, key=lambda x: (x[0], x[1] if x[1] is not None else -1, x[2]))])
    result = {
        "records": len(delta), "max_abs_difference": float(delta.max()) if len(delta) else None,
        "median_abs_difference": float(np.median(delta)) if len(delta) else None,
        "tolerance": args.tolerance, "full_seconds": args.full_seconds, "cross_seconds": args.cross_seconds,
        "note_identifiers_included": False,
    }
    result["pass"] = bool(len(delta) and result["max_abs_difference"] <= args.tolerance)
    result["status"] = "PASS" if result["pass"] else "FAIL"
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"{result['status']}: {len(delta)} shared records; max |delta| {result['max_abs_difference']:.3g}; "
          f"median |delta| {result['median_abs_difference']:.3g}; tolerance {args.tolerance:.3g}")
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
