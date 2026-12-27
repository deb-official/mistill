#!/usr/bin/env python3
"""Emit the 12 new DT-016 B1 cells or one tab-separated launch row."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

STUDENT = "SmolLM3-3B"


def cells():
    out = []
    for seed in range(3):
        cot = f"{STUDENT}__vanilla_bf16__s{seed}"
        mistill = f"{STUDENT}__mech__s{seed}"
        rankings = {
            "base": f"HD-S-{STUDENT}/head_sets_contrast.json",
            "cot": f"HD-S-{cot}/head_sets_contrast.json",
            "mistill": f"HD-S-{mistill}/head_sets_contrast.json",
        }
        for checkpoint, rank in ((mistill, "base"), (mistill, "cot"), (cot, "base"), (cot, "mistill")):
            model_root = "dt012_boxB" if checkpoint == cot and seed in (1, 2) else "shared"
            out.append({
                "index": len(out), "seed": seed, "checkpoint": checkpoint, "ranking": rank,
                "model": f"DT-001/runs/{checkpoint}/final", "model_root": model_root,
                "sets": rankings[rank], "output": f"M6X-{checkpoint}__rank-{rank}",
            })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    emit = sub.add_parser("emit")
    emit.add_argument("--out", required=True)
    cell = sub.add_parser("cell")
    cell.add_argument("--manifest", required=True)
    cell.add_argument("--index", type=int, required=True)
    args = ap.parse_args(argv)
    if args.command == "emit":
        payload = {"student": STUDENT, "kind": "P2C", "k": 40, "new_cells": cells(),
                   "diagonal_reuse": [
                       f"M6-{STUDENT}__mech__s{seed}" for seed in range(3)
                   ] + [f"M6-{STUDENT}__vanilla_bf16__s{seed}" for seed in range(3)]}
        Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {args.out}: 12 new cells, 6 diagonal cells to reuse")
        return 0
    rows = json.loads(Path(args.manifest).read_text())["new_cells"]
    if not 0 <= args.index < len(rows):
        raise SystemExit(f"index {args.index} outside 0..{len(rows) - 1}")
    row = rows[args.index]
    print("\t".join((row["output"], row["model"], row["sets"], row["model_root"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
