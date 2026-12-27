#!/usr/bin/env python3
"""Build DT-017 patient folds, fold-local donor maps, and privacy-safe fold summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def patient_id(example_id: str) -> str:
    match = re.match(r"(mimic_\d+)", example_id)
    return match.group(1) if match else example_id


def assignments(rows: list[dict], seed: int) -> dict[str, str]:
    patients = sorted({patient_id(row["example_id"]) for row in rows})
    perm = np.random.default_rng(seed).permutation(patients)
    fold = {patient: ("A" if i < len(patients) // 2 else "B") for i, patient in enumerate(perm)}
    return {row["example_id"]: fold[patient_id(row["example_id"])] for row in rows}


def donor_for(rows: list[dict], target_index: int, kind: str | None, events: dict[str, set[str]]) -> dict:
    target = rows[target_index]
    for offset in range(1, len(rows) + 1):
        donor = rows[(target_index + offset) % len(rows)]
        if patient_id(donor["example_id"]) == patient_id(target["example_id"]):
            continue
        if kind is not None and kind not in events.get(donor["example_id"], set()):
            continue
        return donor
    raise ValueError(f"no eligible donor for {kind or 'any'} at index {target_index}")


def link_if_absent(source: Path, target: Path) -> None:
    if not target.exists() and not target.is_symlink():
        target.symlink_to(source)


def build(data: Path, stored: Path, out: Path, seed: int):
    rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines() if line.strip()]
    fold = assignments(rows, seed)
    events = {}
    for row in rows:
        example = row["example_id"]
        path = stored / example / "events.jsonl"
        events[example] = {json.loads(line)["kind"] for line in path.read_text().splitlines() if line.strip()}
    internal = out / "internal"
    internal.mkdir(parents=True, exist_ok=True)
    (internal / "assignments.json").write_text(json.dumps(fold, indent=1, sort_keys=True) + "\n")
    donor_primary, donor_same = {}, {kind: {} for kind in ("P1", "P2", "P2C")}
    for name in ("A", "B"):
        subset = [row for row in rows if fold[row["example_id"]] == name]
        for i, row in enumerate(subset):
            example = row["example_id"]
            donor_primary[example] = donor_for(subset, i, None, events)["example_id"]
            for kind in donor_same:
                donor_same[kind][example] = donor_for(subset, i, kind, events)["example_id"]
        data_out = out / "data" / f"fold{name}"
        data_out.mkdir(parents=True, exist_ok=True)
        for source in data.iterdir():
            if source.name != "manifest.jsonl" and (source.is_file() or source.is_symlink()):
                link_if_absent(source, data_out / source.name)
        (data_out / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in subset))
        for row in subset:
            example = row["example_id"]
            link_if_absent(data / example, data_out / example)
    (internal / "donor_primary.json").write_text(json.dumps(donor_primary, indent=1, sort_keys=True) + "\n")
    (internal / "donor_same_kind.json").write_text(json.dumps(donor_same, indent=1, sort_keys=True) + "\n")
    canonical = json.dumps(fold, sort_keys=True).encode()
    public = {
        "seed": seed, "patients": len({patient_id(row["example_id"]) for row in rows}), "traces": len(rows),
        "folds": {
            name: {
                "patients": len({patient_id(row["example_id"]) for row in rows if fold[row["example_id"]] == name}),
                "traces": sum(fold[row["example_id"]] == name for row in rows),
            } for name in ("A", "B")
        },
        "donor_assignments": len(donor_primary), "same_kind_assignments": {kind: len(v) for kind, v in donor_same.items()},
        "assignment_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    (out / "public_folds.json").write_text(json.dumps(public, indent=1) + "\n")
    return public


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    public = build(Path(args.data), Path(args.stored), Path(args.out), args.seed)
    print(json.dumps(public, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
