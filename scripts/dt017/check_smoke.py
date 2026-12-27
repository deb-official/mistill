#!/usr/bin/env python3
"""Validate the DT-017 one-note fold-local donor smoke without exposing note identifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .folds import patient_id
else:
    from folds import patient_id


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--seconds", type=float, default=None)
    args = ap.parse_args(argv)
    new_root, stored_root = Path(args.new), Path(args.stored)
    notes = sorted(p for p in new_root.iterdir() if (p / "pass_e.done").exists())
    if len(notes) != 1:
        raise SystemExit(f"expected one completed smoke note, found {len(notes)}")
    note = notes[0]
    new = [json.loads(line) for line in (note / "patch_e.jsonl").read_text().splitlines()]
    stored = [json.loads(line) for line in (stored_root / note.name / "patch2.jsonl").read_text().splitlines()]
    old_clean = {r["event"]: float(r["margin"]) for r in stored if r["config"] == "clean"}
    new_clean = {r["event"]: float(r["margin"]) for r in new if r["config"] == "clean"}
    if set(old_clean) != set(new_clean):
        raise SystemExit("clean event sets differ")
    delta = np.asarray([abs(new_clean[i] - old_clean[i]) for i in sorted(old_clean)])
    donor_records = [r for r in new if r["config"] == "corr"]
    disjoint = all(patient_id(r["donor"]) != patient_id(note.name) for r in donor_records)
    configs = sorted({r["config"] for r in new})
    required = {"nec_all_global", "nec_all_lmrandom_0", "nec_trace_global", "nec_res_global", "ki_global", "ki_lmrandom_0"}
    result = {
        "clean_records": len(delta), "clean_median_abs_difference": float(np.median(delta)),
        "clean_p90_abs_difference": float(np.percentile(delta, 90)), "tolerance": args.tolerance,
        "donor_records": len(donor_records), "donor_patient_disjoint": disjoint,
        "fresh_control_configs_present": sorted(required & set(configs)), "seconds": args.seconds,
        "note_identifiers_included": False,
    }
    result["pass"] = bool(result["clean_median_abs_difference"] <= args.tolerance and disjoint and required <= set(configs))
    result["status"] = "PASS" if result["pass"] else "FAIL"
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
