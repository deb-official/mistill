#!/usr/bin/env python3
"""Derive and verify DT-018 event multipliers using only aggregate training losses."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/dt018"))
from check_smoke import read_run  # noqa: E402

DOSES = ("0.01", "0.03")
WEIGHTS = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def weight_label(weight):
    return format(weight, ".12g")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive(smoke):
    if not smoke.get("PASS"):
        raise ValueError("training smoke did not pass")
    weights = {}
    blocks = {}
    for dose in DOSES:
        selection = smoke["doses"][dose]["multiplier_selection"]
        ratios = selection["candidate_ratios"]
        base = ratios["2.0"]
        for weight in WEIGHTS:
            expected = (weight - 1.0) * base
            if not math.isclose(ratios[str(float(weight))], expected, rel_tol=1e-5, abs_tol=1e-10):
                raise ValueError(f"candidate ratios are not linear at {dose}, weight {weight}")
        target = selection["target_ratio"]
        weights[dose] = round(1.0 + target / base, 6)
        blocks[dose] = {"target_ratio": target, "ratio_at_w2": base, "multiplier": weights[dose]}
    return {"format": "dt018_event_multipliers_v1", "status": "pending_verification",
            "rule": "1 + full_auxiliary_over_unweighted_CoT / event_extra_over_unweighted_CoT_at_w2",
            "doses": blocks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    derive_parser = sub.add_parser("derive")
    derive_parser.add_argument("--smoke", required=True)
    derive_parser.add_argument("--out", required=True)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--multipliers", required=True)
    verify_parser.add_argument("--runs", required=True)
    verify_parser.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"result exists: {out}")
    if args.cmd == "derive":
        smoke_path = Path(args.smoke)
        result = derive(json.loads(smoke_path.read_text()))
        result["source_training_smoke_sha256"] = sha256(smoke_path)
    else:
        multiplier_path = Path(args.multipliers)
        multipliers = json.loads(multiplier_path.read_text())
        result = {"format": "dt018_event_calibration_verification_v1", "status": "verified",
                  "multipliers_sha256": sha256(multiplier_path), "relative_tolerance": 1e-5,
                  "absolute_tolerance": 1e-8, "doses": {}, "PASS": True}
        for dose in DOSES:
            block = multipliers["doses"][dose]
            weight = block["multiplier"]
            name = f"SmolLM3-3B__dt018_smoke_event_weight_l{dose}_w{weight_label(weight)}__s0"
            run = Path(args.runs) / name
            row = read_run(Path(args.runs), "event_weight", dose, weight=weight)
            initial = row["initial"]
            ratio = initial["ev_extra"] / max(initial["ce"] + initial["kl"], 1e-12)
            config = json.loads((run / "config.json").read_text())
            checks = dict(row["checks"])
            checks.update(exact_multiplier=config["event_weight"] == weight,
                          initial_ratio_matches=math.isclose(ratio, block["target_ratio"],
                                                             rel_tol=result["relative_tolerance"],
                                                             abs_tol=result["absolute_tolerance"]))
            result["doses"][dose] = {"multiplier": weight, "target_ratio": block["target_ratio"],
                                     "verified_ratio": ratio, "seconds": row["seconds"], "peak_gib": row["peak_gib"],
                                     "checks": checks, "PASS": all(checks.values())}
            result["PASS"] = result["PASS"] and result["doses"][dose]["PASS"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps(result))
    return 0 if result.get("PASS", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
