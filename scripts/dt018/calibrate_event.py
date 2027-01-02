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


def derive_runtime(source, runs, source_multipliers_sha256, node):
    if not node:
        raise ValueError("a source node is required")
    if source.get("format") != "dt018_event_calibration_verification_v1":
        raise ValueError("unexpected source verification format")
    if source.get("multipliers_sha256") != source_multipliers_sha256:
        raise ValueError("source multiplier hash differs")
    result = {"format": "dt018_event_multipliers_runtime_v1", "status": "pending_verification",
              "rule": "1 + same_node_full_auxiliary_over_unweighted_CoT / same_node_event_slope",
              "node": node, "source_multipliers_sha256": source_multipliers_sha256, "doses": {}}
    for dose in DOSES:
        source_block = source["doses"][dose]
        source_checks = source_block["checks"]
        if not source_checks["exact_multiplier"] or not all(value for key, value in source_checks.items()
                                                            if key != "initial_ratio_matches"):
            raise ValueError(f"invalid source event cell at {dose}")
        source_weight = source_block["multiplier"]
        source_ratio = source_block["verified_ratio"]
        if source_weight <= 1 or not math.isfinite(source_ratio) or source_ratio <= 0:
            raise ValueError(f"invalid source event slope at {dose}")
        slope = source_ratio / (source_weight - 1.0)
        reference = read_run(Path(runs), "full", dose)
        if not all(reference["checks"].values()):
            raise ValueError(f"full-arm reference checks failed at {dose}")
        initial = reference["initial"]
        target = (float(dose) * (initial["P1"] + initial["P2"])) / max(initial["ce"] + initial["kl"], 1e-12)
        weight = round(1.0 + target / slope, 6)
        result["doses"][dose] = {"target_ratio": target, "event_slope": slope, "multiplier": weight,
                                 "source_event_multiplier": source_weight, "source_event_ratio": source_ratio,
                                 "reference_checks": reference["checks"]}
    return result


def derive_fresh(runs, node):
    if not node:
        raise ValueError("a runtime node is required")
    runs = Path(runs)
    result = {"format": "dt018_event_multipliers_runtime_v1", "status": "pending_verification",
              "rule": "1 + same_worker_full_auxiliary_over_unweighted_CoT / same_worker_ratio_at_w2",
              "node": node, "doses": {}}
    for dose in DOSES:
        reference = read_run(runs, "full", dose)
        source = read_run(runs, "event_weight", dose, weight=2.0)
        if not all(reference["checks"].values()) or not all(source["checks"].values()):
            raise ValueError(f"same-worker reference checks failed at {dose}")
        source_run = runs / f"SmolLM3-3B__dt018_smoke_event_weight_l{dose}_w2__s0"
        config = json.loads((source_run / "config.json").read_text())
        if config["event_weight"] != 2.0:
            raise ValueError(f"source event multiplier differs at {dose}")
        initial = reference["initial"]
        source_initial = source["initial"]
        target = (float(dose) * (initial["P1"] + initial["P2"])) / max(initial["ce"] + initial["kl"], 1e-12)
        source_ratio = source_initial["ev_extra"] / max(source_initial["ce"] + source_initial["kl"], 1e-12)
        if not math.isfinite(source_ratio) or source_ratio <= 0:
            raise ValueError(f"invalid same-worker event slope at {dose}")
        weight = round(1.0 + target / source_ratio, 6)
        result["doses"][dose] = {"target_ratio": target, "event_slope": source_ratio, "multiplier": weight,
                                 "source_event_multiplier": 2.0, "source_event_ratio": source_ratio,
                                 "reference_checks": reference["checks"], "source_checks": source["checks"]}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    derive_parser = sub.add_parser("derive")
    derive_parser.add_argument("--smoke", required=True)
    derive_parser.add_argument("--out", required=True)
    fresh_parser = sub.add_parser("derive-fresh")
    fresh_parser.add_argument("--runs", required=True)
    fresh_parser.add_argument("--node", required=True)
    fresh_parser.add_argument("--out", required=True)
    runtime_parser = sub.add_parser("derive-runtime")
    runtime_parser.add_argument("--base-multipliers", required=True)
    runtime_parser.add_argument("--source-verification", required=True)
    runtime_parser.add_argument("--runs", required=True)
    runtime_parser.add_argument("--node", required=True)
    runtime_parser.add_argument("--out", required=True)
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
    elif args.cmd == "derive-fresh":
        result = derive_fresh(Path(args.runs), args.node)
    elif args.cmd == "derive-runtime":
        base_path = Path(args.base_multipliers)
        source_path = Path(args.source_verification)
        result = derive_runtime(json.loads(source_path.read_text()), Path(args.runs), sha256(base_path), args.node)
        result["source_verification_sha256"] = sha256(source_path)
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
