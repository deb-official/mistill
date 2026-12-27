#!/usr/bin/env python3
"""Aggregate DT-018 training-smoke checks and initial-loss multiplier selection."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mistill.aattn import CANDIDATES, choose_multiplier  # noqa: E402


def read_run(root, arm, dose, seed=0, weight=0):
    run = root / f"SmolLM3-3B__dt018_smoke_{arm}_l{dose}_w{format(weight, '.12g')}__s{seed}"
    config = json.loads((run / "config.json").read_text())
    precision = json.loads((run / "precision.json").read_text())
    done = json.loads((run / "done").read_text())
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    row = next(row for row in metrics if row.get("step") == 1)
    checks = {"one_optimizer_step": done["steps"] == 1, "eight_training_notes": config["n_examples"] == 8,
              "fp32_master": config["bf16_params"] is False and precision["master_weights"] == "torch.float32",
              "fp32_optimizer": bool(precision["optimizer_state_dtypes"]) and set(precision["optimizer_state_dtypes"]) == {"torch.float32"},
              "bf16_inference_checkpoint": precision["inference_checkpoint"] == "bfloat16",
              "corrected_target_key": config["target_key"] == "nearmiss",
              "finite_losses": all(math.isfinite(row.get(key, 0.0)) for key in ("loss", "ce", "kl", "P1", "P2", "ev_extra"))}
    if arm == "aattn":
        checks.update(no_causal_head_sets=not config["student_head_sets"] and not config["student_locus_sets"],
                      attention_only=config["terms"] == "attn" and config["heads"] == "attn_mass",
                      patch_free_pool_source=config["pool_source"].startswith("attention_mass:"))
    if arm == "event_weight":
        coverage = precision["event_weight_coverage"]
        checks.update(event_loss_active=row["ev_extra"] > 0,
                      event_alignment_active=coverage["weighted_positions"] > 0 and coverage["shared_rows"] > 0,
                      all_notes_aligned=coverage["notes"] == 8)
    else:
        checks["attention_loss_active"] = row["P1_attn"] > 0 and row["P2_attn"] > 0
    if arm == "full":
        checks["interaction_loss_active"] = row["P1_inter"] > 0 and row["P2_inter"] > 0
    return {"checks": checks, "seconds": done["seconds"], "peak_gib": row["peak_gib"],
            "initial": {key: row.get(key, 0.0) for key in ("loss", "ce", "kl", "P1", "P2", "ev_extra")}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    result = {"format": "dt018_training_smoke_v1", "doses": {}, "PASS": True}
    for dose in ("0.01", "0.03"):
        block = {"arms": {}}
        for arm in ("full", "attn_only", "aattn"):
            block["arms"][arm] = read_run(runs, arm, dose)
        candidates = {}
        for weight in CANDIDATES:
            label = f"{weight:g}"
            block["arms"][f"event_weight_{label}"] = read_run(runs, "event_weight", dose, weight=weight)
            initial = block["arms"][f"event_weight_{label}"]["initial"]
            candidates[weight] = initial["ev_extra"] / max(initial["ce"] + initial["kl"], 1e-12)
        initial = block["arms"]["full"]["initial"]
        target = (float(dose) * (initial["P1"] + initial["P2"])) / max(initial["ce"] + initial["kl"], 1e-12)
        selected = choose_multiplier(candidates, target)
        block["multiplier_selection"] = {"rule": "closest initial extra-CoT-loss / unweighted-CoT-loss ratio to full MISTILL auxiliary / CoT ratio; ties by smaller multiplier",
                                         "target_ratio": target, "candidate_ratios": candidates, "selected": selected}
        block["PASS"] = all(item["checks"] and all(item["checks"].values()) for item in block["arms"].values())
        result["doses"][dose] = block
        result["PASS"] = result["PASS"] and block["PASS"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"PASS": result["PASS"], "selected": {dose: block["multiplier_selection"]["selected"] for dose, block in result["doses"].items()},
                      "seconds": {dose: {arm: row["seconds"] for arm, row in block["arms"].items()} for dose, block in result["doses"].items()}}, indent=1))
    return 0 if result["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
