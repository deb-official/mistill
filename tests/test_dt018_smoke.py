import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/dt018"))
from mistill.aattn import CANDIDATES, choose_multiplier  # noqa: E402
from calibrate_event import derive, derive_fresh, derive_runtime, main as calibrate_main, weight_label  # noqa: E402
from check_smoke import main  # noqa: E402
from recover_smoke_runs import recover  # noqa: E402


def make_run(root, arm, dose, weight, ratio):
    run = root / f"SmolLM3-3B__dt018_smoke_{arm}_l{dose}_w{weight_label(weight)}__s0"
    run.mkdir(parents=True)
    config = {"n_examples": 8, "bf16_params": False, "target_key": "nearmiss", "student_head_sets": "causal",
              "student_locus_sets": "", "terms": "attn,inter" if arm == "full" else "attn",
              "heads": "attn_mass" if arm == "aattn" else "hd", "pool_source": "attention_mass:pool"}
    if arm == "aattn":
        config["student_head_sets"] = ""
    if arm == "event_weight":
        config.update(terms="attn,write,inter", arm="vanilla", event_weight=weight)
    (run / "config.json").write_text(json.dumps(config))
    coverage = {"notes": 8, "weighted_positions": 7, "shared_rows": 10}
    precision = {"master_weights": "torch.float32", "optimizer_state_dtypes": ["torch.float32"],
                 "inference_checkpoint": "bfloat16", "event_weight_coverage": coverage}
    (run / "precision.json").write_text(json.dumps(precision))
    (run / "done").write_text(json.dumps({"steps": 1, "seconds": 12.5}))
    row = {"step": 1, "loss": 2.0, "ce": 1.0, "kl": 0.5, "P1": 0.5, "P2": 0.3, "P1_attn": 0.2, "P2_attn": 0.1,
           "P1_inter": 0.3, "P2_inter": 0.2, "ev_extra": ratio * 1.5 if arm == "event_weight" else 0.0,
           "peak_gib": 40.0}
    (run / "metrics.jsonl").write_text(json.dumps(row) + "\n")


def test_cell_smoke_names_precede_internal_arm_mapping(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts/dt018").mkdir(parents=True)
    (repo / "slurm").mkdir()
    (repo / "scripts/dt018/cell.sh").write_bytes((ROOT / "scripts/dt018/cell.sh").read_bytes())
    (repo / "slurm/dt_train_body.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        "python -c 'import json, os; print(json.dumps({k: os.environ[k] for k in "
        "(\"RUN_NAME\", \"ARM\", \"EXTRA_ARGS\", \"MECH_TARGETS\")}))' >> \"$MISTILL_DURABLE/calls.jsonl\"\n")
    env = {**os.environ, "MISTILL_DURABLE": str(tmp_path), "MISTILL_ROOT": str(tmp_path),
           "SMOKE": "1", "SEED": "0", "LAMBDA": "0.01",
           "AATTN_TARGETS": str(tmp_path / "targets"), "AATTN_POOL": str(tmp_path / "pools.json")}
    env.pop("DT018_LOCK", None)
    for arm in ("full", "attn_only", "aattn"):
        completed = subprocess.run(["bash", str(repo / "scripts/dt018/cell.sh")], env={**env, "ARM": arm},
                                   capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [call["RUN_NAME"] for call in calls] == [
        f"SmolLM3-3B__dt018_smoke_{arm}_l0.01_w0__s0" for arm in ("full", "attn_only", "aattn")]
    assert [call["EXTRA_ARGS"].split("--terms ")[1].split()[0] for call in calls] == ["attn,inter", "attn", "attn"]
    assert calls[2]["MECH_TARGETS"] == str(tmp_path / "targets")
    completed = subprocess.run(["bash", str(repo / "scripts/dt018/cell.sh")],
                               env={**env, "ARM": "aattn", "SMOKE_RUN_NAME": "longest-smoke", "ONLY": "synthetic"},
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    last = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert last["RUN_NAME"] == "longest-smoke" and last["EXTRA_ARGS"].endswith("--only synthetic")
    completed = subprocess.run(["bash", str(repo / "scripts/dt018/cell.sh")],
                               env={**env, "ARM": "event_weight", "EVENT_WEIGHT": "1.5"},
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    last = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert last["RUN_NAME"] == "SmolLM3-3B__dt018_smoke_event_weight_l0.01_w1.5__s0"
    assert last["ARM"] == "vanilla" and "--event-weight 1.5" in last["EXTRA_ARGS"]


def test_smoke_run_recovery_is_idempotent(tmp_path):
    for dose in ("0.01", "0.03"):
        specifications = [("mech", 0.0)] + [("vanilla", weight) for weight in (1.5, 2, 3, 4, 6, 8)]
        for internal_arm, weight in specifications:
            run = tmp_path / f"SmolLM3-3B__dt018_smoke_{internal_arm}_l{dose}_w{weight:g}__s0"
            run.mkdir()
            config = {"n_examples": 8, "target_key": "nearmiss", "arm": internal_arm, "event_weight": weight}
            if internal_arm == "mech":
                config["terms"] = "attn,inter"
            (run / "config.json").write_text(json.dumps(config))
            (run / "done").write_text(json.dumps({"steps": 1}))
    assert recover(tmp_path) == {"renamed": 14, "preserved": 0, "runs_checked": 14}
    assert recover(tmp_path) == {"renamed": 0, "preserved": 14, "runs_checked": 14}
    assert (tmp_path / "SmolLM3-3B__dt018_smoke_full_l0.01_w0__s0").is_dir()
    assert (tmp_path / "SmolLM3-3B__dt018_smoke_event_weight_l0.03_w8__s0").is_dir()


def test_exact_event_calibration_derivation_and_verification(tmp_path):
    base = 0.0019681267352795314
    targets = {"0.01": 0.0348510641716774, "0.03": 0.10455182698582298}
    smoke = {"PASS": True, "doses": {}}
    for dose, target in targets.items():
        smoke["doses"][dose] = {"multiplier_selection": {
            "target_ratio": target,
            "candidate_ratios": {str(float(weight)): (weight - 1) * base for weight in (1.5, 2, 3, 4, 6, 8)}}}
    multipliers = derive(smoke)
    assert weight_label(multipliers["doses"]["0.01"]["multiplier"]) == "18.707734"
    assert weight_label(multipliers["doses"]["0.03"]["multiplier"]) == "54.122507"
    multiplier_path = tmp_path / "multipliers.json"
    multiplier_path.write_text(json.dumps(multipliers))
    runs = tmp_path / "runs"
    for dose, target in targets.items():
        weight = multipliers["doses"][dose]["multiplier"]
        make_run(runs, "event_weight", dose, weight, target)
    out = tmp_path / "verified.json"
    assert calibrate_main(["verify", "--multipliers", str(multiplier_path), "--runs", str(runs), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["PASS"]
    assert all(block["checks"]["initial_ratio_matches"] for block in result["doses"].values())
    smoke["doses"]["0.01"]["multiplier_selection"]["candidate_ratios"]["8.0"] = 1.0
    with pytest.raises(ValueError, match="linear"):
        derive(smoke)


def test_runtime_calibration_uses_reference_and_checked_source_slope(tmp_path):
    runs = tmp_path / "runs"
    source = {"format": "dt018_event_calibration_verification_v1", "multipliers_sha256": "base", "doses": {}}
    for dose in ("0.01", "0.03"):
        make_run(runs, "full", dose, 0, 0)
        source["doses"][dose] = {"multiplier": 11.0, "verified_ratio": 0.02,
                                 "checks": {"exact_multiplier": True, "finite_losses": True,
                                            "initial_ratio_matches": False}}
    result = derive_runtime(source, runs, "base", "a0001")
    for dose, block in result["doses"].items():
        target = float(dose) * 0.8 / 1.5
        assert block["target_ratio"] == target
        assert block["event_slope"] == 0.002
        assert block["multiplier"] == round(1 + target / 0.002, 6)
        assert all(block["reference_checks"].values())
    with pytest.raises(ValueError, match="hash"):
        derive_runtime(source, runs, "different", "a0001")
    source["doses"]["0.01"]["checks"]["finite_losses"] = False
    with pytest.raises(ValueError, match="source event cell"):
        derive_runtime(source, runs, "base", "a0001")


def test_fresh_worker_calibration_uses_two_checked_references(tmp_path):
    runs = tmp_path / "runs"
    for dose in ("0.01", "0.03"):
        make_run(runs, "full", dose, 0, 0)
        make_run(runs, "event_weight", dose, 2, 0.002)
    result = derive_fresh(runs, "lambda-worker")
    for dose, block in result["doses"].items():
        target = float(dose) * 0.8 / 1.5
        assert block["target_ratio"] == target
        assert block["event_slope"] == 0.002
        assert block["multiplier"] == round(1 + target / 0.002, 6)
        assert all(block["reference_checks"].values())
        assert all(block["source_checks"].values())
    with pytest.raises(ValueError, match="node"):
        derive_fresh(runs, "")


def test_smoke_selector_and_precision(tmp_path):
    runs = tmp_path / "runs"
    expected = {}
    for dose in ("0.01", "0.03"):
        for arm in ("full", "attn_only", "aattn"):
            make_run(runs, arm, dose, 0, 0)
        ratios = {weight: (weight - 2.0) ** 2 + 0.1 for weight in CANDIDATES}
        for weight, ratio in ratios.items():
            make_run(runs, "event_weight", dose, weight, ratio)
        target = float(dose) * 0.8 / 1.5
        expected[dose] = choose_multiplier(ratios, target)
    out = tmp_path / "smoke.json"
    assert main(["--runs", str(runs), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["PASS"]
    assert {dose: block["multiplier_selection"]["selected"] for dose, block in result["doses"].items()} == expected
    assert result["doses"]["0.01"]["arms"]["full"]["peak_gib"] == 40.0


def test_smoke_rejects_causal_aattn_or_missing_event_loss(tmp_path):
    runs = tmp_path / "runs"
    for dose in ("0.01", "0.03"):
        for arm in ("full", "attn_only", "aattn"):
            make_run(runs, arm, dose, 0, 0)
        for weight in CANDIDATES:
            make_run(runs, "event_weight", dose, weight, 0.0)
    run = runs / "SmolLM3-3B__dt018_smoke_aattn_l0.01_w0__s0"
    cfg = json.loads((run / "config.json").read_text())
    cfg["student_head_sets"] = "causal.json"
    (run / "config.json").write_text(json.dumps(cfg))
    assert main(["--runs", str(runs), "--out", str(tmp_path / "smoke.json")]) == 1
    result = json.loads((tmp_path / "smoke.json").read_text())
    assert not result["PASS"]
    assert not result["doses"]["0.01"]["arms"]["aattn"]["checks"]["no_causal_head_sets"]
    assert not result["doses"]["0.01"]["arms"]["event_weight_1.5"]["checks"]["event_loss_active"]
