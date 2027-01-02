#!/usr/bin/env python3
"""Shared DT-018 Stage B frozen configuration, inventory, budget, and lock helpers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOSE = "0.01"
SEEDS = (0, 1, 2)
ARMS = ("full", "aattn", "attn_only", "event_weight", "cot")
N_CANDIDATES = 180
N_NOTES = 150
EVENT_MULTIPLIER = 18.600793
SIMPLE_ICD_WHEEL = "simple_icd_10_cm-1.5.0-py3-none-any.whl"
SIMPLE_ICD_WHEEL_SHA256 = "6d461d71dc26aedc530ae65f02cfb578a154e49507c32e8241e75f701d4b7e42"
STAGE_A_SHA256 = "cd01ee40e8f1d2fb46ff744273c7c45e6132c192839a77d7e28e4cad2e5868a0"
STAGE_A_GPU_HOURS = 261.085054
LAMBDA_GPU_HOURS = 147.588110
LAMBDA_COST_USD = 559.35
CAPS = {"combined_gpu_hours": 480.0, "lambda_gpu_hours": 250.0, "lambda_cost_usd": 947.50}
ALLOCATION_GPU_HOURS = 101.0
PLANNING_BOUND_GPU_HOURS = 116.15
STUDENT = "SmolLM3-3B"
NEW_CODE = (
    "scripts/build_dt_corpus.py",
    "scripts/build_mimic_shortlist_set.py",
    "scripts/build_mimic_trace_set_v2.py",
    "scripts/dt018/build_stage_b_cohort.py",
    "scripts/dt018/read_stage_b.py",
    "scripts/dt018/stage_b.py",
    "scripts/dt018/stage_b_cell.py",
    "scripts/dt018/stage_b_cell.sbatch",
    "scripts/dt018/stage_b_prepare_cohort.sbatch",
    "scripts/dt018/stage_b_finalize.sbatch",
    "scripts/dt018/stage_b_submit.py",
    "scripts/dt018/stage_b_teacher.sbatch",
    "scripts/dt018/stage_b_test.sbatch",
    "tests/test_dt018_stage_b.py",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, value, *, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"immutable output exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def run_name(arm: str, seed: int) -> str:
    name = f"dt018_{arm}_fp32_l{DOSE}" if arm != "cot" else "vanilla"
    return f"{STUDENT}__{name}__s{seed}"


def checkpoint(artifacts: Path, name: str) -> Path:
    for root in ("DT-001", "DT-000"):
        final = artifacts / root / "runs" / name / "final"
        if (final / "config.json").is_file():
            return final
    raise FileNotFoundError(f"frozen checkpoint missing: {name}")


def cell_spec(artifacts: Path, arm: str, seed: int) -> dict:
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Stage B cell is outside the frozen λ=0.01 grid")
    name = run_name(arm, seed)
    return {
        "arm": arm,
        "seed": seed,
        "lambda": float(DOSE),
        "run_name": name,
        "checkpoint": str(checkpoint(artifacts, name)),
        "training_config": str(checkpoint(artifacts, name).parent / "config.json"),
        "rankings": str(artifacts / f"HD-S-{name}" / "head_sets_contrast.json"),
    }


def planned_cells(artifacts: Path) -> list[dict]:
    return [cell_spec(artifacts, arm, seed) for arm in ARMS for seed in SEEDS]


def checkpoint_files(final: Path) -> list[Path]:
    files = sorted(p for p in final.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"empty frozen checkpoint: {final}")
    return files


def ranking_summary(path: Path) -> dict:
    rankings = read_json(path)
    counts = {}
    for kind in ("P1", "P2", "P2C"):
        ranking = rankings.get(kind, {}).get("ranking_contrast", [])
        if len(ranking) < 40:
            raise ValueError(f"frozen ranking lacks top-40 coverage for {kind}")
        counts[kind] = len(ranking)
    return {"sha256": sha256(path), "ranking_lengths": counts}


def verify_arm_configuration(arm: str, config: dict) -> None:
    required = {"n_examples": 493, "epochs": 2, "global_batch": 8, "kl_mode": "uld", "bf16_params": False}
    if any(config.get(key) != value for key, value in required.items()):
        raise ValueError("frozen checkpoint shared configuration mismatch")
    if arm == "cot":
        return
    if config.get("target_key") != "nearmiss":
        raise ValueError("frozen checkpoint target-key mismatch")
    if arm == "event_weight":
        if (float(config.get("event_weight", -1)) != EVENT_MULTIPLIER
                or config.get("event_mode") != "token"):
            raise ValueError("frozen event-weight configuration mismatch")
        return
    if float(config.get("lambda_p1", -1)) != float(DOSE) or float(config.get("lambda_p2", -1)) != float(DOSE):
        raise ValueError("frozen checkpoint dose mismatch")
    terms = {"full": "attn,inter", "aattn": "attn", "attn_only": "attn"}[arm]
    if config.get("terms") != terms:
        raise ValueError("frozen checkpoint arm terms mismatch")
    if arm == "aattn" and config.get("heads") != "attn_mass":
        raise ValueError("frozen A-attn head-selection configuration mismatch")


def dependency_wheel(tree: Path) -> Path:
    return tree.joinpath("envs").resolve().parent / "envs" / SIMPLE_ICD_WHEEL


def build_frozen_inventory(tree: Path, repo: Path = ROOT) -> dict:
    tree = Path(tree)
    artifacts = tree / "artifacts"
    stage_a_path = repo / "results/DT-018_STAGE_A.json"
    if sha256(stage_a_path) != STAGE_A_SHA256:
        raise ValueError("Stage A aggregate hash differs from the authorized selection")
    stage_a = read_json(stage_a_path)
    if stage_a.get("stage_b", {}).get("selected_dose") != float(DOSE):
        raise ValueError("Stage A selection is not λ=0.01")
    preparation = read_json(repo / "results/DT-018_PREPARE_FULL.json")
    calibration = read_json(repo / "results/DT-018_EVENT_CALIBRATION_A5_VERIFIED.json")
    multipliers = read_json(repo / "results/DT-018_EVENT_MULTIPLIERS_A5.json")
    if not preparation.get("PASS") or not calibration.get("PASS"):
        raise ValueError("frozen Stage A preparation/calibration did not pass")
    if calibration["doses"][DOSE]["multiplier"] != EVENT_MULTIPLIER:
        raise ValueError("verified event multiplier differs from 18.600793")
    if multipliers["doses"][DOSE]["multiplier"] != EVENT_MULTIPLIER:
        raise ValueError("derived event multiplier differs from 18.600793")
    cells = []
    total_bytes = 0
    for cell in planned_cells(artifacts):
        final = Path(cell["checkpoint"])
        config = read_json(final.parent / "config.json")
        try:
            verify_arm_configuration(cell["arm"], config)
        except ValueError as error:
            raise ValueError(f"frozen checkpoint configuration mismatch: {cell['run_name']}") from error
        files = {}
        size = 0
        for path in checkpoint_files(final):
            files[str(path.relative_to(final))] = sha256(path)
            size += path.stat().st_size
        total_bytes += size
        cells.append({**cell, "training_config_sha256": sha256(final.parent / "config.json"),
                      "checkpoint_files": files, "checkpoint_file_count": len(files),
                      "checkpoint_bytes": size, "ranking": ranking_summary(Path(cell["rankings"]))})
    pools = {}
    for side in ("student", "teacher"):
        path = artifacts / "DT-018" / f"pools_{side}.json"
        got = sha256(path)
        if got != preparation["pool_sha256"][side]:
            raise ValueError(f"frozen A-attn {side} pool hash mismatch")
        pools[side] = {"path": str(path), "sha256": got}
    wheel = dependency_wheel(tree)
    if not wheel.is_file() or sha256(wheel) != SIMPLE_ICD_WHEEL_SHA256:
        raise ValueError("isolated simple_icd_10_cm wheel hash mismatch")
    return {
        "format": "dt018_stage_b_frozen_v1",
        "PASS": True,
        "dependencies": {"simple_icd_10_cm": "1.5.0", "wheel_sha256": SIMPLE_ICD_WHEEL_SHA256},
        "selected_dose": float(DOSE),
        "event_multiplier": EVENT_MULTIPLIER,
        "stage_a_aggregate_sha256": STAGE_A_SHA256,
        "head_selection": {
            "rule": "Stage A attention-mass ranking on the 100 validation traces; fixed normalized rank decay 1/(j+1), top 40",
            "target_key": "nearmiss",
            "terms": "attn",
            "pools": pools,
        },
        "evaluation": {
            "student": STUDENT,
            "yarn_factor": 1.0,
            "event_mode": "token",
            "split": "test",
            "notes": N_NOTES,
            "max_new_tokens": 16384,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "eval_seed": 0,
            "m4_bins": [8, 40],
            "m4_no_attr": True,
            "m4_min_range": 1.0,
            "m4_population": "common",
            "n_boot": 10000,
            "bootstrap_seed": 0,
        },
        "teacher": {
            "model": "Qwen3-14B",
            "thinking": True,
            "yarn_factor": 4.0,
            "max_new_tokens": 16384,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 0,
        },
        "cells": cells,
        "checkpoint_count": len(cells),
        "checkpoint_bytes_total": total_bytes,
    }


def verify_frozen_inventory(tree: Path, inventory_path: Path, *, full: bool = True) -> dict:
    tree = Path(tree)
    inventory = read_json(inventory_path)
    if inventory.get("format") != "dt018_stage_b_frozen_v1" or not inventory.get("PASS"):
        raise ValueError("invalid frozen inventory")
    if inventory.get("selected_dose") != float(DOSE) or inventory.get("event_multiplier") != EVENT_MULTIPLIER:
        raise ValueError("frozen inventory dose/multiplier mismatch")
    if inventory.get("stage_a_aggregate_sha256") != STAGE_A_SHA256:
        raise ValueError("frozen inventory Stage A provenance mismatch")
    if inventory.get("dependencies", {}).get("wheel_sha256") != SIMPLE_ICD_WHEEL_SHA256:
        raise ValueError("frozen dependency wheel hash mismatch")
    if not dependency_wheel(tree).is_file() or sha256(dependency_wheel(tree)) != SIMPLE_ICD_WHEEL_SHA256:
        raise ValueError("isolated simple_icd_10_cm wheel changed")
    expected = {cell["run_name"]: cell for cell in planned_cells(tree / "artifacts")}
    if not inventory.get("cells"):
        raise ValueError("empty frozen inventory")
    if {cell["run_name"] for cell in inventory["cells"]} != set(expected):
        raise ValueError("frozen inventory cell set mismatch")
    for cell in inventory["cells"]:
        name = cell["run_name"]
        current = expected[name]
        final = Path(current["checkpoint"])
        if cell["checkpoint"] != str(final):
            raise ValueError("checkpoint path changed")
        if sha256(final.parent / "config.json") != cell["training_config_sha256"]:
            raise ValueError("training configuration changed")
        if sha256(final / "config.json") != cell["checkpoint_files"]["config.json"]:
            raise ValueError("checkpoint model configuration changed")
        if ranking_summary(Path(current["rankings"]))["sha256"] != cell["ranking"]["sha256"]:
            raise ValueError("own-head ranking changed")
        if full:
            files = checkpoint_files(final)
            if len(files) != cell["checkpoint_file_count"]:
                raise ValueError("checkpoint file count changed")
            for path in files:
                relative = str(path.relative_to(final))
                if cell["checkpoint_files"].get(relative) != sha256(path):
                    raise ValueError("checkpoint content changed")
    for side, pool in inventory["head_selection"]["pools"].items():
        if sha256(Path(pool["path"])) != pool["sha256"]:
            raise ValueError(f"A-attn {side} pool changed")
    return {"PASS": True, "checkpoints": len(inventory["cells"]), "full_hashes": full}


def public_inventory(inventory: dict, tree: Path) -> dict:
    replacements = ((str(tree), "/scratch/$USER/dt018/tree"),
                    (str(tree.joinpath("envs").resolve().parent), "/scratch/$USER/mistill"))

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, str):
            for source, destination in replacements:
                if value == source or value.startswith(source + "/"):
                    return destination + value[len(source):]
            if value.startswith("/"):
                raise ValueError("unrecognized protected path in frozen inventory")
        return value

    return convert(inventory)


def estimate(stage_b_used_gpu_hours: float = 0.0, queued_allocation_gpu_hours: float = ALLOCATION_GPU_HOURS) -> dict:
    remaining = CAPS["combined_gpu_hours"] - STAGE_A_GPU_HOURS - stage_b_used_gpu_hours
    return {
        "stage_a_combined_gpu_hours": STAGE_A_GPU_HOURS,
        "stage_b_used_gpu_hours": stage_b_used_gpu_hours,
        "stage_b_allocation_gpu_hours": ALLOCATION_GPU_HOURS,
        "stage_b_planning_bound_gpu_hours": PLANNING_BOUND_GPU_HOURS,
        "queued_allocation_gpu_hours": queued_allocation_gpu_hours,
        "remaining_combined_gpu_hours": remaining,
        "remaining_lambda_gpu_hours": CAPS["lambda_gpu_hours"] - LAMBDA_GPU_HOURS,
        "remaining_lambda_cost_usd": CAPS["lambda_cost_usd"] - LAMBDA_COST_USD,
        "within_cap": queued_allocation_gpu_hours <= remaining,
        "new_lambda_gpu_hours": 0,
        "new_lambda_cost_usd": 0,
    }


def code_files(repo: Path = ROOT) -> list[str]:
    stage_a_lock = read_json(Path(repo) / "PLAN/locks/DT-018-STAGE-A-A1.lock.json")
    files = set(stage_a_lock["code_sha256"]) | set(NEW_CODE)
    missing = sorted(path for path in files if not (Path(repo) / path).is_file())
    if missing:
        raise FileNotFoundError(f"lock code inputs missing: {missing}")
    return sorted(files)


def public_inputs() -> list[str]:
    return [
        "PLAN/DT-018-FP32-REPLICATION.md",
        "results/DT-018_STAGE_A.json",
        "results/DT-018_PREPARE_FULL.json",
        "results/DT-018_EVENT_MULTIPLIERS_A5.json",
        "results/DT-018_EVENT_CALIBRATION_A5_VERIFIED.json",
    ]


def protected_inputs(tree: Path, candidate: Path) -> list[str]:
    tree = Path(tree)
    candidate = Path(candidate)
    inputs = public_inputs() + [
        str(tree / "artifacts/DT-018/STAGE_B_FROZEN.json"),
        str(tree / "artifacts/DT-018/STAGE_B_COHORT_CANDIDATES.json"),
        str(candidate / "manifest.jsonl"),
        str(candidate / "inventory.json"),
        str(candidate / "retrieval.json"),
        str(candidate / "cohort_inputs.sha256"),
        str(candidate / "exclusion_inputs.sha256"),
        str(tree / "data/mimic4/dtk/manifest.jsonl"),
        str(tree / "data/mimic4/tr006k/manifest.jsonl"),
        str(tree / "artifacts/DT-018/pools_student.json"),
        str(tree / "artifacts/DT-018/pools_teacher.json"),
        str(dependency_wheel(tree)),
    ]
    for cell in planned_cells(tree / "artifacts"):
        inputs.append(cell["training_config"])
        inputs.extend(str(path) for path in checkpoint_files(Path(cell["checkpoint"])))
        inputs.append(cell["rankings"])
    return inputs


def public_stage_b_inputs() -> list[str]:
    return ["results/DT-018_STAGE_B_FROZEN.json", "results/DT-018_STAGE_B_COHORT_CANDIDATES.json"]


def write_lock(repo: Path, out: Path, *, tree: Path | None = None, candidate: Path | None = None) -> None:
    repo = Path(repo)
    inputs = public_inputs() + public_stage_b_inputs() if tree is None else protected_inputs(Path(tree), Path(candidate))
    rule = ("DT-018 fresh-patient confirmatory Stage B at lambda 0.01 only; 180 predetermined teacher candidates, "
            "first 150 trace-quality-passing notes, 15 frozen evaluation/M4 cells, no retraining or reranking; "
            "AICR only, 101 GPU-hour allocation sum and 116.15 GPU-hour planning bound")
    command = [sys.executable, str(repo / "scripts/dt007/lock.py"), "write", "--out", str(out), "--repo", str(repo),
               "--code", *code_files(repo), "--inputs", *inputs, "--rule", rule]
    subprocess.run(command, cwd=repo, check=True)


def check_lock(lock_path: Path, repo: Path = ROOT, *, quick: bool = False) -> None:
    lock_path = Path(lock_path)
    if not quick:
        result = subprocess.run([sys.executable, str(Path(repo) / "scripts/dt007/lock.py"), "check",
                                 "--lock", str(lock_path), "--repo", str(repo)], capture_output=True, text=True)
        if result.returncode:
            raise ValueError("Stage B launch lock verification failed")
        return
    lock = read_json(lock_path)
    for relative, expected in lock["code_sha256"].items():
        path = Path(repo) / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Stage B locked code mismatch")
    for name, expected in lock["input_sha256"].items():
        path = Path(name)
        if not path.is_absolute():
            path = Path(repo) / path
        if "/final/" in str(path) and path.name != "config.json":
            continue
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Stage B locked input mismatch")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory")
    inventory.add_argument("--tree", required=True)
    inventory.add_argument("--out", required=True)
    inventory.add_argument("--repo", default=str(ROOT))
    verify = sub.add_parser("verify-inventory")
    verify.add_argument("--tree", required=True)
    verify.add_argument("--inventory", required=True)
    verify.add_argument("--quick", action="store_true")
    public = sub.add_parser("public-inventory")
    public.add_argument("--tree", required=True)
    public.add_argument("--input", required=True)
    public.add_argument("--out", required=True)
    est = sub.add_parser("estimate")
    est.add_argument("--used", type=float, default=0.0)
    est.add_argument("--queued-allocation", type=float, default=ALLOCATION_GPU_HOURS)
    lock = sub.add_parser("write-lock")
    lock.add_argument("--repo", default=str(ROOT))
    lock.add_argument("--out", required=True)
    lock.add_argument("--tree", default="")
    lock.add_argument("--candidate", default="")
    check = sub.add_parser("check-lock")
    check.add_argument("--repo", default=str(ROOT))
    check.add_argument("--lock", required=True)
    check.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "inventory":
        result = build_frozen_inventory(Path(args.tree), Path(args.repo))
        write_json(Path(args.out), result)
        print(f"STAGE_B_FROZEN PASS checkpoints={result['checkpoint_count']} files_hashed="
              f"{sum(cell['checkpoint_file_count'] for cell in result['cells'])}")
    elif args.command == "verify-inventory":
        result = verify_frozen_inventory(Path(args.tree), Path(args.inventory), full=not args.quick)
        print(f"STAGE_B_INVENTORY_OK checkpoints={result['checkpoints']} full_hashes={result['full_hashes']}")
    elif args.command == "public-inventory":
        result = public_inventory(read_json(args.input), Path(args.tree))
        write_json(Path(args.out), result)
        print(f"STAGE_B_PUBLIC_INVENTORY cells={result['checkpoint_count']}")
    elif args.command == "estimate":
        result = estimate(args.used, args.queued_allocation)
        print(json.dumps(result, indent=1, sort_keys=True))
        if not result["within_cap"]:
            return 3
    elif args.command == "write-lock":
        if bool(args.tree) != bool(args.candidate):
            raise ValueError("--tree and --candidate are required together")
        write_lock(Path(args.repo), Path(args.out), tree=Path(args.tree) if args.tree else None,
                   candidate=Path(args.candidate) if args.candidate else None)
    elif args.command == "check-lock":
        check_lock(Path(args.lock), Path(args.repo), quick=args.quick)
        print(f"STAGE_B_LOCK_OK quick={args.quick}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
