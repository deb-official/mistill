#!/usr/bin/env python3
"""Run one isolated DT-018 Stage B evaluation and M4 cell with frozen inputs."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from stage_b import N_NOTES, check_lock, planned_cells, sha256, read_json, verify_frozen_inventory

ROOT = Path(__file__).resolve().parents[2]


def run(command: list[str], env: dict, cwd: Path = ROOT) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def base_environment(tree: Path, cell: dict, limit: int) -> dict:
    env = os.environ.copy()
    env.update({
        "MISTILL_DURABLE": str(tree),
        "MISTILL_ROOT": str(ROOT.parent),
        "RUN_NAME": cell["run_name"],
        "SRC_DATA": "dt018b",
        "SRC_RUN": "TR-018B",
        "SPLIT": "test",
        "THINKING": "",
        "YARN_FACTOR": "1.0",
        "EVENT_MODE": "token",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    if limit:
        env["LIMIT"] = str(limit)
    else:
        env.pop("LIMIT", None)
    return env


def evaluation(tree: Path, cell: dict, limit: int) -> int:
    want = limit or N_NOTES
    env = base_environment(tree, cell, limit)
    env.update({
        "OUT_ROOT": "DT-018B",
        "MODEL_PATH": cell["checkpoint"],
        "MAX_NEW": "16384",
        "BATCH": "4",
        "EVAL_SEED": "0",
        "STOP_AFTER": "5400" if not limit else "1500",
    })
    run(["bash", "slurm/dt_eval_body.sh"], env)
    out = tree / "artifacts/DT-018B/eval" / cell["run_name"]
    metrics = read_json(out / "metrics.json")
    with (out / "predictions.jsonl").open() as handle:
        predictions = sum(1 for line in handle if line.strip())
    if metrics.get("n") != want or metrics.get("split") != "test" or predictions != want:
        raise ValueError("Stage B student evaluation coverage mismatch")
    return want


def intervention(tree: Path, cell: dict, limit: int) -> int:
    want = limit or N_NOTES
    out_name = f"DT-018B/M6-{cell['run_name']}"
    env = base_environment(tree, cell, limit)
    env.update({
        "OUT_NAME": out_name,
        "MODEL_NAME": cell["checkpoint"],
        "EXTRA_ARGS": f"--sets {cell['rankings']} --no-attr --bins 8,40",
        "BODY": "slurm/hd001_knockin.sbatch",
        "LANES": "3",
        "STOP_AFTER": "12000" if not limit else "1500",
        "WANT": str(want),
    })
    run(["bash", "slurm/hd001_multilane.sbatch"], env)
    run(["bash", "slurm/hd001_knockin_readout.aicr.sbatch"], env)
    out = tree / "artifacts" / out_name
    done = sum(1 for path in out.iterdir() if (path / "pass2.done").is_file())
    if done != want or not (out / "faithfulness2.json").is_file():
        raise ValueError("Stage B M4 coverage mismatch")
    return want


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lock", required=True)
    args = parser.parse_args(argv)
    if args.limit < 0 or args.limit > N_NOTES:
        raise ValueError("invalid Stage B cell limit")
    tree = Path(args.tree)
    check_lock(Path(args.lock), ROOT, quick=True)
    verify_frozen_inventory(tree, tree / "artifacts/DT-018/STAGE_B_FROZEN.json", full=False)
    cohort = read_json(tree / "artifacts/DT-018/STAGE_B_COHORT.json")
    final_data = tree / "data/mimic4/dt018b"
    if not cohort.get("PASS") or cohort.get("final_notes") != N_NOTES:
        raise ValueError("Stage B final cohort is not ready")
    if cohort["hashes"]["final_manifest_sha256"] != sha256(final_data / "manifest.jsonl"):
        raise ValueError("Stage B final manifest changed")
    cells = planned_cells(tree / "artifacts")
    if args.index < 0 or args.index >= len(cells):
        raise ValueError("Stage B cell index outside 0–14")
    cell = cells[args.index]
    evaluated = evaluation(tree, cell, args.limit)
    intervened = intervention(tree, cell, args.limit)
    print(f"STAGE_B_CELL_DONE run={cell['run_name']} eval_notes={evaluated} m4_notes={intervened}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
