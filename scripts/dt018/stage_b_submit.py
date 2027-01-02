#!/usr/bin/env python3
"""Submit the bounded DT-018 Stage B AICR dependency chain after lock verification."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from build_stage_b_cohort import verify_hash_manifest
from stage_b import (ALLOCATION_GPU_HOURS, check_lock, estimate, read_json,  # noqa: E402
                     verify_frozen_inventory)

ROOT = Path(__file__).resolve().parents[2]
PHASES = ("teacher-smoke", "teacher", "finalize", "cell-smoke", "cells")
ALLOCATION = {"teacher-smoke": 1.0, "teacher": 8.0, "finalize": 0.0, "cell-smoke": 2.0, "cells": 90.0}


def submission(phase: str, tree: Path, lock: Path, dependency: str = "") -> list[str]:
    if phase not in PHASES:
        raise ValueError(f"unknown Stage B phase: {phase}")
    root = tree.parent
    exports = f"ALL,DT018_ROOT={root},DT018_LOCK={lock}"
    time = {"teacher-smoke": "01:00:00", "teacher": "08:00:00", "finalize": "01:00:00",
            "cell-smoke": "02:00:00", "cells": "06:00:00"}[phase]
    command = ["sbatch", "--parsable", f"--time={time}", f"--job-name=dt018b-{phase}"]
    if dependency:
        command.append(f"--dependency=afterok:{dependency}")
    if phase == "cells":
        command.append("--array=0-14%2")
    command.append(f"--export={exports}" + (",LIMIT=1" if phase in ("teacher-smoke", "cell-smoke") else ",LIMIT=0"))
    if phase == "cell-smoke":
        command[-1] += ",CELL_INDEX=0"
    if phase == "teacher-smoke":
        command[-1] += ",STOP_AFTER=900"
    script = {"teacher-smoke": "stage_b_teacher.sbatch", "teacher": "stage_b_teacher.sbatch",
              "finalize": "stage_b_finalize.sbatch", "cell-smoke": "stage_b_cell.sbatch",
              "cells": "stage_b_cell.sbatch"}[phase]
    command.append(str(ROOT / "scripts/dt018" / script))
    return command


def submit(phase: str, tree: Path, lock: Path, *, dependency: str = "", execute: bool = False) -> dict:
    if phase == "teacher-smoke":
        check_lock(lock, ROOT, quick=False)
        verify_frozen_inventory(tree, tree / "artifacts/DT-018/STAGE_B_FROZEN.json", full=True)
    else:
        check_lock(lock, ROOT, quick=True)
        verify_frozen_inventory(tree, tree / "artifacts/DT-018/STAGE_B_FROZEN.json", full=False)
    if phase in ("teacher-smoke", "teacher"):
        verify_hash_manifest(tree / "data/mimic4/dt018b_candidates/cohort_inputs.sha256")
    if phase in ("cell-smoke", "cells") and not dependency:
        cohort = read_json(tree / "artifacts/DT-018/STAGE_B_COHORT.json")
        if not cohort.get("PASS") or cohort.get("final_notes") != 150:
            raise ValueError("final Stage B cohort is not ready")
    command = submission(phase, tree, lock, dependency)
    if not execute:
        return {"phase": phase, "execute": False, "allocation_gpu_hours": ALLOCATION[phase], "command": command}
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    job_id = result.stdout.strip().split(";", 1)[0].splitlines()[-1]
    if not job_id.isdigit():
        raise ValueError("sbatch did not return a numeric Stage B job ID")
    print(f"STAGE_B_SUBMITTED phase={phase} job_id={job_id} allocation_gpu_hours={ALLOCATION[phase]}")
    return {"phase": phase, "execute": True, "job_id": int(job_id), "allocation_gpu_hours": ALLOCATION[phase]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", required=True)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--phase", choices=(*PHASES, "pipeline"), required=True)
    parser.add_argument("--dependency", default="")
    parser.add_argument("--used", type=float, default=0.0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    tree = Path(args.tree)
    lock = Path(args.lock)
    if args.phase == "pipeline":
        budget = estimate(args.used, ALLOCATION_GPU_HOURS)
        if not budget["within_cap"]:
            raise ValueError("Stage B pipeline exceeds current remaining combined GPU-hours")
    else:
        budget = estimate(args.used, ALLOCATION[args.phase])
        if not budget["within_cap"]:
            raise ValueError("Stage B submission exceeds current remaining combined GPU-hours")
    if not args.execute:
        phases = PHASES if args.phase == "pipeline" else (args.phase,)
        print(json.dumps([submit(phase, tree, lock, dependency=args.dependency, execute=False) for phase in phases], indent=1))
        return 0
    if args.phase != "pipeline":
        submit(args.phase, tree, lock, dependency=args.dependency, execute=True)
        return 0
    dependency = args.dependency
    for phase in PHASES:
        result = submit(phase, tree, lock, dependency=dependency, execute=True)
        dependency = str(result["job_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
