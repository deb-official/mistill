#!/usr/bin/env python3
"""DT-018 confirmatory Stage B aggregate reader; emits no note-level values or identifiers."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/dt016"))
sys.path.insert(0, str(ROOT / "scripts/dt018"))
import boot_corpus_f1 as BC  # noqa: E402
import m4_audit as M  # noqa: E402
import read_stage_a as SA  # noqa: E402
from stage_b import (DOSE, N_NOTES, STAGE_A_SHA256, check_lock, read_json, sha256,  # noqa: E402
                     verify_frozen_inventory, write_json)

CONTRASTS = SA.CONTRASTS


def load_evaluations(stage_artifacts: Path) -> dict:
    expected = {(SA.STUDENT, SA.arm_name(arm, DOSE)) for arm in ("full", "aattn", "attn_only", "event_weight", "cot")}
    with tempfile.TemporaryDirectory(prefix="dt018b-evals-") as tmp:
        root = Path(tmp)
        (root / "DT-000").mkdir()
        (root / "DT-000/eval").symlink_to(stage_artifacts / "eval", target_is_directory=True)
        evals = BC.load_evals(root, N_NOTES)
    if set(evals) != expected:
        raise ValueError("Stage B evaluation cell set differs from the frozen 15-cell grid")
    for seeds in evals.values():
        if sorted(seeds) != [0, 1, 2]:
            raise ValueError("Stage B evaluation seeds are incomplete")
    return evals


def confirmation_block(contrasts: dict, primary_p: float) -> dict:
    primary = contrasts["full|aattn"]["ks"]["40"]["populations"]["common"]["metrics"]["normalized"]
    task = contrasts["full|cot"]["task"]["corpus_micro_f1"]
    return {
        "primary": {
            "contrast": "full|aattn",
            "endpoint": "P2C own-heads normalized recovery at k=40 on common events",
            "mean": primary["mean"],
            "note_bootstrap_p": primary_p,
            "positive_note_bootstrap": primary["mean"] > 0 and primary_p < 0.05,
        },
        "task_non_inferiority": {
            "contrast": "full|cot",
            "metric": "corpus micro-F1",
            "margin": -0.02,
            "delta": task["delta"],
            "lower_bound": task["ci_lo"],
            "upper_bound": task["ci_hi"],
            "pass": task["ci_lo"] > -0.02,
        },
        "valid_answer_rate": contrasts["full|cot"]["task"]["valid_answer_rate"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True, help="protected DT-018B artifact root")
    parser.add_argument("--manifest", required=True, help="protected final 150-note manifest")
    parser.add_argument("--cohort", required=True, help="approved cohort aggregate")
    parser.add_argument("--inventory", required=True, help="approved frozen-input inventory")
    parser.add_argument("--lock", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.n_boot != 10_000 or args.seed != 0:
        raise ValueError("Stage B resampling is frozen at 10,000 draws and seed 0")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Stage B aggregate exists: {out}")
    check_lock(Path(args.lock), ROOT, quick=True)
    artifacts = Path(args.artifacts)
    tree = artifacts.parent.parent
    verify_frozen_inventory(tree, Path(args.inventory), full=False)
    cohort = read_json(args.cohort)
    if not cohort.get("PASS") or cohort.get("final_notes") != N_NOTES:
        raise ValueError("Stage B cohort screen did not produce 150 notes")
    if cohort["hashes"]["final_manifest_sha256"] != sha256(Path(args.manifest)):
        raise ValueError("Stage B final manifest hash mismatch")
    stage_a = read_json(ROOT / "results/DT-018_STAGE_A.json")
    if sha256(ROOT / "results/DT-018_STAGE_A.json") != STAGE_A_SHA256:
        raise ValueError("Stage A aggregate changed")
    if stage_a["stage_b"]["selected_dose"] != float(DOSE):
        raise ValueError("Stage B dose differs from the Stage A selection")
    SA.DOSES = (DOSE,)
    SA.ARMS = ("full", "aattn", "attn_only", "event_weight")
    result = {
        "format": "dt018_stage_b_v1",
        "status": "confirmatory",
        "student": SA.STUDENT,
        "kind": "P2C",
        "selected_dose": float(DOSE),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "lock": {
            "launch_lock_sha256": sha256(Path(args.lock)),
            "reader_sha256": sha256(__file__),
            "stage_a_reader_sha256": sha256(ROOT / "scripts/dt018/read_stage_a.py"),
            "audit_reader_sha256": sha256(ROOT / "scripts/dt016/m4_audit.py"),
            "plan_sha256": sha256(ROOT / "PLAN/DT-018-FP32-REPLICATION.md"),
            "stage_a_aggregate_sha256": STAGE_A_SHA256,
            "frozen_inventory_sha256": sha256(Path(args.inventory)),
            "candidate_manifest_sha256": cohort["hashes"]["candidate_manifest_sha256"],
            "final_manifest_sha256": cohort["hashes"]["final_manifest_sha256"],
        },
        "cohort": cohort,
        "donor_checks": SA.donor_report(artifacts, args.manifest),
        "doses": {DOSE: {"contrasts": {}}},
    }
    if len(result["donor_checks"]) != 15:
        raise ValueError("Stage B donor coverage is not 15 cells")
    evals = load_evaluations(artifacts)
    primary_p = None
    for arm_a, arm_b in CONTRASTS:
        pair_public, pair_series = [], []
        for seed in range(3):
            public, series = M.pair_read(artifacts, SA.STUDENT, SA.arm_name(arm_a, DOSE), SA.arm_name(arm_b, DOSE),
                                         seed, (40, 8), 1.0, {})
            for k in (40, 8):
                SA.mirror(artifacts, SA.run_name(arm_a, DOSE, seed), SA.run_name(arm_b, DOSE, seed), series, seed, k)
            pair_public.append(public)
            pair_series.append(series)
        key = f"{arm_a}|{arm_b}"
        block = {"pairs": pair_public, "ks": SA.metric_block(pair_series, args.n_boot, args.seed),
                 "task": SA.task_block(evals, arm_a, arm_b, DOSE, args.n_boot, args.seed)}
        result["doses"][DOSE]["contrasts"][key] = block
        if key == "full|aattn":
            primary_p = SA.note_p(pair_series, args.n_boot, args.seed)
        print(f"STAGE_B_READ contrast={key} seeds=3")
    result["confirmation"] = confirmation_block(result["doses"][DOSE]["contrasts"], primary_p)
    write_json(out, result)
    print(f"STAGE_B_RESULT wrote={out} contrasts={len(CONTRASTS)} cells=15")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
