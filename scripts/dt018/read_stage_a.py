#!/usr/bin/env python3
"""DT-018 exploratory Stage A aggregate reader; writes no note-level values or identifiers."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/dt016"))
sys.path.insert(0, str(ROOT / "src"))
import boot_corpus_f1 as BC  # noqa: E402
import m4_audit as M  # noqa: E402
from mistill import aattn as AA  # noqa: E402

STUDENT = "SmolLM3-3B"
DOSES = ("0.01", "0.03")
ARMS = ("full", "aattn", "attn_only", "event_weight")
CONTRASTS = (("full", "aattn"), ("full", "attn_only"), ("full", "event_weight"), ("full", "cot"),
             ("attn_only", "cot"), ("aattn", "cot"), ("event_weight", "cot"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm_name(arm, dose):
    return f"dt018_{arm}_fp32_l{dose}" if arm != "cot" else "vanilla"


def run_name(arm, dose, seed):
    return f"{STUDENT}__{arm_name(arm, dose)}__s{seed}"


def donor_report(artifacts, manifest_path):
    manifest = {}
    for line in Path(manifest_path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            manifest[row["example_id"]] = row
    expected = {key for key, row in manifest.items() if row.get("split") == "test"}
    if len(expected) != 150 or len({manifest[key]["subject_id"] for key in expected}) != 150:
        raise ValueError("the test manifest is not 150 notes from 150 distinct patients")
    report = {}
    for dose in DOSES:
        for arm in ARMS + ("cot",):
            for seed in range(3):
                name = run_name(arm, dose, seed)
                root = artifacts / f"M6-{name}"
                done = {path.name for path in root.iterdir() if (path / "pass2.done").is_file()}
                if done != expected:
                    raise ValueError(f"{name}: completed notes differ from the locked 150-note test set")
                donors = set()
                for note in sorted(done):
                    meta = json.loads((root / note / "meta2.json").read_text())
                    donor = meta["donor"]
                    if meta["example_id"] != note or donor not in manifest:
                        raise ValueError(f"{name}: invalid example or donor identity")
                    if manifest[note]["subject_id"] == manifest[donor]["subject_id"]:
                        raise ValueError(f"{name}: donor shares a patient with its receiver")
                    donors.add(donor)
                report[name] = {"notes": len(done), "distinct_donors": len(donors), "patient_disjoint": True}
    return report


def note_p(pair_series, n_boot, seed):
    by_note = defaultdict(list)
    for series in pair_series:
        for note, (a, b) in series[40]["common"]["normalized"].items():
            by_note[note].append(a - b)
    if not by_note:
        return None
    differences = np.asarray([np.mean(by_note[note]) for note in sorted(by_note)])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(n_boot, len(differences)))
    draws = differences[indices].mean(axis=1)
    return float(min(1.0, 2 * min((np.count_nonzero(draws <= 0) + 1) / (n_boot + 1),
                                  (np.count_nonzero(draws >= 0) + 1) / (n_boot + 1))))


def holm(rows):
    if not rows or any(row["p"] is None or not math.isfinite(row["p"]) for row in rows):
        raise ValueError("primary contrast is not computable")
    ordered = sorted(rows, key=lambda row: (row["p"], row["lambda"]))
    running = 0.0
    adjusted = {}
    for index, row in enumerate(ordered):
        running = max(running, min(1.0, (len(rows) - index) * row["p"]))
        adjusted[row["lambda"]] = running
    return adjusted


def mirror(artifacts, name_a, name_b, series, seed, k):
    expected_a = M.m4_paired.per_note(artifacts / f"M6-{name_a}", "P2C", k, "global", 1.0)
    expected_b = M.m4_paired.per_note(artifacts / f"M6-{name_b}", "P2C", k, "global", 1.0)
    got = series[k]["per_arm_gate"]["normalized"]
    if set(got) - (set(expected_a) & set(expected_b)):
        raise ValueError(f"raw-record mirror coverage mismatch at seed {seed}, k={k}")
    for note, (a, b) in got.items():
        if abs(a - expected_a[note]) > 1e-12 or abs(b - expected_b[note]) > 1e-12:
            raise ValueError(f"raw-record mirror value mismatch at seed {seed}, k={k}")


def metric_block(pair_series, n_boot, seed):
    block = {}
    for k in (40, 8):
        populations = sorted(set().union(*(series[k].keys() for series in pair_series)))
        k_block = {"populations": {}}
        for population in populations:
            metrics = sorted(set().union(*(series[k][population].keys() for series in pair_series)))
            k_block["populations"][population] = {"metrics": {
                metric: M.clustered([series[k][population][metric] for series in pair_series], n_boot, seed)
                for metric in metrics
            }}
        flat = {population: values["metrics"] for population, values in k_block["populations"].items()}
        if "common" in flat and "per_arm_gate" in flat:
            k_block["reading"] = M.reading(flat)
        block[str(k)] = k_block
    return block


def task_block(evals, arm_a, arm_b, dose, n_boot, seed):
    a, b = arm_name(arm_a, dose), arm_name(arm_b, dose)
    seeds_a, seeds_b = evals[(STUDENT, a)], evals[(STUDENT, b)]
    if sorted(seeds_a) != [0, 1, 2] or sorted(seeds_b) != [0, 1, 2]:
        raise ValueError(f"task evaluations are incomplete for {a} versus {b}")
    result = BC.one_pair(seeds_a, seeds_b, n_boot, seed)
    ids = seeds_a[0]["ids"]
    series = []
    for index in range(3):
        if seeds_a[index]["ids"] != ids or seeds_b[index]["ids"] != ids:
            raise ValueError("task note sets differ across seeds")
        series.append({note: (float(seeds_a[index]["f1_note"][i]), float(seeds_b[index]["f1_note"][i]))
                       for i, note in enumerate(ids)})
    rates_a, rates_b = [], []
    for index in range(3):
        metrics_a = json.loads((Path(seeds_a[index]["dir"]) / "metrics.json").read_text())
        metrics_b = json.loads((Path(seeds_b[index]["dir"]) / "metrics.json").read_text())
        rates_a.append(metrics_a["answer_valid_rate"])
        rates_b.append(metrics_b["answer_valid_rate"])
    return {"corpus_micro_f1": result["corpus_seed_avg"],
            "corpus_per_seed_pair": result["corpus_per_seed_pair"],
            "mean_note_f1": M.clustered(series, n_boot, seed),
            "valid_answer_rate": {"A": float(np.mean(rates_a)), "B": float(np.mean(rates_b)),
                                  "per_seed_A": rates_a, "per_seed_B": rates_b}}


def selection_rows(dose_blocks, adjusted):
    rows = []
    for dose in DOSES:
        contrasts = dose_blocks[dose]["contrasts"]
        primary = contrasts["full|aattn"]["ks"]["40"]["populations"]["common"]["metrics"]["normalized"]
        cot = contrasts["full|cot"]["ks"]["40"]["populations"]["common"]["metrics"]["normalized"]
        rows.append({"lambda": float(dose), "gain_over_cot": cot["mean"], "gain_over_aattn": primary["mean"],
                     "aattn_holm_p": adjusted[dose], "task_micro_f1_diff": contrasts["full|cot"]["task"]["corpus_micro_f1"]["delta"]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"result exists: {out}")
    subprocess.run([sys.executable, str(ROOT / "scripts/dt007/lock.py"), "check", "--lock", args.lock, "--repo", str(ROOT)], check=True)
    artifacts = Path(args.artifacts)
    result = {"format": "dt018_stage_a_v1", "status": "exploratory", "student": STUDENT, "kind": "P2C",
              "n_boot": args.n_boot, "seed": args.seed,
              "lock": {"reader_sha256": sha256(__file__), "audit_reader_sha256": sha256(ROOT / "scripts/dt016/m4_audit.py"),
                       "plan_sha256": sha256(ROOT / "PLAN/DT-018-FP32-REPLICATION.md"), "manifest_sha256": sha256(args.manifest)},
              "donor_checks": donor_report(artifacts, args.manifest), "doses": {}}
    evals = BC.load_evals(artifacts, 150)
    primary_rows = []
    for dose in DOSES:
        dose_block = {"contrasts": {}}
        for arm_a, arm_b in CONTRASTS:
            pair_public, pair_series = [], []
            for seed in range(3):
                public, series = M.pair_read(artifacts, STUDENT, arm_name(arm_a, dose), arm_name(arm_b, dose),
                                             seed, (40, 8), 1.0, {})
                for k in (40, 8):
                    mirror(artifacts, run_name(arm_a, dose, seed), run_name(arm_b, dose, seed), series, seed, k)
                pair_public.append(public)
                pair_series.append(series)
            key = f"{arm_a}|{arm_b}"
            dose_block["contrasts"][key] = {"pairs": pair_public, "ks": metric_block(pair_series, args.n_boot, args.seed),
                                             "task": task_block(evals, arm_a, arm_b, dose, args.n_boot, args.seed)}
            if key == "full|aattn":
                normalized = dose_block["contrasts"][key]["ks"]["40"]["populations"]["common"]["metrics"]["normalized"]
                primary_rows.append({"lambda": dose, "p": note_p(pair_series, args.n_boot, args.seed),
                                     "mean": normalized["mean"]})
        result["doses"][dose] = dose_block
        print(f"STAGE_A_READ dose={dose} contrasts={len(dose_block['contrasts'])}")
    adjusted = holm(primary_rows)
    for row in primary_rows:
        result["doses"][row["lambda"]]["primary_holm"] = {**row, "adjusted_p": adjusted[row["lambda"]],
                                                          "positive_after_holm": row["mean"] > 0 and adjusted[row["lambda"]] < 0.05}
    rows = selection_rows(result["doses"], adjusted)
    result["stage_b"] = {"eligibility_inputs": rows, "selected_dose": AA.select_stage_b(rows),
                         "authorization": "selection only; fresh-patient confirmation requires a separate locked launch"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"STAGE_A_RESULT wrote={out} selected_dose={result['stage_b']['selected_dose']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
