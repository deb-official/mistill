#!/usr/bin/env python3
"""Generate sanitized DT-018 confirmatory Stage B ICML macros and tables."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/dt018"))

from scripts.dt018.paper_numbers import (CONTRASTS, PREFIX as STAGE_A_PREFIX, add_interval, add_seed_intervals,
                                         assert_public_text, fnum, pci_macro, submacro_interval)

PREFIX = "NIcDtEighteenB"
DOSE = "0.01"
DOSE_PREFIX = "LZeroOne"


def validate(result, runtime):
    if result.get("format") != "dt018_stage_b_v1" or result.get("status") != "confirmatory":
        raise ValueError("unexpected Stage B format or status")
    if result.get("selected_dose") != 0.01 or result.get("n_boot") != 10_000 or result.get("seed") != 0:
        raise ValueError("unexpected Stage B dose or resampling configuration")
    if len(result.get("donor_checks", {})) != 15:
        raise ValueError("Stage B donor coverage is not 15 cells")
    if any(row.get("notes") != 150 or row.get("distinct_donors") != 150 or row.get("patient_disjoint") is not True
           for row in result["donor_checks"].values()):
        raise ValueError("Stage B donor audit is incomplete")
    contrasts = result["doses"][DOSE]["contrasts"]
    if set(contrasts) != {name for name, _, _ in CONTRASTS}:
        raise ValueError("Stage B contrast set mismatch")
    for name, _, _ in CONTRASTS:
        block = contrasts[name]
        if len(block["pairs"]) != 3:
            raise ValueError(f"Stage B seed coverage mismatch for {name}")
        for pair in block["pairs"]:
            if pair["notes_A"] != 150 or pair["notes_B"] != 150 or pair["notes_joint"] != 150:
                raise ValueError(f"Stage B note coverage mismatch for {name}")
        for k in ("40", "8"):
            metrics = block["ks"][k]["populations"]["common"]["metrics"]
            for metric in ("normalized", "raw_ki_gain", "ratio_of_sums", "level_range", "donor_negative",
                           "ki_positive", "all_positive", "flip_from_donor"):
                if metric not in metrics:
                    raise ValueError(f"Stage B missing {metric} for {name}, k={k}")
        if block["task"]["mean_note_f1"]["n_notes"] != 150:
            raise ValueError(f"Stage B task coverage mismatch for {name}")
    cohort = result["cohort"]
    if not cohort.get("PASS") or cohort.get("final_notes") != 150 or not cohort.get("patient_disjoint_from_prior_partitions"):
        raise ValueError("Stage B cohort screen is incomplete")
    if runtime.get("status") != "complete" or not runtime.get("lock", {}).get("verified"):
        raise ValueError("Stage B runtime or launch lock is incomplete")
    compute_event(runtime)


def compute_event(runtime):
    events = [event for event in runtime["events"] if event.get("event") == "stage_b_compute_final"]
    if len(events) != 1:
        raise ValueError("Stage B requires exactly one final compute event")
    event = events[0]
    for key in ("aicr_gpu_hours", "lambda_including_calibration_gpu_hours", "combined_gpu_hours",
                "lambda_including_calibration_estimated_cost_usd"):
        if not isinstance(event.get(key), (float, int)):
            raise ValueError(f"Stage B compute event lacks {key}")
    if event.get("active_aicr_jobs") != 0 or event.get("lambda_billing_instances") != 0:
        raise ValueError("Stage B final compute event has active providers")
    if event.get("stage_b_complete") is not True:
        raise ValueError("Stage B compute event is not final")
    return event


def generate(result, runtime):
    lines = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers_stage_b.py; do not edit by hand.",
        "%% DT-018 confirmatory Stage B at lambda 0.01; fixed resampling seed 0 and 10,000 draws.",
        "%% Sources: results/DT-018_STAGE_B.json and results/DT-018_STAGE_B_RUNTIME.json.",
    ]
    cohort = result["cohort"]
    screen = cohort["candidate_screen"]
    macros = [
        (f"{PREFIX}NCells", "15"),
        (f"{PREFIX}NSeeds", "3"),
        (f"{PREFIX}NTestNotes", "150"),
        (f"{PREFIX}NRankTraces", "100"),
        (f"{PREFIX}NBootstrap", str(result["n_boot"])),
        (f"{PREFIX}BootstrapSeed", str(result["seed"])),
        (f"{PREFIX}DonorRecords", "15"),
        (f"{PREFIX}DistinctDonors", "150"),
        (f"{PREFIX}SelectedDose", "0.01"),
        (f"{PREFIX}CandidateNotes", str(cohort["candidate_screen"]["candidate_notes"])),
        (f"{PREFIX}EligiblePool", str(screen["screen"]["eligible_pool_rows"])),
        (f"{PREFIX}AvailableAfterExclusions", str(screen["screen"]["available_rows"])),
        (f"{PREFIX}AvailablePatients", str(screen["screen"]["available_patients"])),
        (f"{PREFIX}QualityExcluded", str(cohort["trace_quality"]["quality_excluded"])),
        (f"{PREFIX}PriorTraining", str(screen["prior_exclusions"]["counts"]["training"])),
        (f"{PREFIX}PriorValidation", str(screen["prior_exclusions"]["counts"]["validation"])),
        (f"{PREFIX}PriorTest", str(screen["prior_exclusions"]["counts"]["current_test"])),
        (f"{PREFIX}RawScreenRows", str(screen["screen"]["raw_rows"])),
        (f"{PREFIX}TestSplitRows", str(screen["screen"]["test_split_rows"])),
        (f"{PREFIX}PriorPatientExcludedRows", str(screen["screen"]["excluded_prior_patient_rows"])),
        (f"{PREFIX}PlanningBoundGpuHours", f"{runtime['estimate']['planning_bound_gpu_hours']:.2f}"),
    ]
    compute = compute_event(runtime)
    caps = runtime["caps"]
    for name, value, digits in (
        ("StageBAicrGpuHours", compute["aicr_gpu_hours"], 6),
        ("LambdaGpuHours", compute["lambda_including_calibration_gpu_hours"], 6),
        ("CombinedGpuHours", compute["combined_gpu_hours"], 6),
        ("LambdaCostUsd", compute["lambda_including_calibration_estimated_cost_usd"], 2),
        ("TotalCapGpuHours", caps["combined_gpu_hours"], 0),
        ("LambdaCapGpuHours", caps["lambda_gpu_hours"], 0),
        ("LambdaCapCostUsd", caps["lambda_cost_usd"], 2),
        ("RemainingGpuHours", caps["combined_gpu_hours"] - compute["combined_gpu_hours"], 6),
        ("RemainingLambdaGpuHours", caps["lambda_gpu_hours"] - compute["lambda_including_calibration_gpu_hours"], 6),
        ("RemainingLambdaCostUsd", caps["lambda_cost_usd"] - compute["lambda_including_calibration_estimated_cost_usd"], 2),
        ("NewLambdaGpuHours", 0.0, 6),
        ("NewLambdaCostUsd", 0.0, 2),
    ):
        macros.append((f"{PREFIX}{name}", f"{value:.{digits}f}" if isinstance(value, float) else str(value)))
    primary = result["confirmation"]["primary"]
    macros.append((f"{PREFIX}PrimaryRawP", f"{primary['note_bootstrap_p']:.4f}"))
    noninferiority = result["confirmation"]["task_non_inferiority"]
    macros.extend([
        (f"{PREFIX}TaskNonInferiorityMargin", fnum(noninferiority["margin"])),
        (f"{PREFIX}TaskNonInferiorityPass", "1" if noninferiority["pass"] else "0"),
    ])
    block = result["doses"][DOSE]
    for contrast, stem, _ in CONTRASTS:
        data = block["contrasts"][contrast]
        prefix = f"{PREFIX}{DOSE_PREFIX}{stem}"
        common = data["ks"]["40"]["populations"]["common"]["metrics"]
        add_interval(macros, prefix, "", common["normalized"])
        add_seed_intervals(macros, prefix, "", common["normalized"])
        add_interval(macros, prefix, "Raw", common["raw_ki_gain"])
        add_interval(macros, prefix, "Ros", common["ratio_of_sums"])
        add_interval(macros, prefix, "Unique", data["ks"]["40"]["populations"]["unique_query"]["metrics"]["normalized"])
        add_interval(macros, prefix, "KEight", data["ks"]["8"]["populations"]["common"]["metrics"]["normalized"])
        task = data["task"]
        for suffix, key in (("Mean", "delta"), ("Lo", "ci_lo"), ("Hi", "ci_hi")):
            macros.append((f"{prefix}Task{suffix}", fnum(task["corpus_micro_f1"][key])))
        note = task["mean_note_f1"]
        add_interval(macros, prefix, "Note", note)
        add_seed_intervals(macros, prefix, "Note", note)
        valid = task["valid_answer_rate"]
        macros.append((f"{prefix}ValidA", f"{valid['A']:.3f}"))
        macros.append((f"{prefix}ValidB", f"{valid['B']:.3f}"))
        for metric, suffix in (("level_range", "Range"), ("donor_negative", "DonorNeg"),
                               ("ki_positive", "KiPos"), ("all_positive", "AllPos"), ("flip_from_donor", "Flip")):
            values = common[metric]
            macros.append((f"{prefix}{suffix}A", fnum(values["mean_A"], 3)))
            macros.append((f"{prefix}{suffix}B", fnum(values["mean_B"], 3)))
    if len({name for name, _ in macros}) != len(macros):
        raise ValueError("duplicate Stage B macro")
    if STAGE_A_PREFIX == PREFIX:
        raise ValueError("Stage B macro prefix collides with Stage A")
    for name, value in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return lines, macros


def generate_stage_table():
    out = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers_stage_b.py; do not edit by hand.",
        "\\begin{tabular}{@{}lllll@{}}",
        "\\toprule",
        r"contrast & note bootstrap & seed-level $t$ & seed $\times$ shared note & $\Delta$ corpus micro-F1 \\",
        "\\midrule",
    ]
    for _, stem, label in CONTRASTS:
        prefix = f"{PREFIX}{DOSE_PREFIX}{stem}"
        out.append(" & ".join([label, pci_macro(prefix, ""), pci_macro(prefix, "Seed"),
                               pci_macro(prefix, "Two"), pci_macro(prefix, "Task")]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return out


def generate_diagnostics_table():
    out = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers_stage_b.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}l cc c cccc@{}}",
        "\\toprule",
        r"contrast & raw nats & ratio of sums & range A/B & corr $<0$ A/B & KI $>0$ A/B & all $>0$ A/B & flip A/B \\",
        "\\midrule",
    ]
    for _, stem, label in CONTRASTS:
        prefix = f"{PREFIX}{DOSE_PREFIX}{stem}"
        cells = [label, f"\\{prefix}RawMean", f"\\{prefix}RosMean",
                 f"\\{prefix}RangeA/\\{prefix}RangeB", f"\\{prefix}DonorNegA/\\{prefix}DonorNegB",
                 f"\\{prefix}KiPosA/\\{prefix}KiPosB", f"\\{prefix}AllPosA/\\{prefix}AllPosB",
                 f"\\{prefix}FlipA/\\{prefix}FlipB"]
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    return out


def generate_task_table():
    out = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers_stage_b.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}l ccc cc@{}}",
        "\\toprule",
        r"contrast & mean-note F1 & seed-level $t$ & seed $\times$ shared note & valid A & valid B \\",
        "\\midrule",
    ]
    for _, stem, label in CONTRASTS:
        prefix = f"{PREFIX}{DOSE_PREFIX}{stem}"
        out.append(" & ".join([label, pci_macro(prefix, "Note"), submacro_interval(prefix, "NoteSeed"),
                               submacro_interval(prefix, "NoteTwo"), f"\\{prefix}ValidA", f"\\{prefix}ValidB"]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    result = json.loads(Path(args.input).read_text())
    runtime = json.loads(Path(args.runtime).read_text())
    validate(result, runtime)
    macros, _ = generate(result, runtime)
    stage = generate_stage_table()
    diagnostics = generate_diagnostics_table()
    task = generate_task_table()
    for content in ("\n".join(macros) + "\n", "\n".join(stage) + "\n",
                    "\n".join(diagnostics) + "\n", "\n".join(task) + "\n"):
        assert_public_text(content)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers_dt018b.tex").write_text("\n".join(macros) + "\n")
    (out / "tab_dt018_stage_b.tex").write_text("\n".join(stage) + "\n")
    (out / "tab_dt018b_diagnostics.tex").write_text("\n".join(diagnostics) + "\n")
    (out / "tab_dt018b_task_safety.tex").write_text("\n".join(task) + "\n")
    print(f"wrote DT-018 Stage B generated results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
