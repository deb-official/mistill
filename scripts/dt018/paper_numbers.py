#!/usr/bin/env python3
"""Generate sanitized DT-018 Stage A ICML macros and diagnostic tables."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dt016"))
from paper_numbers import assert_public_text

PREFIX = "NIcDtEighteen"
DOSES = (("0.01", "LZeroOne"), ("0.03", "LZeroThree"))
CONTRASTS = (
    ("full|aattn", "FullAattn", r"\mistill{} $-$ A-attn"),
    ("full|attn_only", "FullAttn", r"\mistill{} $-$ attention-only"),
    ("full|event_weight", "FullEvent", r"\mistill{} $-$ event-weighted"),
    ("full|cot", "FullCot", r"\mistill{} $-$ CoT-KD"),
    ("attn_only|cot", "AttnCot", "attention-only $-$ CoT-KD"),
    ("aattn|cot", "AattnCot", "A-attn $-$ CoT-KD"),
    ("event_weight|cot", "EventCot", "event-weighted $-$ CoT-KD"),
)
PRIMARY_STEMS = {"FullAattn", "FullAttn", "FullEvent", "FullCot"}


def fnum(value, digits=4, signed=True):
    if value is None:
        return "---"
    value = float(value)
    sign = "+" if signed and value >= 0 else ""
    if value < 0:
        sign = r"\ensuremath{-}"
    return f"{sign}{abs(value):.{digits}f}"


def interval(values, digits=4):
    return (f"\\pci{{{fnum(values['mean'], digits)}}}{{{fnum(values['lo'], digits)}}}"
            f"{{{fnum(values['hi'], digits)}}}")


def subinterval(values, digits=4):
    if not values:
        return "---"
    return f"[{fnum(values['lo'], digits)}, {fnum(values['hi'], digits)}]"


def add_interval(macros, prefix, suffix, values, digits=4):
    for name, key in (("Mean", "mean"), ("Lo", "lo"), ("Hi", "hi")):
        macros.append((f"{prefix}{suffix}{name}", fnum(values[key], digits)))


def add_seed_intervals(macros, prefix, suffix, values, digits=4):
    for name, key in (("SeedLo", "lo"), ("SeedHi", "hi")):
        macros.append((f"{prefix}{suffix}{name}", fnum(values["seed_level"][key], digits)))
    for name, key in (("TwoLo", "lo"), ("TwoHi", "hi")):
        macros.append((f"{prefix}{suffix}{name}", fnum(values["two_level"][key], digits)))


def validate(result, runtime):
    if result.get("format") != "dt018_stage_a_v1" or result.get("status") != "exploratory":
        raise ValueError("unexpected Stage A format or status")
    if result.get("n_boot") != 10_000 or result.get("seed") != 0:
        raise ValueError("unexpected resampling configuration")
    donors = result.get("donor_checks", {})
    if len(donors) != 27 or any(row.get("notes") != 150 or row.get("distinct_donors") != 150
                               or row.get("patient_disjoint") is not True for row in donors.values()):
        raise ValueError("donor audit is incomplete")
    for dose, _ in DOSES:
        contrasts = result["doses"][dose]["contrasts"]
        if set(contrasts) != {name for name, _, _ in CONTRASTS}:
            raise ValueError(f"contrast set mismatch at {dose}")
        for name, _, _ in CONTRASTS:
            block = contrasts[name]
            if len(block["pairs"]) != 3:
                raise ValueError(f"seed coverage mismatch for {name} at {dose}")
            for pair in block["pairs"]:
                if pair["notes_A"] != 150 or pair["notes_B"] != 150 or pair["notes_joint"] != 150:
                    raise ValueError(f"note coverage mismatch for {name} at {dose}")
            for k in ("40", "8"):
                metrics = block["ks"][k]["populations"]["common"]["metrics"]
                for metric in ("normalized", "raw_ki_gain", "ratio_of_sums", "level_range", "donor_negative",
                               "ki_positive", "all_positive", "flip_from_donor"):
                    if metric not in metrics:
                        raise ValueError(f"missing {metric} for {name} at {dose}, k={k}")
            task = block["task"]
            if task["mean_note_f1"]["n_notes"] != 150 or len(task["valid_answer_rate"]["per_seed_A"]) != 3:
                raise ValueError(f"task coverage mismatch for {name} at {dose}")
    if runtime.get("status") != "complete" or len(runtime.get("cells", [])) != 24:
        raise ValueError("runtime ledger is incomplete")


def compute_event(runtime):
    events = [event for event in runtime["events"] if event.get("event") == "stage_a_audit_reconciled"]
    if not events:
        raise ValueError("missing reconciled compute event")
    event = events[-1]
    expected = {
        "aicr_gpu_hours": 113.496944,
        "lambda_including_calibration_gpu_hours": 147.588110,
        "combined_gpu_hours": 261.085054,
        "lambda_including_calibration_estimated_cost_usd": 559.35,
    }
    for key, value in expected.items():
        if abs(float(event[key]) - value) > 1e-6:
            raise ValueError(f"reconciled compute mismatch for {key}")
    if event.get("lambda_manifests_hash_and_content_verified") != 33:
        raise ValueError("Lambda manifest verification is incomplete")
    return event


def generate(result, runtime):
    lines = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers.py; do not edit by hand.",
        "%% DT-018 exploratory Stage A; fixed resampling seed 0 and 10,000 bootstrap draws.",
        "%% Sources: results/DT-018_STAGE_A.json and results/DT-018_STAGE_A_RUNTIME.json (reconciled compute).",
    ]
    macros = [
        ("NIcDtEighteenNCells", "24"),
        ("NIcDtEighteenNSeeds", "3"),
        ("NIcDtEighteenNTestNotes", "150"),
        ("NIcDtEighteenNRankTraces", "100"),
        ("NIcDtEighteenNBootstrap", str(result["n_boot"])),
        ("NIcDtEighteenBootstrapSeed", str(result["seed"])),
        ("NIcDtEighteenDonorRecords", str(len(result["donor_checks"]))),
        ("NIcDtEighteenDistinctDonors", "150"),
        ("NIcDtEighteenSelectedDose", f"{result['stage_b']['selected_dose']:.2f}"),
    ]
    compute = compute_event(runtime)
    caps = runtime["caps"]
    for name, value, digits in (
        ("AicrGpuHours", compute["aicr_gpu_hours"], 6),
        ("LambdaGpuHours", compute["lambda_including_calibration_gpu_hours"], 6),
        ("CombinedGpuHours", compute["combined_gpu_hours"], 6),
        ("LambdaCostUsd", compute["lambda_including_calibration_estimated_cost_usd"], 2),
        ("TotalCapGpuHours", caps["total_gpu_hours"], 0),
        ("LambdaCapGpuHours", caps["lambda_gpu_hours"], 0),
        ("LambdaCapCostUsd", caps["lambda_cost_usd"], 2),
        ("RemainingGpuHours", caps["total_gpu_hours"] - compute["combined_gpu_hours"], 6),
        ("RemainingLambdaGpuHours", caps["lambda_gpu_hours"] - compute["lambda_including_calibration_gpu_hours"], 6),
        ("RemainingLambdaCostUsd", caps["lambda_cost_usd"] - compute["lambda_including_calibration_estimated_cost_usd"], 2),
        ("AicrJobs", compute["aicr_gpu_jobs_with_elapsed"], 0),
        ("LambdaManifests", compute["lambda_manifests_hash_and_content_verified"], 0),
    ):
        macros.append((f"NIcDtEighteen{name}", f"{value:.{digits}f}" if isinstance(value, float) else str(value)))

    for dose, dose_prefix in DOSES:
        block = result["doses"][dose]
        macros.append((f"{PREFIX}{dose_prefix}PrimaryRawP", f"{block['primary_holm']['p']:.4f}"))
        macros.append((f"{PREFIX}{dose_prefix}PrimaryHolmP", f"{block['primary_holm']['adjusted_p']:.4f}"))
        for contrast, stem, _ in CONTRASTS:
            data = block["contrasts"][contrast]
            prefix = f"{PREFIX}{dose_prefix}{stem}"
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
    for name, value in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    if len({name for name, _ in macros}) != len(macros):
        raise ValueError("duplicate macro")
    return lines, macros


def pci_mean(prefix, suffix):
    return rf"\pci{{\{prefix}Mean}}{{\{prefix}{suffix}Lo}}{{\{prefix}{suffix}Hi}}"


def pci_macro(prefix, suffix):
    return f"\\pci{{\\{prefix}{suffix}Mean}}{{\\{prefix}{suffix}Lo}}{{\\{prefix}{suffix}Hi}}"


def generate_stage_table():
    out = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers.py; do not edit by hand.",
        "\\begin{tabular}{@{}llllll@{}}",
        "\\toprule",
        r"$\lambda$ & contrast & note bootstrap & seed-level $t$ & seed $\times$ shared note & $\Delta$ corpus micro-F1 \\\\",
        "\\midrule",
    ]
    for dose, dose_prefix in DOSES:
        for _, stem, label in CONTRASTS:
            prefix = f"{PREFIX}{dose_prefix}{stem}"
            cells = [dose, label, pci_mean(prefix, ""), pci_mean(prefix, "Seed"),
                     pci_mean(prefix, "Two"), pci_macro(prefix, "Task")]
            out.append(" & ".join(cells) + " \\\\")
        if dose == "0.01":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    return out


def generate_diagnostics_table():
    out = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}ll cc c cccc@{}}",
        "\\toprule",
        r"$\lambda$ & contrast & raw nats & ratio of sums & range A/B & corr $<0$ A/B & KI $>0$ A/B & all $>0$ A/B & flip A/B \\\\",
        "\\midrule",
    ]
    for dose, dose_prefix in DOSES:
        for _, stem, label in CONTRASTS:
            prefix = f"{PREFIX}{dose_prefix}{stem}"
            cells = [dose, label, f"\\{prefix}RawMean", f"\\{prefix}RosMean",
                     f"\\{prefix}RangeA/\\{prefix}RangeB", f"\\{prefix}DonorNegA/\\{prefix}DonorNegB",
                     f"\\{prefix}KiPosA/\\{prefix}KiPosB", f"\\{prefix}AllPosA/\\{prefix}AllPosB",
                     f"\\{prefix}FlipA/\\{prefix}FlipB"]
            out.append(" & ".join(cells) + " \\\\")
        if dose == "0.01":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    return out


def generate_task_table():
    out = [
        "%% GENERATED FILE -- scripts/dt018/paper_numbers.py; do not edit by hand.",
        "\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}ll ccc cc@{}}",
        "\\toprule",
        r"$\lambda$ & contrast & mean-note F1 & seed-level $t$ & seed $\times$ shared note & valid A & valid B \\\\",
        "\\midrule",
    ]
    for dose, dose_prefix in DOSES:
        for _, stem, label in CONTRASTS:
            prefix = f"{PREFIX}{dose_prefix}{stem}"
            cells = [dose, label, pci_macro(prefix, "Note"), submacro_interval(prefix, "NoteSeed"),
                     submacro_interval(prefix, "NoteTwo"), f"\\{prefix}ValidA", f"\\{prefix}ValidB"]
            out.append(" & ".join(cells) + " \\\\")
        if dose == "0.01":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    return out


def submacro_interval(prefix, suffix):
    return f"[\\{prefix}{suffix}Lo, \\{prefix}{suffix}Hi]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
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
    (out / "numbers_dt018.tex").write_text("\n".join(macros) + "\n")
    (out / "tab_dt018_stage_a.tex").write_text("\n".join(stage) + "\n")
    (out / "tab_dt018_diagnostics.tex").write_text("\n".join(diagnostics) + "\n")
    (out / "tab_dt018_task_safety.tex").write_text("\n".join(task) + "\n")
    print(f"wrote DT-018 generated results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
