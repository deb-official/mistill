import json
import re
from pathlib import Path

from scripts.dt018 import paper_numbers_stage_b as P


def fixture(tmp_path):
    root = Path(__file__).resolve().parents[1]
    stage_a = json.loads((root / "results/DT-018_STAGE_A.json").read_text())
    dose = stage_a["doses"]["0.01"]
    primary = dose["contrasts"]["full|aattn"]["ks"]["40"]["populations"]["common"]["metrics"]["normalized"]
    task = dose["contrasts"]["full|cot"]["task"]["corpus_micro_f1"]
    result = {
        "format": "dt018_stage_b_v1",
        "status": "confirmatory",
        "selected_dose": 0.01,
        "n_boot": 10000,
        "seed": 0,
        "donor_checks": dict(list(stage_a["donor_checks"].items())[:15]),
        "doses": {"0.01": {"contrasts": dose["contrasts"]}},
        "confirmation": {
            "primary": {"mean": primary["mean"], "note_bootstrap_p": dose["primary_holm"]["p"]},
            "task_non_inferiority": {"margin": -0.02, "delta": task["delta"], "ci_lo": task["ci_lo"],
                                     "ci_hi": task["ci_hi"], "pass": task["ci_lo"] > -0.02},
        },
        "cohort": {
            "PASS": True,
            "final_notes": 150,
            "patient_disjoint_from_prior_partitions": True,
            "trace_quality": {"quality_excluded": 3},
            "candidate_screen": {
                "candidate_notes": 180,
                "screen": {"raw_rows": 20000, "test_split_rows": 15000, "eligible_pool_rows": 14277,
                           "excluded_prior_patient_rows": 2179, "available_rows": 12098, "available_patients": 12098},
                "prior_exclusions": {"counts": {"training": 493, "validation": 100, "current_test": 150}},
            },
        },
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(result))
    runtime = json.loads((root / "results/DT-018_STAGE_B_RUNTIME.json").read_text())
    runtime["status"] = "complete"
    runtime["lock"]["verified"] = True
    runtime["events"].append({
        "event": "stage_b_compute_final", "stage_b_complete": True,
        "aicr_gpu_hours": 70.0, "lambda_including_calibration_gpu_hours": 147.588110,
        "combined_gpu_hours": 331.085054, "lambda_including_calibration_estimated_cost_usd": 559.35,
        "active_aicr_jobs": 0, "lambda_billing_instances": 0,
    })
    runtime_path = tmp_path / "runtime.json"
    runtime_path.write_text(json.dumps(runtime))
    return result_path, runtime_path


def test_stage_b_generated_results_cover_all_contrasts_and_cohort(tmp_path):
    result, runtime = fixture(tmp_path)
    assert P.main(["--input", str(result), "--runtime", str(runtime), "--out-dir", str(tmp_path)]) == 0
    text = (tmp_path / "numbers_dt018b.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", text)
    assert len(names) == len(set(names))
    assert "\\newcommand{\\NIcDtEighteenBNCells}{15}" in text
    assert "\\newcommand{\\NIcDtEighteenBCandidateNotes}{180}" in text
    assert "\\newcommand{\\NIcDtEighteenBEligiblePool}{14277}" in text
    assert "\\newcommand{\\NIcDtEighteenBStageBAicrGpuHours}{70.000000}" in text
    assert "\\newcommand{\\NIcDtEighteenBNewLambdaGpuHours}{0.000000}" in text
    for filename in ("tab_dt018_stage_b.tex", "tab_dt018b_diagnostics.tex", "tab_dt018b_task_safety.tex"):
        table = (tmp_path / filename).read_text()
        assert table.count("\\\\") >= 7
        assert "FullAattn" in table
        assert "EventCot" in table
        assert "LZeroThree" not in table
    for filename in ("numbers_dt018b.tex", "tab_dt018_stage_b.tex", "tab_dt018b_diagnostics.tex", "tab_dt018b_task_safety.tex"):
        content = (tmp_path / filename).read_text()
        assert "/scratch/" not in content and "mimic_" not in content and "saharoy" not in content
