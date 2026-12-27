import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/dt018"))
import read_stage_a as R  # noqa: E402


def test_holm_and_note_p():
    adjusted = R.holm([{"lambda": "0.01", "p": 0.04}, {"lambda": "0.03", "p": 0.01}])
    assert adjusted == {"0.03": 0.02, "0.01": 0.04}
    with pytest.raises(ValueError):
        R.holm([{"lambda": "0.01", "p": None}])
    positive = [{40: {"common": {"normalized": {f"n{i}": (1.2 + seed * 0.01, 0.8) for i in range(30)}}}} for seed in range(3)]
    mixed = [{40: {"common": {"normalized": {f"n{i}": (1.0 if i % 2 else 0.6, 0.8) for i in range(30)}}}} for _ in range(3)]
    assert R.note_p(positive, 1000, 0) < 0.05
    assert R.note_p(mixed, 1000, 0) > 0.05


def test_donor_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "DOSES", ("0.01",))
    monkeypatch.setattr(R, "ARMS", ("full",))
    manifest = tmp_path / "manifest.jsonl"
    rows = [{"example_id": f"n{i}", "subject_id": i, "split": "test"} for i in range(150)]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    artifacts = tmp_path / "artifacts"
    for arm in ("full", "cot"):
        for seed in range(3):
            root = artifacts / f"M6-{R.run_name(arm, '0.01', seed)}"
            for i in range(150):
                note = root / f"n{i}"
                note.mkdir(parents=True)
                (note / "pass2.done").touch()
                (note / "meta2.json").write_text(json.dumps({"example_id": f"n{i}", "donor": f"n{(i + 1) % 150}"}))
    report = R.donor_report(artifacts, manifest)
    assert len(report) == 6 and all(row["patient_disjoint"] and row["notes"] == 150 for row in report.values())
    bad = artifacts / f"M6-{R.run_name('full', '0.01', 0)}" / "n0" / "meta2.json"
    bad.write_text(json.dumps({"example_id": "n0", "donor": "n0"}))
    with pytest.raises(ValueError, match="shares a patient"):
        R.donor_report(artifacts, manifest)


def eval_seed(tmp_path, arm, seed, improvement):
    directory = tmp_path / arm / str(seed)
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps({"answer_valid_rate": 0.8 + improvement}))
    n = 150
    return {"dir": str(directory), "ids": [f"n{i}" for i in range(n)], "tp": np.full(n, 1.0 + improvement),
            "np": np.full(n, 2.0), "ng": np.full(n, 2.0), "f1_note": np.full(n, 0.5 + improvement)}


def test_task_and_selection_inputs(tmp_path, monkeypatch):
    evals = {}
    for arm in ("dt018_full_fp32_l0.01", "dt018_aattn_fp32_l0.01", "vanilla"):
        improvement = 0.1 if arm.startswith("dt018_full") else 0.0
        evals[(R.STUDENT, arm)] = {seed: eval_seed(tmp_path, arm, seed, improvement) for seed in range(3)}
    task = R.task_block(evals, "full", "cot", "0.01", 100, 0)
    assert task["corpus_micro_f1"]["delta"] > 0 and task["mean_note_f1"]["mean"] == pytest.approx(0.1)
    assert task["valid_answer_rate"]["A"] == pytest.approx(0.9)
    normalized = {"mean": 0.12}
    contrasts = {"full|aattn": {"ks": {"40": {"populations": {"common": {"metrics": {"normalized": normalized}}}}}},
                 "full|cot": {"ks": {"40": {"populations": {"common": {"metrics": {"normalized": normalized}}}}},
                              "task": {"corpus_micro_f1": {"delta": -0.01}}}}
    monkeypatch.setattr(R, "DOSES", ("0.01",))
    rows = R.selection_rows({"0.01": {"contrasts": contrasts}}, {"0.01": 0.02})
    assert rows == [{"lambda": 0.01, "gain_over_cot": 0.12, "gain_over_aattn": 0.12,
                     "aattn_holm_p": 0.02, "task_micro_f1_diff": -0.01}]
