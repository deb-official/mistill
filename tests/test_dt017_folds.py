import json
from pathlib import Path

from scripts.dt017 import folds as F


def row(example):
    return {"example_id": example, "gold": []}


def test_patient_folds_and_donors_stay_disjoint(tmp_path):
    data = tmp_path / "data"
    stored = tmp_path / "stored"
    names = [f"mimic_{i:03d}_nodx" for i in range(4)] + ["mimic_000_full", "mimic_001_full"]
    (data).mkdir()
    (data / "inventory.json").write_text("[]")
    (data / "manifest.jsonl").write_text("".join(json.dumps(row(name)) + "\n" for name in names))
    for i, name in enumerate(names):
        (stored / name).mkdir(parents=True)
        kinds = ["P1", "P2", "P2C"]
        (stored / name / "events.jsonl").write_text("".join(json.dumps({"kind": kind}) + "\n" for kind in kinds))
    public = F.build(data, stored, tmp_path / "out", seed=0)
    fold = json.loads((tmp_path / "out/internal/assignments.json").read_text())
    assert fold["mimic_000_nodx"] == fold["mimic_000_full"]
    assert fold["mimic_001_nodx"] == fold["mimic_001_full"]
    assert public["patients"] == 4 and public["traces"] == 6
    assert (tmp_path / "out/data/foldA/inventory.json").is_symlink()
    assert "mimic_" not in (tmp_path / "out/public_folds.json").read_text()
    primary = json.loads((tmp_path / "out/internal/donor_primary.json").read_text())
    for source, target in primary.items():
        assert F.patient_id(source) != F.patient_id(target)
        assert fold[source] == fold[target]
    same = json.loads((tmp_path / "out/internal/donor_same_kind.json").read_text())
    for kind, mapping in same.items():
        for source, target in mapping.items():
            assert F.patient_id(source) != F.patient_id(target)
            assert fold[source] == fold[target]
            kinds = [json.loads(line)["kind"] for line in (stored / target / "events.jsonl").read_text().splitlines()]
            assert kind in kinds
    F.build(data, stored, tmp_path / "out", seed=0)


def test_no_eligible_donor_raises():
    with pytest.raises(ValueError):
        F.donor_for([row("mimic_000_nodx")], 0, "P2C", {"mimic_000_nodx": {"P1"}})


import pytest
