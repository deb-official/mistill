import json
from pathlib import Path

from scripts.dt017 import check_smoke as C


def write_old(root: Path):
    root.mkdir(parents=True)
    rows = [{"event": 0, "config": "clean", "margin": 2.0}, {"event": 0, "config": "corr", "margin": -1.0}]
    (root / "patch2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_new(root: Path, donor: str):
    root.mkdir(parents=True)
    rows = [
        {"event": 0, "config": "clean", "margin": 2.01},
        {"event": 0, "config": "corr", "margin": -1.0, "donor": donor},
        {"event": 0, "config": "nec_all_global", "margin": 1.0},
        {"event": 0, "config": "nec_all_lmrandom_0", "margin": 1.0},
        {"event": 0, "config": "nec_trace_global", "margin": 1.0},
        {"event": 0, "config": "nec_res_global", "margin": 1.0},
        {"event": 0, "config": "ki_global", "margin": 1.0},
        {"event": 0, "config": "ki_lmrandom_0", "margin": 1.0},
    ]
    (root / "pass_e.done").write_text("ok")
    (root / "patch_e.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_smoke_passes_with_disjoint_donor_and_controls(tmp_path):
    write_old(tmp_path / "stored/mimic_000_nodx")
    write_new(tmp_path / "new/mimic_000_nodx", "mimic_001_full")
    out = tmp_path / "result.json"
    assert C.main(["--new", str(tmp_path / "new"), "--stored", str(tmp_path / "stored"), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["pass"] and result["donor_patient_disjoint"]
    assert "mimic_" not in out.read_text()


def test_smoke_rejects_same_patient_donor(tmp_path):
    write_old(tmp_path / "stored/mimic_000_nodx")
    write_new(tmp_path / "new/mimic_000_nodx", "mimic_000_full")
    assert C.main(["--new", str(tmp_path / "new"), "--stored", str(tmp_path / "stored"),
                   "--out", str(tmp_path / "result.json")]) == 2
