import json
from pathlib import Path

from scripts.dt016 import check_smoke as C


def write_cell(root: Path, delta=0.0, forbidden=False):
    root.mkdir(parents=True)
    (root / "pass2.done").write_text("ok")
    rows = [
        {"event": 0, "kind": "P2C", "config": "clean", "margin": 3.0},
        {"event": 0, "kind": "P2C", "config": "corr", "margin": -1.0},
        {"event": 0, "kind": "P2C", "config": "all", "margin": 2.5},
        {"event": 0, "kind": "P2C", "config": "ki_global", "k": 40, "margin": 1.0 + delta},
    ]
    if forbidden:
        rows.append({"event": 0, "kind": "P2C", "config": "nec_global", "k": 40, "margin": 0.0})
    (root / "patch2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_smoke_passes_and_omits_note_ids(tmp_path):
    write_cell(tmp_path / "full" / "private-note")
    write_cell(tmp_path / "cross" / "private-note", delta=1e-6)
    out = tmp_path / "result.json"
    assert C.main(["--full", str(tmp_path / "full"), "--cross", str(tmp_path / "cross"),
                   "--out", str(out), "--full-seconds", "4", "--cross-seconds", "2"]) == 0
    result = json.loads(out.read_text())
    assert result["pass"] and result["records"] == 4 and result["full_seconds"] == 4 and result["cross_seconds"] == 2
    assert abs(result["max_abs_difference"] - 1e-6) < 1e-12
    assert "private-note" not in out.read_text()


def test_smoke_rejects_tolerance_and_forbidden_records(tmp_path):
    write_cell(tmp_path / "full" / "private-note")
    write_cell(tmp_path / "cross" / "private-note", delta=1e-3)
    assert C.main(["--full", str(tmp_path / "full"), "--cross", str(tmp_path / "cross"),
                   "--out", str(tmp_path / "result.json")]) == 2
    write_cell(tmp_path / "cross2" / "private-note", forbidden=True)
    try:
        C.main(["--full", str(tmp_path / "full"), "--cross", str(tmp_path / "cross2"),
                "--out", str(tmp_path / "result2.json")])
    except SystemExit as exc:
        assert "forbidden" in str(exc)
    else:
        raise AssertionError("forbidden restricted records were accepted")
