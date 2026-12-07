"""The LAS note-only cache is per simulator (scripts/las_simulator.py note_only_cache; bug found 2026-10-13: DT-002's
simulator read DT-000's cache because both live in a dir named las_sim)."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import las_simulator as las  # noqa: E402  (imports torch / transformers: run in envs/mistill)


def test_dt000_keeps_its_legacy_cache(tmp_path):
    (tmp_path / "las_note_only_las_sim.json").write_text(json.dumps({"ex1": ["A00"]}))
    f, c = las.note_only_cache(tmp_path, "/x/artifacts/DT-000/las_sim/final")
    assert f.name == "las_note_only_las_sim.json" and c["ex1"] == ["A00"] and c["__simulator__"] == "DT-000/las_sim"


def test_another_simulator_never_reads_dt000s_cache(tmp_path):
    (tmp_path / "las_note_only_las_sim.json").write_text(json.dumps({"ex1": ["A00"]}))
    f, c = las.note_only_cache(tmp_path, "/x/artifacts/DT-002/las_sim/final")
    assert f.name == "las_note_only_DT-002_las_sim.json" and "ex1" not in c and c["__simulator__"] == "DT-002/las_sim"


def test_a_cache_written_by_another_simulator_is_refused(tmp_path):
    (tmp_path / "las_note_only_DT-002_las_sim.json").write_text(json.dumps({"__simulator__": "DT-009/las_sim", "ex1": []}))
    try:
        las.note_only_cache(tmp_path, "/x/artifacts/DT-002/las_sim/final")
    except ValueError:
        return
    raise AssertionError("a cache tagged with another simulator was accepted")


if __name__ == "__main__":       # envs/mistill has no pytest: python tests/test_las_cache.py
    import tempfile
    for name, fn in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]:
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
        print("ok", name)
