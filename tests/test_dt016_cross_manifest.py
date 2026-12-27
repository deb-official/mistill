from pathlib import Path

from scripts.dt016 import cross_manifest as C


def test_launchers_scope_test_and_checkpoint_roots():
    root = Path(__file__).resolve().parents[1]
    for name in ("run_cross_aicr.sh", "smoke_aicr.sh"):
        assert '--split "${SPLIT:-test}"' in (root / "scripts/dt016" / name).read_text()
    driver = (root / "scripts/dt016/submit_cross_aicr.sh").read_text()
    assert 'dt012_boxB) export DT016_MODEL="${DT016_BOXB_ARTIFACTS:?set DT016_BOXB_ARTIFACTS}/$MODEL" ;;' in driver


def test_b1_manifest_has_twelve_unique_off_diagonal_cells(tmp_path):
    rows = C.cells()
    assert len(rows) == 12
    assert len({r["output"] for r in rows}) == 12
    assert len({(r["checkpoint"], r["ranking"]) for r in rows}) == 12
    assert [r["index"] for r in rows] == list(range(12))
    for seed in range(3):
        group = [r for r in rows if r["seed"] == seed]
        assert len(group) == 4
        for row in group:
            expected_root = "dt012_boxB" if row["checkpoint"].startswith("SmolLM3-3B__vanilla_bf16") and seed in (1, 2) else "shared"
            assert row["model_root"] == expected_root
        assert {(r["checkpoint"], r["ranking"]) for r in group} == {
            (f"SmolLM3-3B__mech__s{seed}", "base"),
            (f"SmolLM3-3B__mech__s{seed}", "cot"),
            (f"SmolLM3-3B__vanilla_bf16__s{seed}", "base"),
            (f"SmolLM3-3B__vanilla_bf16__s{seed}", "mistill"),
        }
    out = tmp_path / "manifest.json"
    assert C.main(["emit", "--out", str(out)]) == 0
    row = C.main(["cell", "--manifest", str(out), "--index", "0"])
    assert row == 0
