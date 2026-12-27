import json
from pathlib import Path

from scripts.dt016 import cross_manifest as CM
from scripts.dt016 import cross_read as CR
from test_dt016_m4_audit import write_cell


def test_cross_read_full_matrix(tmp_path):
    shared = tmp_path / "shared"
    cross = tmp_path / "cross"
    for row in CM.cells():
        write_cell(cross, row["output"].removeprefix("M6X-"), mismatch=True, prefix="M6X-")
    for seed in range(3):
        write_cell(shared, f"SmolLM3-3B__mech__s{seed}", mismatch=True)
        write_cell(shared, f"SmolLM3-3B__vanilla_bf16__s{seed}", mismatch=True)
    for row in CM.cells():
        target = shared / row["sets"]
        target.parent.mkdir(parents=True, exist_ok=True)
        heads = [f"L{i}H0" for i in range(40)]
        if row["ranking"] == "cot":
            heads[:4] = [f"L{i}H0" for i in range(40, 44)]
        elif row["ranking"] == "mistill":
            heads[:8] = [f"L{i}H0" for i in range(40, 48)]
        target.write_text(json.dumps({"P2C": {"ranking_contrast": heads}}))
    out = tmp_path / "B1_RESULT.json"
    assert CR.main(["--artifacts", str(shared), "--cross-artifacts", str(cross),
                    "--out", str(out), "--n-boot", "20"]) == 0
    result = json.loads(out.read_text())
    assert result["reading"]["ranking_robust"] is True
    assert result["reading"]["base"]["large"] is True
    assert result["reading"]["base"]["positive"] is True
    assert result["reading"]["cot"]["raw_supported"] is True
    assert result["reading"]["mistill"]["raw_supported"] is True
    assert result["top40_overlaps"]["0"]["base"]["cot"] == 36
    assert result["top40_overlaps"]["0"]["base"]["mistill"] == 32
    assert "n1" not in out.read_text()
    assert "/shared/" not in out.read_text() and "/cross/" not in out.read_text()
