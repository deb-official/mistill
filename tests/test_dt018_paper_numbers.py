import json
import re
from pathlib import Path

import pytest

from scripts.dt018 import paper_numbers as P


def test_dt018_generated_results_cover_all_contrasts_and_endpoints(tmp_path):
    root = Path(__file__).resolve().parents[1]
    aggregate = root / "results/DT-018_STAGE_A.json"
    runtime = root / "results/DT-018_STAGE_A_RUNTIME.json"
    assert P.main(["--input", str(aggregate), "--runtime", str(runtime), "--out-dir", str(tmp_path)]) == 0
    text = (tmp_path / "numbers_dt018.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", text)
    assert len(names) == len(set(names))
    assert "\\newcommand{\\NIcDtEighteenSelectedDose}{0.01}" in text
    assert "\\newcommand{\\NIcDtEighteenDonorRecords}{27}" in text
    assert "\\newcommand{\\NIcDtEighteenAicrGpuHours}{113.496944}" in text
    assert "\\newcommand{\\NIcDtEighteenCombinedGpuHours}{261.085054}" in text
    assert "\\newcommand{\\NIcDtEighteenLZeroThreeEventCotRawMean}{\\ensuremath{-}0.1959}" in text
    assert "\\newcommand{\\NIcDtEighteenLZeroOneFullCotTaskMean}{+0.0139}" in text
    assert "\\newcommand{\\NIcDtEighteenLZeroOneFullAattnValidA}{0.604}" in text
    for filename in ("tab_dt018_stage_a.tex", "tab_dt018_diagnostics.tex", "tab_dt018_task_safety.tex"):
        table = (tmp_path / filename).read_text()
        assert table.count("\\\\") >= 14
        assert "FullAattn" in table
        assert "LZeroThreeEventCot" in table
    assert "\\pci{\\NIcDtEighteenLZeroOneFullAattnMean}{\\NIcDtEighteenLZeroOneFullAattnLo}{\\NIcDtEighteenLZeroOneFullAattnHi}" in (tmp_path / "tab_dt018_stage_a.tex").read_text()
    for path in tmp_path.iterdir():
        content = path.read_text()
        assert "/scratch/" not in content and "mimic_" not in content and "saharoy" not in content


def test_dt018_generator_rejects_missing_reconciliation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runtime = json.loads((root / "results/DT-018_STAGE_A_RUNTIME.json").read_text())
    runtime["events"] = [event for event in runtime["events"] if event.get("event") != "stage_a_audit_reconciled"]
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps(runtime))
    with pytest.raises(ValueError, match="reconciled compute event"):
        P.compute_event(runtime)
