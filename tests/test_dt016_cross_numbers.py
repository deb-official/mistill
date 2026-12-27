from pathlib import Path

from scripts.dt016 import cross_numbers as C


def test_cross_numbers_emit_fixed_ranking_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert C.main(["--input", str(root / "results/DT-016_CROSS_B1.json"), "--out-dir", str(tmp_path)]) == 0
    macros = (tmp_path / "numbers_dt016_cross.tex").read_text()
    assert "\\newcommand{\\NIcXvalBaseMean}{+0.063}" in macros
    assert "\\newcommand{\\NIcXvalCoTMean}{+0.060}" in macros
    assert "\\newcommand{\\NIcXvalMistillMean}{+0.120}" in macros
    assert "\\newcommand{\\NIcXvalBaseRaw}{+0.487}" in macros
    assert "\\newcommand{\\NIcXvalBaseCoTOverlapSZero}{36}" in macros
    assert "OverlapS0" not in macros
    assert "mimic_" not in macros
    table = (tmp_path / "tab_dt016_cross.tex").read_text()
    assert "untrained-base ranking" in table and "MISTILL ranking" in table
    summary = (tmp_path / "DT-016_CROSS_B1.md").read_text()
    assert "positive = true" in summary and "large = false" in summary
