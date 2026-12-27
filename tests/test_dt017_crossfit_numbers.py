import re
from pathlib import Path

from scripts.dt017 import crossfit_numbers as C


def test_crossfit_numbers_have_unique_macros_and_expected_values(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert C.main(["--input", str(root / "results/DT-017_PRIMARY.json"), "--out-dir", str(tmp_path)]) == 0
    text = (tmp_path / "numbers_dt017.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", text)
    assert len(names) == len(set(names))
    assert "\\newcommand{\\NIcTcfPTwoCKiKEight}{+0.696}" in text
    assert "\\newcommand{\\NIcTcfPTwoCNecKEight}{+0.499}" in text
    assert "\\newcommand{\\NIcTcfPOneKiKEightRef}{+0.305}" in text
    assert "mimic_" not in text
    table = (tmp_path / "tab_dt017_crossfit.tex").read_text()
    assert table.count(" & yes \\\\") == 6
    assert "\\pci{+0.671}{+0.635}{+0.707}" in table
