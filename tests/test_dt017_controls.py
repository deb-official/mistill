from pathlib import Path

from scripts.dt017.controls import control_rng


def test_crossfit_control_names_cover_both_rankings_and_two_draws():
    source = Path(__file__).resolve().parents[1].joinpath("scripts/dt017/knockin_crossfit.py").read_text()
    for name in ("random_0", "random_1", "lmrandom_0", "lmrandom_1", "random_tn_", "lmrandom_tn_"):
        assert name in source
    assert "control_rng(ex" in source


def test_full_identifier_control_streams_avoid_suffix_collision():
    a = control_rng("mimic_001_nodx", 0).integers(0, 1_000_000, size=8)
    b = control_rng("mimic_002_nodx", 0).integers(0, 1_000_000, size=8)
    assert (a != b).any()
    assert (a == control_rng("mimic_001_nodx", 0).integers(0, 1_000_000, size=8)).all()
    assert (a != control_rng("mimic_001_nodx", 1).integers(0, 1_000_000, size=8)).any()
