from pathlib import Path

from scripts.dt017 import candidates as C


def test_attribution_source_root_matches_package_layout():
    source = Path(__file__).resolve().parents[1].joinpath("scripts/dt017/attribute_crossfit.py").read_text()
    assert 'Path(__file__).resolve().parents[2] / "src"' in source


def test_extra_candidates_are_disjoint_deterministic_and_bounded():
    base = [3, 1, 3, 2]
    a = C.with_extra(base, 10, 3, 7)
    b = C.with_extra(base, 10, 3, 7)
    assert a == b
    assert len(a) == 6 and len(set(a)) == 6
    assert set(a[:3]) == {1, 2, 3}
    assert not set(a[3:]) & {1, 2, 3}
    assert C.with_extra(base, 10, 0, 7) == [3, 1, 2]
    assert C.with_extra([0, 1], 2, 4, 7) == [0, 1]
