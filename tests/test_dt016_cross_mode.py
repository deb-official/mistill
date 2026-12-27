"""DT-016 restricted knock-in mode, without model weights."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.dt016 import cross_mode as C


def test_global_only_is_minimal_and_does_not_draw():
    rng = np.random.default_rng(4)
    before = rng.bit_generator.state
    sets = C.event_sets(np.arange(1600), (40,), 1600, rng, True, False, None)
    assert list(sets) == [40]
    assert list(sets[40]) == ["global"]
    assert np.array_equal(sets[40]["global"], np.arange(40))
    assert rng.bit_generator.state == before


def test_full_mode_preserves_source_sets_and_rng_order():
    G = np.arange(1600)
    bins = (3, 8, 40)
    rng = np.random.default_rng(7)
    expected = {
        k: {"global": G[:k], "local": G[::-1][:k], "random": rng.choice(1600, size=k, replace=False), "bottom": G[-k:]}
        for k in bins
    }
    got = C.event_sets(G, bins, 1600, np.random.default_rng(7), False, True, G[::-1])
    for k in bins:
        assert set(got[k]) == {"global", "local", "random", "bottom"}
        for name in got[k]:
            assert np.array_equal(got[k][name], expected[k][name])


def test_global_only_argument_guards():
    with pytest.raises(SystemExit, match="no-attr"):
        C.check_cross_args(SimpleNamespace(global_ki_only=True, no_attr=False), (40,))
    with pytest.raises(SystemExit, match="bins 40"):
        C.check_cross_args(SimpleNamespace(global_ki_only=True, no_attr=True), (8, 40))
    C.check_cross_args(SimpleNamespace(global_ki_only=True, no_attr=True), (40,))
    C.check_cross_args(SimpleNamespace(global_ki_only=False, no_attr=False), (3, 8, 40, 100))
