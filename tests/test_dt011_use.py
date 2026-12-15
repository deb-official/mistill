"""DT-011-USE Part A helpers (PLAN/DT-011-USE.md §2): AP, R@3, the random-order AP, BM25, window ids, gold windows."""
import itertools, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dt011"))
pytest.importorskip("torch")
import use_localize as U  # noqa: E402


def test_ap_perfect_and_worst():
    assert U.average_precision([3, 2, 1, 0], [0, 1]) == 1.0
    assert U.average_precision([0, 1, 2, 3], [0]) == pytest.approx(1 / 4)
    assert U.average_precision([1, 1], [0, 1]) is None          # every window gold: no ranking
    assert U.average_precision([1, 2], []) is None


def test_ap_ties_break_by_index():
    assert U.average_precision([1, 1, 1], [2]) == pytest.approx(1 / 3)


def test_recall_at_3():
    assert U.recall_at([5, 4, 3, 2, 1], [0, 4]) == pytest.approx(1 / 2)
    assert U.recall_at([5, 4, 3, 2, 1], [0]) == 1.0


@pytest.mark.parametrize("n,g", [(4, 1), (5, 2), (6, 3)])
def test_random_ap_is_the_mean_over_all_orders(n, g):
    gold = list(range(g))
    aps = []
    for perm in itertools.permutations(range(n)):
        scores = [0] * n
        for rank, i in enumerate(perm):
            scores[i] = n - rank
        aps.append(U.average_precision(scores, gold))
    assert U.random_ap(n, g) == pytest.approx(np.mean(aps))


def test_bm25_prefers_matching_window():
    s = U.bm25("acute kidney injury", ["patient has acute kidney injury today", "no pain reported", "kidney stones"])
    assert s[0] > s[2] > s[1] == 0


def test_window_ids_and_gold_windows():
    offs = [(0, 2), (2, 5), (5, 9), (9, 12), (12, 12)]           # chat-text coordinates; p0 = 2
    wid = U.window_token_ids(offs, 2, [(0, 3), (3, 10)])
    assert wid.tolist() == [-1, 0, 1, 1, -1]
    assert U.gold_windows([(0, 3), (3, 10)], 1, [(3, 4)]) == [1]
    assert U.gold_windows([(0, 3), (3, 10)], 1, [(1, 3)]) == [0, 1]
