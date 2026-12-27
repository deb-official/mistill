"""ICML round 2 reader (scripts/icml_r2/read_r2.py), amendment 6 of PLAN/ICML-R2-ZERO-GPU-READS.md: the seed x note
bootstrap draws ONE note index set per replicate, shared by every drawn seed pair, with the pairs aligned by note id.

What is checked (synthetic numbers, no data):
  - identical seed pairs: the seed x note interval equals the note bootstrap of one pair (the old per-pair draws
    shrank it by about 1/sqrt(pairs));
  - alignment by note id: the interval does not depend on the order in which a pair lists its notes;
  - a pair missing a note is averaged over the drawn notes it has;
  - the payload path (corpus micro-F1) uses one index set for every pair and refuses payloads on different note counts.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "icml_r2")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import read_r2 as R  # noqa: E402


def _notes(n=120, seed=1):
    v = np.random.default_rng(seed).normal(0.1, 1.0, n)
    return {f"note{i:03d}": float(x) for i, x in enumerate(v)}


def test_identical_pairs_match_the_note_bootstrap():
    d = _notes()
    lo, hi = R.two_level([d, d, d], np.random.default_rng(0))
    _, blo, bhi = R.boot1(np.array(list(d.values())), np.random.default_rng(0))
    assert abs((hi - lo) - (bhi - blo)) / (bhi - blo) < 0.05
    # the pre-amendment draw (independent notes per pair) is about sqrt(3) narrower
    old = np.empty(R.B); rng = np.random.default_rng(0); x = np.array(list(d.values()))
    for b in range(R.B):
        js = rng.integers(0, 3, 3)
        old[b] = np.mean([x[rng.integers(0, len(x), len(x))].mean() for _ in js])
    assert (hi - lo) / (np.percentile(old, 97.5) - np.percentile(old, 2.5)) > 1.5


def test_aligned_by_note_id_not_by_position():
    a, b = _notes(seed=1), _notes(seed=2)
    rev = dict(reversed(list(b.items())))
    assert R.two_level([a, b], np.random.default_rng(0)) == R.two_level([a, rev], np.random.default_rng(0))


def test_missing_note_is_skipped():
    a, b = _notes(seed=1), _notes(seed=2)
    b.pop("note005")
    lo, hi = R.two_level([a, b], np.random.default_rng(0))
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi


def test_payload_path_shares_the_index_set():
    n = 50
    x = np.random.default_rng(3).normal(size=n)
    seen = []

    def stat(p, idx):
        seen.append(idx.copy())
        return float(p["v"][idx].mean())

    R_B = R.B
    try:
        R.B = 4
        R.two_level([dict(n=n, v=x), dict(n=n, v=x)], np.random.default_rng(0), stat=stat)
    finally:
        R.B = R_B
    for b in range(4):
        assert np.array_equal(seen[2 * b], seen[2 * b + 1])
    with pytest.raises(SystemExit):
        R.two_level([dict(n=n, v=x), dict(n=n - 1, v=x[:-1])], np.random.default_rng(0), stat=stat)
