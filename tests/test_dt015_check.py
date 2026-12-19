"""DT-015 amendment 3: placebo.py check accepts a whole moved row-key group and refuses a key shared by two groups.
(A new file: tests/test_dt015.py is under LOCK_E, rule 74.)"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt015"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import placebo as PL  # noqa: E402


def rec(rows, keys):
    n = len(rows)
    p = torch.full((n, 4), 0.25)
    return {"phases": {"P2": {"rows": rows, "keys": keys, "p": p, "m": torch.zeros(n), "c": torch.zeros(n)}}}


def test_check_accepts_a_moved_duplicate_group_and_refuses_a_merged_key():
    ka, kb = ("code", "A", 0, 10, 0), ("code", "B", 0, 20, 0)
    rk = rec([(10, "x", 0, 0), (10, "x", 1, 0), (20, "x", 2, 0)], [ka, ka, kb])
    # the A group (two events, one key) moved whole to 50, B to 60: keys carry the new anchors
    ka2, kb2 = ("code", "A", 0, 50, 0), ("code", "B", 0, 60, 0)
    ok = PL.check_pair(rk, rec([(50, "x", 0, 0), (50, "x", 1, 0), (60, "x", 2, 0)], [ka2, ka2, kb2]))
    assert ok["ok"], ok["why"]
    # the A group split across two positions: one key each, multiplicities 1,1,1 differ from 1,2
    split = PL.check_pair(rk, rec([(50, "x", 0, 0), (51, "x", 1, 0), (60, "x", 2, 0)],
                                  [ka2, ("code", "A", 0, 51, 0), kb2]))
    assert not split["ok"]
    # three rows on one key (two groups merged): refused
    merged = PL.check_pair(rk, rec([(50, "x", 0, 0), (50, "x", 1, 0), (50, "x", 2, 0)], [ka2, ka2, ka2]))
    assert not merged["ok"]
