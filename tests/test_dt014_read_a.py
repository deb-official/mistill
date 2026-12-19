"""DT-014 PLAN §A.3 amendment 1: a Qwen3-4B move counts only if it also holds against the legacy-key control."""
import importlib.util, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("read_a", R / "scripts" / "dt014" / "read_a.py")
ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)


def test_moved_rule():
    assert ra.moved({"point": 0.05, "lo": 0.01, "hi": 0.09}, 0.02) == "MOVED_UP"
    assert ra.moved({"point": -0.05, "lo": -0.09, "hi": -0.01}, 0.02) == "MOVED_DOWN"
    assert ra.moved({"point": 0.015, "lo": 0.01, "hi": 0.02}, 0.02) == "NOT_MOVED"      # inside eps
    assert ra.moved({"point": 0.05, "lo": -0.01, "hi": 0.09}, 0.02) == "NOT_MOVED"      # interval covers 0


def test_both_needs_the_control():
    assert ra.both("MOVED_UP", "MOVED_UP") == "MOVED_UP"
    assert ra.both("MOVED_DOWN", "MOVED_DOWN") == "MOVED_DOWN"
    assert ra.both("MOVED_UP", "NOT_MOVED") == "NOT_MOVED"       # rerun noise explains it
    assert ra.both("NOT_MOVED", "MOVED_UP") == "NOT_MOVED"
    assert ra.both("MOVED_UP", "MOVED_DOWN") == "NOT_MOVED"      # signs disagree
    assert ra.both("MISSING", "MOVED_UP") == "MISSING"
    assert ra.CONTROLLED == ("Qwen3-4B",)
