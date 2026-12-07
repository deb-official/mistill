"""The DT-006 Stage 1 regime check (scripts/dt006/ef8b_regime.py) on synthetic per-case tables: the seed pooling per case, the
accepted-only case set, the bar (>= 0.25 AND the interval above 0.17), and the refusals. No enclave data, no text."""
import csv, json, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dt006" / "ef8b_regime.py"
LED = ("case_id", "A", "B", "decision", "reason_code", "date")


def make(tmp, arms, n=12, rejected=1):
    """arms: {name: [follow_flipped per accepted case]}; follow_original = 0.5 throughout; one rejected case in the ledger."""
    ids = [f"efc_test_{i:03d}__A{i}__B{i}" for i in range(n + rejected)]
    (tmp / "cases.jsonl").write_text("".join(json.dumps({"case_id": c, "patient": f"p{i}"}) + "\n" for i, c in enumerate(ids)))
    with open(tmp / "ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LED); w.writeheader()
        for i, c in enumerate(ids):
            w.writerow({"case_id": c, "A": "A", "B": "B", "decision": "accept" if i < n else "reject", "reason_code": "", "date": "2026-10-30"})
    behav = {a: {"summary": {}, "cases": {ids[i]: {"follow_flipped": v, "follow_original": 0.5} for i, v in enumerate(vals)}}
             for a, vals in arms.items()}
    (tmp / "read_ef.json").write_text(json.dumps({"behavioural": behav}))


def run(tmp, groups, regime="m8"):
    cmd = [sys.executable, str(SCRIPT), "--read", str(tmp / "read_ef.json"), "--cases", str(tmp / "cases.jsonl"), "--ledger",
           str(tmp / "ledger.csv"), "--out", str(tmp / "regime.json"), "--md", str(tmp / "regime.md")]
    for g in groups:
        cmd += ["--group", g]
    if regime:
        cmd += ["--regime-group", regime]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p, (json.loads((tmp / "regime.json").read_text()) if p.returncode == 0 else None)


def test_pooling_is_the_per_case_seed_mean(tmp_path):
    s0 = [0.25, 0.5, 0.75, 0.0] * 3; s1 = [0.75, 0.5, 0.25, 0.5] * 3          # per-case means 0.5, 0.5, 0.5, 0.25
    make(tmp_path, {"m_s0": s0, "m_s1": s1})
    p, r = run(tmp_path, ["m8=m_s0,m_s1"])
    assert p.returncode == 0, p.stderr
    g = r["groups"]["m8"]
    assert g["follow_flipped"]["mean"] == pytest.approx(sum((a + b) / 2 for a, b in zip(s0, s1)) / 12)
    assert g["per_arm"]["m_s0"]["follow_flipped"]["mean"] == pytest.approx(sum(s0) / 12)
    assert g["follow_flipped"]["n_cases"] == 12 and r["n_cases"] == 12          # the rejected case is out
    assert g["follow_original"]["mean"] == pytest.approx(0.5)


def test_bar_pass_and_both_fail_modes(tmp_path):
    make(tmp_path, {"m_s0": [0.5] * 12, "m_s1": [0.5] * 12})                   # 0.5 [0.5, 0.5] -> PASS
    assert run(tmp_path, ["m8=m_s0,m_s1"])[1]["regime"]["pass"] is True
    make(tmp_path, {"m_s0": [0.2] * 12, "m_s1": [0.2] * 12})                   # below the bar
    assert run(tmp_path, ["m8=m_s0,m_s1"])[1]["regime"]["pass"] is False
    make(tmp_path, {"m_s0": [0.0] * 8 + [1.0] * 4, "m_s1": [0.0] * 8 + [1.0] * 4})   # mean 0.333 >= 0.25 but the interval reaches below 0.17
    _, r = run(tmp_path, ["m8=m_s0,m_s1"])
    f = r["regime"]["follow_flipped"]
    assert f["mean"] >= 0.25 and f["ci"][0] <= 0.17 and r["regime"]["pass"] is False


def test_descriptive_groups_do_not_set_the_verdict(tmp_path):
    make(tmp_path, {"m_s0": [0.1] * 12, "m_s1": [0.1] * 12, "c_s0": [0.9] * 12, "c_s1": [0.9] * 12})
    p, r = run(tmp_path, ["m8=m_s0,m_s1", "c8=c_s0,c_s1"])
    assert r["regime"]["group"] == "m8" and r["regime"]["pass"] is False
    assert r["groups"]["c8"]["follow_flipped"]["mean"] == pytest.approx(0.9)


def test_refusals(tmp_path):
    make(tmp_path, {"m_s0": [0.5] * 12})
    p, _ = run(tmp_path, ["m8=m_s0,m_s1"])                                      # a missing arm
    assert p.returncode != 0 and "REFUSE" in (p.stderr + p.stdout)
    p, _ = run(tmp_path, ["c8=m_s0"], regime="m8")                              # the regime group is not a group
    assert p.returncode != 0 and "REFUSE" in (p.stderr + p.stdout)
    make(tmp_path, {"m_s0": [0.5] * 11})                                        # an arm short of the accepted cases
    p, _ = run(tmp_path, ["m8=m_s0"])
    assert p.returncode != 0 and "differ" in (p.stderr + p.stdout)
