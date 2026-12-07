"""The DT-006 §6c general reader (scripts/dt006/xtask_read.py) on synthetic CAUSAL jsons: a positive paired contrast (the shipped
qwen_bf16 groups), a positive unpaired contrast (the shipped smol groups: 3 MISTILL seeds vs one / two CoT-KD runs), a null, a group
with a missing arm (dropped pair / empty side, no crash, listed under missing), the reference arm, k = 8, and the CLI round trip.
Synthetic ids and values only. Run: .venv/bin/python tests/test_xtask_read.py"""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt006"))
import xtask_read as XR   # noqa: E402

GROUPS = ROOT / "scripts" / "dt006" / "groups"
IDS = [f"in{i:03d}" for i in range(40)]


def _arm(root, arm, rec40, causal="CAUSAL-assess_P2.json", ids=IDS):
    d = Path(root) / arm; d.mkdir(parents=True, exist_ok=True)
    per = [{"input": i, "n_events": 3, "rec_global@40": float(r), "rec_global@8": float(r) / 2, "rec_random@40": 0.3} for i, r in zip(ids, rec40)]
    (d / causal).write_text(json.dumps({"summary": {"kind": "P2"}, "per_input": per}))


def _noise(seed, n=len(IDS), sd=0.05):
    return np.random.default_rng(seed).normal(0, sd, n)


def test_paired_positive_and_null_and_missing():
    groups, ref = XR.load_groups(GROUPS / "qwen_bf16.json")
    assert [g["name"] for g in groups] == ["bf16_mistill_minus_cotkd", "mistill_minus_randheads", "fp32_mistill_minus_cotkd"] and ref == ["base-Qwen3-4B"]
    assert groups[0]["primary"] and all(g["paired"] for g in groups)
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(3):
            _arm(tmp, f"Qwen3-4B__mech__s{s}", 0.8 + _noise(10 + s))                       # MISTILL +0.2 over CoT-KD
            _arm(tmp, f"Qwen3-4B__vanilla_bf16__s{s}", 0.6 + _noise(20 + s))
            _arm(tmp, f"Qwen3-4B__mech_randheads_pool0_l0.3__s{s}", 0.8 + _noise(30 + s))  # RandHeads matches MISTILL: null
            if s < 2:
                _arm(tmp, f"Qwen3-4B__mech_fp32_l0.01__s{s}", 0.7 + _noise(40 + s))       # s2 missing -> the pair is dropped
            _arm(tmp, f"Qwen3-4B__vanilla__s{s}", 0.7 + _noise(50 + s))
        _arm(tmp, "base-Qwen3-4B", 0.4 + _noise(60))
        res = XR.read(tmp, "CAUSAL-assess_P2.json", 40, groups, ref, rule="test")
        assert res["missing"] == ["Qwen3-4B__mech_fp32_l0.01__s2"] and set(res["arms"]) == {a for g in groups for a in g["a"] + g["b"]} - {"Qwen3-4B__mech_fp32_l0.01__s2"} | {"base-Qwen3-4B"}
        p = res["contrasts"]["bf16_mistill_minus_cotkd"]
        assert p["paired"] and p["primary"] and p["n_inputs"] == 40 and len(p["pairs"]) == 3 and p["detected"] is True
        assert abs(p["mean"] - 0.2) < 0.03 and p["ci95"][0] > 0.15 and p["ci95"][1] < 0.25 and p["sign"]["pos"] == 40 and p["sign"]["p_two_sided"] < 1e-9
        assert len(p["per_seed_pair_median"]) == 3 and all(" - " in k for k in p["per_seed_pair_median"])
        r = res["contrasts"]["mistill_minus_randheads"]
        assert r["detected"] is False and r["ci95"][0] < 0 < r["ci95"][1] and abs(r["mean"]) < 0.03
        f = res["contrasts"]["fp32_mistill_minus_cotkd"]
        assert len(f["pairs"]) == 2 and [tuple(x) for x in f["dropped_pairs"]] == [("Qwen3-4B__mech_fp32_l0.01__s2", "Qwen3-4B__vanilla__s2")]
        assert f["detected"] is False and abs(f["mean"]) < 0.04
        assert abs(res["arms"]["base-Qwen3-4B"]["median"] - 0.4) < 0.03 and res["arms"]["Qwen3-4B__mech__s0"]["n_inputs"] == 40
        # k = 8 reads the other key (values halved)
        res8 = XR.read(tmp, "CAUSAL-assess_P2.json", 8, groups, ref)
        assert abs(res8["contrasts"]["bf16_mistill_minus_cotkd"]["mean"] - 0.1) < 0.02
        md = XR.render(res)
        assert "(PRIMARY)" in md and "(reference)" in md and "YES" in md and "missing arms" in md and "dropped pairs" in md


def test_unpaired_positive_and_missing_side():
    groups, ref = XR.load_groups(GROUPS / "smol.json")
    assert all(not g["paired"] for g in groups) and groups[0]["primary"] and ref == ["base-SmolLM3-3B"]
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(3):
            _arm(tmp, f"SmolLM3-3B__mech__s{s}", 0.75 + _noise(100 + s), causal="CAUSAL-b1_P2C.json")
        _arm(tmp, "SmolLM3-3B__vanilla_bf16__s0", 0.55 + _noise(200), causal="CAUSAL-b1_P2C.json")
        _arm(tmp, "SmolLM3-3B__vanilla__s0", 0.75 + _noise(300), causal="CAUSAL-b1_P2C.json")           # fp32 pair at the MISTILL level: null
        _arm(tmp, "SmolLM3-3B__vanilla__s1", 0.75 + _noise(301), causal="CAUSAL-b1_P2C.json", ids=IDS[:30])  # a shorter support
        # randheads s0 and base absent
        res = XR.read(tmp, "CAUSAL-b1_P2C.json", 40, groups, ref, rule="smol test")
        assert set(res["missing"]) == {"SmolLM3-3B__mech_randheads_t1__s0", "base-SmolLM3-3B"}
        p = res["contrasts"]["smol_mistill_minus_bf16_cotkd"]
        assert not p["paired"] and p["n_inputs"] == 40 and len(p["a"]) == 3 and p["b"] == ["SmolLM3-3B__vanilla_bf16__s0"]
        assert p["detected"] is True and abs(p["mean"] - 0.2) < 0.03 and p["ci95"][0] > 0.15 and p["sign"]["pos"] == 40
        assert abs(p["set_means_on_support"]["a"] - 0.75) < 0.02 and len(p["per_arm_median_on_support"]) == 4
        f = res["contrasts"]["smol_mistill_minus_fp32_cotkd"]
        assert f["n_inputs"] == 30 and len(f["b"]) == 2 and f["detected"] is False and abs(f["mean"]) < 0.04       # the common support of every arm used
        r = res["contrasts"]["smol_mistill_minus_randheads"]
        assert r["n_inputs"] == 0 and r["note"] == "an empty side" and r["missing"] == ["SmolLM3-3B__mech_randheads_t1__s0"] and r["detected"] is None
        md = XR.render(res)
        assert "unpaired, 3 vs 1 arms" in md and "an empty side" in md
        # the seed-averaged a-side with one arm that has NO common input with the others
        _arm(tmp, "SmolLM3-3B__mech_randheads_t1__s0", 0.5 + _noise(400, n=5), causal="CAUSAL-b1_P2C.json", ids=[f"zz{i}" for i in range(5)])
        res2 = XR.read(tmp, "CAUSAL-b1_P2C.json", 40, groups, ref)
        assert res2["contrasts"]["smol_mistill_minus_randheads"]["note"] == "no common input"


def test_cli_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "xtask"
        for s in range(3):
            _arm(root, f"Qwen3-4B__mech__s{s}", 0.6 + _noise(1 + s)); _arm(root, f"Qwen3-4B__vanilla_bf16__s{s}", 0.6 + _noise(11 + s))   # null
        out = Path(tmp) / "XTASK_test"
        subprocess.run([sys.executable, str(ROOT / "scripts/dt006/xtask_read.py"), "--root", str(root), "--causal-file", "CAUSAL-assess_P2.json", "--k", "40",
                        "--groups", str(GROUPS / "qwen_bf16.json"), "--out", str(out), "--rule", "§6c test"], check=True, capture_output=True)
        r = json.loads(out.with_suffix(".json").read_text())
        assert r["rule"] == "§6c test" and r["k"] == 40 and r["contrasts"]["bf16_mistill_minus_cotkd"]["detected"] is False
        assert r["contrasts"]["mistill_minus_randheads"]["note"] == "no complete seed pair" and "base-Qwen3-4B" in r["missing"]
        assert out.with_suffix(".md").read_text().startswith("# Own-heads recovery at k = 40")


if __name__ == "__main__":
    test_paired_positive_and_null_and_missing(); test_unpaired_positive_and_missing_side(); test_cli_round_trip(); print("XTASK_READ_TESTS_OK 3")
