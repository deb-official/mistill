"""The DT-006 step-2b transfer reader (scripts/dt006/codiesp_transfer_read.py) on synthetic records: arms, the three seed-paired
contrasts, the validity exclusion, the mechanism contrast, the decision rule."""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt006"))
import codiesp_transfer_read as tr   # noqa: E402


def _batch(tmp, n=12):
    data = Path(tmp) / "conf"; data.mkdir()
    with open(data / "manifest.jsonl", "w") as fh:
        for i in range(n):
            fh.write(json.dumps({"example_id": f"ce{i:05d}_doc{i}", "gold": {"codes": [f"A{i:02d}.1", "B00.9"]}}) + "\n")
    return data


def _arm(root, arm, man, hit, valid=True, rec=None):
    """hit: predicted gold codes per input (0, 1 or 2); rec: own-heads recovery per input (mech)."""
    for i, m in enumerate(man):
        d = Path(root) / arm / "GEN-conf" / "examples" / m["example_id"]; d.mkdir(parents=True)
        gold = m["gold"]["codes"]; pred = gold[:hit[i]] + ["Z99.9"]
        d.joinpath("record.json").write_text(json.dumps({"pred": pred, "answer_valid": valid, "hit_token_cap": False}))
    if rec is not None:
        Path(root, arm).mkdir(parents=True, exist_ok=True)
        Path(root, arm, "CAUSAL-b1_P2C.json").write_text(json.dumps({"per_input": [{"input": m["example_id"], "rec_global@40": r, "rec_global@8": r / 2} for m, r in zip(man, rec)]}))


def test_reader_contrasts_and_decision():
    with tempfile.TemporaryDirectory() as tmp:
        data = _batch(tmp); man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
        root = Path(tmp) / "transfer"; n = len(man)
        for s in tr.SEEDS:
            _arm(root, f"Qwen3-4B__mech__s{s}", man, [2] * n, rec=[0.9] * n)                       # MISTILL: both gold codes, recovery 0.9
            _arm(root, f"Qwen3-4B__vanilla_bf16__s{s}", man, [1] * n, rec=[0.6] * n)               # CoT-KD: one gold code, recovery 0.6
            _arm(root, f"Qwen3-4B__mech_randheads_pool0_l0.3__s{s}", man, [1] * n, rec=[0.6] * n)
            _arm(root, f"Qwen3-4B__mech_fp32_l0.01__s{s}", man, [1] * n)
            _arm(root, f"Qwen3-4B__vanilla__s{s}", man, [1] * n, valid=(s != 1))                     # seed 1 invalid everywhere -> excluded
        _arm(root, "base-Qwen3-4B", man, [0] * n)
        nat = Path(tmp) / "NATIVE_conf.json"; nat.write_text(json.dumps({"ret_val_n_best": 11, "reference_microF1": [0.35, 0.3, 0.4], "teacher_microF1": [0.3, 0.27, 0.33]}))
        out = Path(tmp) / "RES"
        subprocess.run([sys.executable, str(ROOT / "scripts/dt006/codiesp_transfer_read.py"), "--data", str(data), "--root", str(root),
                        "--native-conf", str(nat), "--out", str(out), "--mech"], check=True, capture_output=True)
        r = json.loads(out.with_suffix(".json").read_text())
        assert r["arms"]["Qwen3-4B__mech__s0"]["microF1"][0] == tr.micro([(2, 3, 2)] * n)           # 2 tp / 3 pred / 2 gold
        p = r["contrasts"]["bf16_mistill_minus_cotkd"]
        assert p["point"] > 0.2 and p["ci95"][0] > 0 and p["per_input_f1_diff"]["sign"]["pos"] == n and len(p["seeds"]) == 3
        assert r["excluded"] == ["Qwen3-4B__vanilla__s1"] and r["contrasts"]["fp32_mistill_minus_cotkd"]["seeds"] == [0, 2]
        assert abs(r["contrasts"]["mistill_minus_randheads"]["point"] - p["point"]) < 1e-9
        m = r["mech"]["contrasts"]["bf16_mistill_minus_cotkd"]
        assert abs(m["mean"] - 0.3) < 1e-9 and m["ci95"][0] > 0 and m["n_inputs"] == n
        d = r["decision"]
        assert d["detected"] and d["meaningful"] and d["vs_random_detected"] and d["mech_detected"] and d["attributable"]
        assert r["arms"]["base-Qwen3-4B"]["microF1"][0] == 0.0 and not r["missing"]


def test_reader_null_and_missing():
    with tempfile.TemporaryDirectory() as tmp:
        data = _batch(tmp); man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
        root = Path(tmp) / "transfer"; n = len(man)
        for s in tr.SEEDS:
            _arm(root, f"Qwen3-4B__mech__s{s}", man, [1] * n); _arm(root, f"Qwen3-4B__vanilla_bf16__s{s}", man, [1] * n)
        nat = Path(tmp) / "NATIVE_conf.json"; nat.write_text(json.dumps({"ret_val_n_best": 11, "reference_microF1": [0.35, 0.3, 0.4], "teacher_microF1": [0.3, 0.27, 0.33]}))
        out = Path(tmp) / "RES"
        subprocess.run([sys.executable, str(ROOT / "scripts/dt006/codiesp_transfer_read.py"), "--data", str(data), "--root", str(root),
                        "--native-conf", str(nat), "--out", str(out)], check=True, capture_output=True)
        r = json.loads(out.with_suffix(".json").read_text())
        p = r["contrasts"]["bf16_mistill_minus_cotkd"]
        assert p["point"] == 0.0 and p["per_input_f1_diff"]["sign"]["zero"] == n and not r["decision"]["detected"]
        assert r["contrasts"]["fp32_mistill_minus_cotkd"]["n_inputs"] == 0 and "base-Qwen3-4B" in r["missing"]
        assert r["decision"]["attributable"] is None                                               # no mechanism read requested
