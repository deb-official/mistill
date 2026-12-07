"""The DT-006 CodiEsp pilot's frozen comparison (scripts/dt006/codiesp_pilot_compare.py) on synthetic records: a positive pilot
(meaningful + acceptable + the §1 prediction met), a null, a missing arm (refused), pending native records (the gate not computed),
no THRESHOLDS.json (refused) and a lock mismatch (refused). No case text: synthetic ids and codes only."""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dt006" / "codiesp_pilot_compare.py"
sys.path.insert(0, str(ROOT / "scripts" / "dt006"))
import codiesp_pilot_compare as CP   # noqa: E402

RUNS = {arm: [pat.format(s) for s in CP.SEEDS] for arm, pat in CP.ARMS.items()}
THR = {"fixed_by": "test", "fixed_at": "2026-10-30", "meaningful": {"mistill_minus_cotkd_median_min": 0.03, "mistill_minus_random_median_min": 0.015,
       "both_seed_pairs_positive": True}, "acceptable": {"microF1_change_min": -0.03}}


def _conf(tmp, n=12):
    data = Path(tmp) / "data" / "codiesp"; d = data / "screen" / "conf"; d.mkdir(parents=True)
    with open(d / "manifest.jsonl", "w") as fh:
        for i in range(n):
            fh.write(json.dumps({"example_id": f"ce{i:05d}_doc{i}", "gold": {"codes": [f"A{i:02d}.1", "B00.9"]}}) + "\n")
    return data, [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines()]


def _causal(P, run, inputs, rec, gain=2.0):
    """CAUSAL-b1_{P2C,P2}.json (screen_causal_read's layout) + the HD-assess-b1 patch records raw_gain reads (ki_global@k − corr)."""
    o = P / "eval" / run; o.mkdir(parents=True, exist_ok=True)
    for kind in ("P2C", "P2"):
        per = [{"input": i, "n_events": 2, "rec_global@40": r, "rec_global@8": r / 2, "rec_random@40": 0.1, "rec_bottom@40": 0.0} for i, r in zip(inputs, rec)]
        (o / f"CAUSAL-b1_{kind}.json").write_text(json.dumps({"summary": {"inputs_run": len(inputs), "inputs_evaluable": len(per), "events": 2 * len(inputs),
                                                                            "events_evaluable": 2 * len(inputs)}, "per_input": per}))
    for i, r in zip(inputs, rec):
        d = o / "HD-assess-b1" / i; d.mkdir(parents=True, exist_ok=True)
        rows = []
        for ev in ("e0", "e1"):
            rows += [{"kind": "P2C", "event": ev, "config": "all", "margin": 5.0}, {"kind": "P2C", "event": ev, "config": "corr", "margin": 0.0},
                     {"kind": "P2C", "event": ev, "config": "ki_global", "k": 40, "margin": gain * r}, {"kind": "P2C", "event": ev, "config": "ki_global", "k": 8, "margin": gain * r / 2}]
        (d / "patch2.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows)); (d / "pass2.done").write_text("ok")


def _gen(P, run, man, hit, valid=True):
    for i, m in enumerate(man):
        d = P / "eval" / run / "GEN-conf" / "examples" / m["example_id"]; d.mkdir(parents=True, exist_ok=True)
        gold = m["gold"]["codes"]
        d.joinpath("record.json").write_text(json.dumps({"pred": gold[:hit[i]] + ["Z99.9"], "answer_valid": valid, "hit_token_cap": False}))


def _run(P, data, extra=()):
    out = P / "RES"
    r = subprocess.run([sys.executable, str(SCRIPT), "--pilot", str(P), "--data", str(data), "--repo", str(ROOT), "--out", str(out), *extra], capture_output=True, text=True)
    return r.returncode, (json.loads(out.with_suffix(".json").read_text()) if out.with_suffix(".json").exists() else None), r.stdout + r.stderr


def _pilot(tmp, rec, hit, valid=None):
    data, man = _conf(tmp); P = Path(tmp) / "pilot"; P.mkdir(); inputs = [m["example_id"] for m in man]
    (P / "THRESHOLDS.json").write_text(json.dumps(THR))
    for arm, runs in RUNS.items():
        for run in runs:
            _causal(P, run, inputs, rec[arm]); _gen(P, run, man, hit[arm], valid=(valid or {}).get(arm, True))
    return P, data, man


def test_positive_pilot():
    n = 12
    with tempfile.TemporaryDirectory() as tmp:
        P, data, man = _pilot(tmp, rec={"mistill": [0.9] * n, "cotkd": [0.6] * n, "random": [0.6] * n}, hit={"mistill": [2] * n, "cotkd": [1] * n, "random": [1] * n})
        nat = Path(tmp) / "NATIVE_conf.json"; nat.write_text(json.dumps({"reference_microF1": [0.35, 0.3, 0.4], "teacher_microF1": [0.3, 0.27, 0.33]}))
        rc, r, log = _run(P, data, ["--test-no-lock", "--native-conf", str(nat)])
        assert rc == 0, log
        p = r["recovery"]["P2C@40"]["mistill_minus_cotkd"]
        assert p["support"] == n and abs(p["seed_averaged"]["median"] - 0.3) < 1e-9 and p["seed_averaged"]["sign"]["pos"] == n and p["seed_averaged"]["mean_ci"][1] > 0
        assert abs(r["recovery"]["P2C@8"]["mistill_minus_cotkd"]["seed_averaged"]["median"] - 0.15) < 1e-9
        assert abs(r["raw_gain_nats"]["P2C@40"]["mistill_minus_cotkd"]["seed_averaged"]["median"] - 0.6) < 1e-9     # 2.0 × (0.9 − 0.6) nats
        assert r["recovery"]["P2C@40"]["random_minus_cotkd"]["seed_averaged"]["median"] == 0.0
        d = r["decision"]
        assert d["primary_met"] and d["vs_random_met"] and d["meaningful"] and d["plan_s1_prediction_met"]
        assert d["acceptable"] is True and d["microF1_change"] > 0.2 and d["microF1_change_ci95"][0] > 0
        assert r["native"]["arms"][RUNS["mistill"][0]]["microF1"][0] == CP.TR.micro([(2, 3, 2)] * n) and r["native"]["reference_microF1"] == [0.35, 0.3, 0.4]
        assert r["runs"][RUNS["mistill"][0]]["inputs_evaluable"] == n and (P / "RES.md").exists()


def test_null_pilot():
    n = 12
    with tempfile.TemporaryDirectory() as tmp:
        P, data, man = _pilot(tmp, rec={"mistill": [0.6] * n, "cotkd": [0.6] * n, "random": [0.6] * n}, hit={"mistill": [1] * n, "cotkd": [1] * n, "random": [1] * n})
        rc, r, log = _run(P, data, ["--test-no-lock"])
        assert rc == 0, log
        s = r["recovery"]["P2C@40"]["mistill_minus_cotkd"]["seed_averaged"]
        assert s["median"] == 0.0 and s["sign"]["zero"] == n and s["inputs_above"] == 0
        d = r["decision"]
        assert not d["primary_met"] and not d["vs_random_met"] and not d["meaningful"] and not d["plan_s1_prediction_met"]
        assert d["acceptable"] is True and d["microF1_change"] == 0.0                                  # 0 ≥ −0.03: acceptable, not meaningful


def test_missing_arm_pending_native_and_refusals():
    n = 12
    with tempfile.TemporaryDirectory() as tmp:
        P, data, man = _pilot(tmp, rec={"mistill": [0.9] * n, "cotkd": [0.6] * n, "random": [0.6] * n}, hit={"mistill": [2] * n, "cotkd": [1] * n, "random": [1] * n})
        # pending native records for one run: recovery is read, the native gate is not computed
        rec = P / "eval" / RUNS["random"][1] / "GEN-conf" / "examples" / man[0]["example_id"] / "record.json"; rec.unlink()
        rc, r, log = _run(P, data, ["--test-no-lock"])
        assert rc == 0, log
        assert r["native"]["pending"] == [RUNS["random"][1]] and r["decision"]["acceptable"] is None and "pending" in r["decision"]["acceptable_note"]
        assert r["decision"]["meaningful"]
        # an arm with validity < 0.5 is excluded: the contrast that needs it has no complete pair
        rec.write_text(json.dumps({"pred": [], "answer_valid": True, "hit_token_cap": False}))
        for m in man:
            (P / "eval" / RUNS["cotkd"][0] / "GEN-conf" / "examples" / m["example_id"] / "record.json").write_text(json.dumps({"pred": [], "answer_valid": False, "hit_token_cap": True}))
        rc, r, log = _run(P, data, ["--test-no-lock"])
        assert rc == 0 and r["native"]["excluded"] == [RUNS["cotkd"][0]] and r["native"]["contrasts"]["mistill_minus_cotkd"]["seeds"] == [1]
        # a missing arm (no CAUSAL file) is refused
        (P / "eval" / RUNS["mistill"][1] / "CAUSAL-b1_P2C.json").unlink()
        rc, r, log = _run(P, data, ["--test-no-lock"])
        assert rc == 4 and "CAUSAL-b1_P2C.json" in log
        # the lock: a changed hash is refused (3); no THRESHOLDS.json is refused (2)
        (P / "ARTIFACTS.lock.json").write_text(json.dumps({"code_sha256": {"scripts/dt006/codiesp_pilot_compare.py": "0" * 64}}))
        rc, _, log = _run(P, data)
        assert rc == 3 and "differs" in log
        (P / "THRESHOLDS.json").unlink()
        rc, _, log = _run(P, data)
        assert rc == 2 and "THRESHOLDS" in log


if __name__ == "__main__":
    test_positive_pilot(); test_null_pilot(); test_missing_arm_pending_native_and_refusals(); print("ok")
