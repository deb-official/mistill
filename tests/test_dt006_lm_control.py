"""The layer-matched random control (PLAN/DT-006-CODIESP.md §7, 2026-10-31): the pool builder's invariants, the lock writer, and the read's
three-way rule on synthetic evaluation files (no model, no cluster)."""
import json, random, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/dt006")); sys.path.insert(0, str(ROOT / "scripts/dt005"))
import codiesp_lm_pool as LP          # noqa: E402

LMRUN = "Qwen3-4B__mech_ce_randheads_lm0_l0.1__s{}"
RUNS = {"cotkd": "Qwen3-4B__vanilla_ce__s{}", "mistill": "Qwen3-4B__mech_ce_l0.1__s{}", "random": "Qwen3-4B__mech_ce_randheads_pool0_l0.1__s{}", "lm": LMRUN}


def fake_mistill(path):
    rng = random.Random(7); pools = {}
    for kind in ("P1", "P2", "P2C"):
        heads = set()
        while len(heads) < 40:
            heads.add(f"L{rng.choice([19, 21, 22, 23, 24, 25, 33, 34, 35, 35])}H{rng.randrange(32)}")
        ws = sorted((rng.random() for _ in heads), reverse=True)
        pools[kind] = dict(zip(sorted(heads), ws))
    path.write_text(json.dumps({"meta": {"task": "codiesp", "k": 40, "tau_scale": 1.0, "n_layers": 36, "n_heads": 32}, "pools": pools}))
    return pools


def test_pool_builder():
    with tempfile.TemporaryDirectory() as tmp:
        T = Path(tmp); m = fake_mistill(T / "mistill_hd.json")
        assert LP.main(["--mistill", str(T / "mistill_hd.json"), "--out", str(T / "a/lm.json")]) == 0
        assert LP.main(["--mistill", str(T / "mistill_hd.json"), "--out", str(T / "b/lm.json")]) == 0
        a = json.loads((T / "a/lm.json").read_text()); b = json.loads((T / "b/lm.json").read_text())
        assert a["pools"] == b["pools"], "the draw is deterministic"
        assert LP.check(m, a["pools"], 36, 32) == []
        for kind in m:
            assert not set(a["pools"][kind]) & set(m[kind])
            assert sorted(a["pools"][kind].values()) == sorted(m[kind].values())
        assert LP.main(["--mistill", str(T / "mistill_hd.json"), "--out", str(T / "a/lm.json")]) == 2, "a frozen pool is never redrawn"
        bad = dict(a["pools"]); bad["P2"] = dict(list(m["P2"].items())[:1] + list(a["pools"]["P2"].items())[1:])
        assert LP.check(m, bad, 36, 32), "the self-check catches an overlap / histogram change"
        crowded = {f"L35H{j}": 1.0 - j / 100 for j in range(17)}          # 17 MISTILL heads in one 32-head layer: no exact surrogate
        try:
            LP.layer_matched(crowded, 32, 0, "P2"); raise AssertionError("an infeasible layer must raise")
        except ValueError:
            pass


def write_eval(P, run, recs40, recs8, gain40):
    d = P / "eval" / run; d.mkdir(parents=True)
    for kind in ("P2C", "P2"):
        per = [{"input": i, "n_events": 3, "rec_global@40": recs40[i], "rec_global@8": recs8[i]} for i in recs40]
        (d / f"CAUSAL-b1_{kind}.json").write_text(json.dumps({"summary": {"inputs_run": len(per), "inputs_evaluable": len(per), "events": 3 * len(per),
                                                                           "events_evaluable": 3 * len(per)}, "per_input": per}))
    for i in recs40:
        e = d / "HD-assess-b1" / i; e.mkdir(parents=True); (e / "pass2.done").write_text("")
        rows = [{"kind": "P2C", "event": "e1", "config": "corr", "margin": 0.0}, {"kind": "P2C", "event": "e1", "config": "all", "margin": 3.0},
                {"kind": "P2C", "event": "e1", "config": "ki_global", "k": 40, "margin": gain40[i]}, {"kind": "P2C", "event": "e1", "config": "ki_global", "k": 8, "margin": gain40[i] / 2}]
        (e / "patch2.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def run_read(shift_lm):
    """mistill fixed at 0.70; lm = 0.70 + shift_lm (+ small noise); the other two arms around 0.75 / 0.80."""
    import codiesp_lm_compare as LC
    with tempfile.TemporaryDirectory() as tmp:
        P = Path(tmp) / "pilot"; Dd = Path(tmp) / "data"; (Dd / "screen/conf").mkdir(parents=True); P.mkdir()
        (Dd / "screen/conf/manifest.jsonl").write_text(json.dumps({"example_id": "c1", "gold": ["A"]}) + "\n")
        (P / "THRESHOLDS.json").write_text(json.dumps({"meaningful": {"mistill_minus_random_median_min": 0.015, "mistill_minus_cotkd_median_min": 0.03},
                                                       "acceptable": {"microF1_change_min": -0.03}}))
        ids = [f"in{i:02d}" for i in range(30)]; rng = random.Random(1)
        base = {"cotkd": 0.75, "mistill": 0.70, "random": 0.80, "lm": 0.70 + shift_lm}
        for arm, pat in RUNS.items():
            for s in (0, 1):
                r40 = {i: base[arm] + rng.uniform(-0.004, 0.004) for i in ids}
                write_eval(P, pat.format(s), r40, {i: v - 0.2 for i, v in r40.items()}, {i: 3 * v for i, v in r40.items()})
        out = Path(tmp) / "LM_RESULT"
        assert LC.main(["--pilot", str(P), "--data", str(Dd), "--out", str(out), "--test-no-lock"]) == 0
        return json.loads(Path(str(out) + ".json").read_text())


def test_read_three_outcomes():
    assert run_read(-0.05)["decision"]["outcome"] == "a"          # lm below mistill -> MISTILL beats random heads in its own layers
    assert run_read(+0.05)["decision"]["outcome"] == "c"          # lm above mistill -> not the footprint
    r = run_read(0.0); assert r["decision"]["outcome"] == "b", r["decision"]
    assert "random_minus_lm" in r["recovery"]["P2C@40"] and "lm_minus_cotkd" in r["recovery"]["P2C@40"]
    assert r["native"].get("pending"), "no conf records: the native table is pending, not invented"


def test_lock_writer():
    import codiesp_lm_lock as LL
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"; (repo / "scripts/dt006").mkdir(parents=True)
        for f in LL.OWN + ["scripts/x.py"]:
            (repo / f).parent.mkdir(parents=True, exist_ok=True); (repo / f).write_text(f"# {f}\n")
        A = Path(tmp) / "artifacts"; P = A / "DT-006/codiesp/pilot"; (P / "pools_lm0").mkdir(parents=True)
        (P / "ARTIFACTS.lock.json").write_text(json.dumps({"code_sha256": {"scripts/x.py": "0" * 64}}))
        assert LL.main(["--pilot", str(P), "--repo", str(repo)]) == 2, "no pool yet"
        (A / LL.POOL).write_text("{}")
        assert LL.main(["--pilot", str(P), "--repo", str(repo)]) == 0
        L = json.loads((P / "LM_LOCK.json").read_text())
        assert set(LL.OWN) <= set(L["code_sha256"]) and L["differs_from_pilot_lock"] == ["scripts/x.py"] and LL.POOL in L["files"]
        assert LL.main(["--pilot", str(P), "--repo", str(repo)]) == 2, "never rewritten"


if __name__ == "__main__":
    test_pool_builder(); test_read_three_outcomes(); test_lock_writer(); print("LM_CONTROL_TEST_OK")
