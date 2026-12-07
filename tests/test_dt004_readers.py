"""DT-004 pending readers on synthetic fixtures implementing the locked rules (memo B2 §1b §8): dt004_stats (seed-pair averaging, the group
bootstrap), task_gate_read (MISTILL - CoT-KD F1, every question, -0.02 tolerated loss), gp_read (G_P,clean from read_ef paired_success).
Needs numpy. Run: python tests/test_dt004_readers.py"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/dt004"))
from dt004_stats import group_boot, mean_over_pairs   # noqa: E402


def test_mean_over_pairs_uses_available_pairs():
    got = mean_over_pairs([{"a": 0.2, "b": 0.0}, {"a": 0.4}, {"a": 0.0, "b": 0.6}])
    assert abs(got["a"] - 0.2) < 1e-12 and abs(got["b"] - 0.3) < 1e-12


def test_group_boot_resamples_groups():
    vals = {"q1": 1.0, "q2": 1.0, "q3": 1.0, "q4": 0.0}                 # g1 = three 1.0s, g2 = one 0.0
    grp = {"q1": "g1", "q2": "g1", "q3": "g1", "q4": "g2"}
    mean, lo, hi, n, ng = group_boot(vals, grp, draws=4000, seed=0)
    assert mean == 0.75 and n == 4 and ng == 2
    assert lo == 0.0 and hi == 1.0                                       # draws are all-g2 (0), all-g1 (1) or a 3:1 mix (0.75)
    m2, lo2, hi2, _, _ = group_boot({"q1": 0.1, "q2": 0.1}, {"q1": "g", "q2": "h"})
    assert abs(m2 - 0.1) < 1e-12 and abs(lo2 - 0.1) < 1e-12 and abs(hi2 - 0.1) < 1e-12


def _eval(d, f1, valid=1.0):
    d.mkdir(parents=True); (d / "metrics.json").write_text(json.dumps({"answer_f1": float(np.mean(f1)), "answer_valid_rate": valid,
                                                                         "per_instance": {"answer_f1": f1, "answer_em": f1}}))


def test_task_gate():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); data = t / "mq_eval"; data.mkdir()
        ids = [f"q{i}" for i in range(6)]
        (data / "manifest.jsonl").write_text("".join(json.dumps({"example_id": q, "split": "test", "group_id": f"g{i // 2}"}) + "\n" for i, q in enumerate(ids)))
        pairs = []
        for s in range(3):                                               # MISTILL exactly 0.01 below CoT-KD on every question
            _eval(t / f"M{s}", [0.5] * 6); _eval(t / f"C{s}", [0.51] * 6); pairs.append(f"{t / f'M{s}'}:{t / f'C{s}'}")
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt004/task_gate_read.py"), "--data", str(data), "--pairs", ",".join(pairs),
                            "--out", str(t / "g.json")], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        g = json.loads((t / "g.json").read_text())
        assert abs(g["mean"] + 0.01) < 1e-9 and g["noninferior"] and g["n_questions"] == 6 and g["n_groups"] == 3   # -0.01 > -0.02
        _eval(t / "Mshort", [0.5] * 5)
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt004/task_gate_read.py"), "--data", str(data), "--pairs", f"{t / 'Mshort'}:{t / 'C0'}",
                            "--out", str(t / "g2.json")], capture_output=True, text=True)
        assert r.returncode != 0 and "every question must be in the denominator" in (r.stdout + r.stderr)


def test_gp():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cases = [{"case_id": f"c{i}", "group_id": f"g{i % 2}"} for i in range(4)]
        (t / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
        def arm(ps):
            return {"cases": {f"c{i}": {"paired_success": p, "D": 0.5, "follow_flipped": 0.5, "expected_rate_irrelevant": 1.0, "expected_rate_control": 1.0,
                                        "rate_invalid_original": 0.0, "rate_invalid_flipped": 0.0} for i, p in enumerate(ps)}, "summary": {}}
        beh = {f"m{s}": arm([1.0, 0.75, 0.5, 1.0]) for s in range(3)}
        beh.update({f"c{s}": arm([0.75, 0.75, 0.25, 0.5]) for s in range(3)})
        (t / "r.json").write_text(json.dumps({"behavioural": beh}))
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt004/gp_read.py"), "--cases", str(t / "cases.jsonl"), "--read-ef", str(t / "r.json"),
                            "--pairs", "m0:c0,m1:c1,m2:c2", "--out", str(t / "gp.json")], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        g = json.loads((t / "gp.json").read_text())
        assert abs(g["mean"] - 0.25) < 1e-9 and g["n_pairs"] == 4 and g["n_groups"] == 2 and g["n_seed_pairs"] == 3   # (0.25 + 0 + 0.25 + 0.5) / 4


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
