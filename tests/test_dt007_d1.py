"""DT-007 Stage D1, without a model: the control runs (contiguous, outside every gold token, no overlap), the reader's normalised drops,
the primary's detected / meaningful rule with the author's thresholds, the validity label and the lock refusal, on a synthetic tree."""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts" / "dt007"))
import test_dt007_b as TB                                                # noqa: E402  (the _tree fixture)
import lock as LK                                                        # noqa: E402
import evidence_delete as ED                                             # noqa: E402
import evidence_delete_read as RD                                        # noqa: E402

THR = {"meaningful": {"min_mean": 0.03, "every_seed_pair_median_positive": True}}


def test_control_runs_and_lengths():
    rng = np.random.default_rng(0)
    assert ED.run_lengths([3, 4, 5, 9, 11, 12]) == [3, 1, 2] and ED.run_lengths([]) == []
    doc = np.arange(10, 40); gold = np.array([12, 13, 14, 30, 31])
    runs = ED.control_runs(doc, gold, [3, 2], rng)
    toks = [t for a, b in runs for t in range(a, b + 1)]
    assert [b - a + 1 for a, b in runs] == [3, 2] and len(set(toks)) == 5
    assert not set(toks) & set(gold.tolist()) and all(10 <= t < 40 for t in toks)
    assert ED.control_runs(np.arange(0, 6), np.array([2, 3]), [3], rng) is None          # no free run of 3 outside the gold tokens


def _rec(inp, m_ev, valid=True):
    e = {"kind": "P1", "code": "R50.9", "q": 10, "status": "ok", "m_ident": 4.0, "m_evidence": m_ev, "m_control": 3.8,
         "m_ident_abl": 3.0, "m_evidence_abl": 2.9, "m_control_abl": 2.9}
    e2 = dict(e, kind="P2C", m_ident_abl=None, m_evidence_abl=None, m_control_abl=None)
    return {"input": inp, "doc": "d", "mapping": {"doc_equal": True}, "events": [e, e2, {"kind": "P1", "code": "J18.9", "q": 20, "status": "control_no_control"}]}


def _run(tmp, root, lk, repo, thr, out):
    return subprocess.run([sys.executable, str(ROOT / "scripts/dt007/evidence_delete_read.py"), "--root", str(root), "--batch", "test250", "--lock", str(lk),
                           "--thresholds", str(thr), "--repo", str(repo), "--out", str(out)], capture_output=True, text=True)


def test_reader():
    v = RD.event_values({"m_ident": 0.5, "m_evidence": 0.0, "m_control": 0.25})
    assert abs(v["d_evidence"] - 0.5) < 1e-12 and abs(v["delta"] - 0.25) < 1e-12 and v["mediated"] is None   # floor at 1 nat
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"; repo.mkdir(); (repo / "code.py").write_text("x = 1\n"); lk = Path(tmp) / "LOCK.json"; LK.write(lk, repo, ["code.py"], [])
        thr = Path(tmp) / "THR.json"; thr.write_text(json.dumps(THR))
        inputs = [f"ce{i:05d}_d" for i in range(10)]
        arms = {"teacher": [_rec(i, 3.0 - 0.02 * k) for k, i in enumerate(inputs)]}
        for s in range(3):
            arms[f"Qwen3-4B__mech__s{s}"] = [_rec(i, 3.0 - 0.01 * k) for k, i in enumerate(inputs)]      # Δ ≈ 0.20
            arms[f"Qwen3-4B__vanilla_bf16__s{s}"] = [_rec(i, 3.6) for i in inputs]                        # Δ = 0.05
        root = Path(tmp) / "D1"; TB._tree(root, "test250", arms)
        r = _run(tmp, root, lk, repo, thr, Path(tmp) / "R"); assert r.returncode == 0, r.stdout + r.stderr
        d = json.loads((Path(tmp) / "R.json").read_text())
        assert d["decision"]["teacher_valid"] and d["decision"]["detected"] and d["decision"]["meaningful"]
        assert d["event_status"]["Qwen3-4B__mech__s0"] == {"control_no_control": 10, "ok": 20}
        assert d["contrasts"]["P1|mediated"]["bf16_mistill_minus_cotkd"]["n_inputs"] == 10
        # a teacher whose decision does not depend on the evidence beyond the control -> no target
        arms["teacher"] = [_rec(i, 3.8 + 0.01 * (k % 3) - 0.01) for k, i in enumerate(inputs)]
        root2 = Path(tmp) / "D1b"; TB._tree(root2, "test250", arms)
        r = _run(tmp, root2, lk, repo, thr, Path(tmp) / "R2"); d = json.loads((Path(tmp) / "R2.json").read_text())
        assert not d["decision"]["teacher_valid"] and d["decision"]["label"].startswith("no target")
        (repo / "code.py").write_text("x = 2\n")
        assert _run(tmp, root, lk, repo, thr, Path(tmp) / "R3").returncode == 3
