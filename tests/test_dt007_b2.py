"""DT-007 Stage B2, without a model: the B2 reader (own-heads primary, the POSITIVE flag, the validity rule, the lock refusal) on a synthetic
tree, and the per-head reader on synthetic per-head arrays (shared heads, signs, weighted averages, the INCOMPLETE guard)."""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts" / "dt007"))
import test_dt007_b as TB                                                # noqa: E402  (the B fixtures: _rec, _tree)
import lock as LK                                                        # noqa: E402
import evidence_heads_perhead as PH                                      # noqa: E402

PY = sys.executable


def _read(tmp, root, lk, repo, out):
    return subprocess.run([PY, str(ROOT / "scripts/dt007/evidence_heads_b2_read.py"), "--root", str(root), "--batch", "test250", "--lock", str(lk),
                           "--repo", str(repo), "--out", str(out)], capture_output=True, text=True)


def test_b2_reader_primary_positive_and_validity():
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"; repo.mkdir(); (repo / "code.py").write_text("x = 1\n"); lk = Path(tmp) / "LOCK.json"; LK.write(lk, repo, ["code.py"], [])
        inputs = [f"ce{i:05d}_d" for i in range(10)]
        arms = {"teacher": [TB._rec(i, 0.8, pools=("teacher", "random")) for i in inputs]}
        for s in range(3):
            arms[f"Qwen3-4B__mech__s{s}"] = [TB._rec(i, 0.9 + 0.01 * k) for k, i in enumerate(inputs)]
            arms[f"Qwen3-4B__vanilla_bf16__s{s}"] = [TB._rec(i, 0.5) for i in inputs]
        root = Path(tmp) / "B2"; TB._tree(root, "test250", arms)
        r = _read(tmp, root, lk, repo, Path(tmp) / "R")
        assert r.returncode == 0, r.stdout + r.stderr
        d = json.loads((Path(tmp) / "R.json").read_text())
        assert d["decision"]["primary"].startswith("own|window|L_gwin") and d["decision"]["positive"] and d["decision"]["teacher_valid"]
        assert d["contrasts"]["own|window|a_gwin"]["bf16_mistill_minus_cotkd"]["detected"]          # the absolute share is a secondary
        # the teacher fails validity -> not positive, labelled no target
        arms["teacher"] = [TB._rec(i, 0.3, pools=("teacher", "random")) for i in inputs]
        root2 = Path(tmp) / "B2b"; TB._tree(root2, "test250", arms)
        r = _read(tmp, root2, lk, repo, Path(tmp) / "R2"); d = json.loads((Path(tmp) / "R2.json").read_text())
        assert not d["decision"]["positive"] and d["decision"]["label"].startswith("no target")
        (repo / "code.py").write_text("x = 2\n")
        assert _read(tmp, root, lk, repo, Path(tmp) / "R3").returncode == 3


def _npz(d, ex, heads, lifts_gwin):
    """One input: 2 window events; per head the gold-window mass set so that its lift = lifts_gwin[h] (doc mass 1, n_doc 100, n_gwin 20)."""
    E, nh = 2, len(heads); mass = np.zeros((E, nh, 4), dtype=np.float32); counts = np.tile(np.array([100, 20, 5, 10], dtype=np.int32), (E, 1))
    for j, h in enumerate(heads):
        mass[:, j, 0] = 1.0; mass[:, j, 1] = lifts_gwin[h] * 0.2
    np.savez_compressed(d / f"{ex}.npz", heads=np.array(heads), ev_kind=np.array(["P1"] * E), ev_role=np.array(["window"] * E), ev_code=np.array(["R50.9"] * E),
                        ev_q=np.arange(E), ev_npos=np.full(E, 8), counts=counts, mass=mass)


def test_perhead_reader():
    assert PH.head_union({"a": {"P1": {"L2H1": 1, "L10H0": 1}}, "b": {"P1": {"L2H0": 1}}}) == ["L2H0", "L2H1", "L10H0"]
    with tempfile.TemporaryDirectory() as tmp:
        heads = ["L1H0", "L1H1", "L2H0"]; sup = {"L1H0": 0.8, "L1H1": 0.1, "L2H0": 0.1}
        for s in range(3):
            for arm, own_w, lifts in ((f"Qwen3-4B__mech__s{s}", {"L1H0": 0.1, "L1H1": 0.1, "L2H0": 0.8}, {"L1H0": 2.0, "L1H1": 2.5, "L2H0": 4.0}),
                                      (f"Qwen3-4B__vanilla_bf16__s{s}", {"L1H0": 0.4, "L1H1": 0.3, "L2H0": 0.3}, {"L1H0": 2.4, "L1H1": 2.5, "L2H0": 3.0})):
                d = Path(tmp) / "B2ph" / arm / "test250"; d.mkdir(parents=True)
                (d / "META.json").write_text(json.dumps({"pools": {"own": {"P1": own_w}, "sup": {"P1": sup}}}))
                for i in range(6):
                    _npz(d, f"ce{i:05d}_d", heads, {h: v + 0.01 * i for h, v in lifts.items()})
                (d / "DONE").write_text("6")
        out = Path(tmp) / "PH"
        r = subprocess.run([PY, str(ROOT / "scripts/dt007/perhead_read.py"), "--root", str(Path(tmp) / "B2ph"), "--batch", "test250", "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        s = json.loads((Path(tmp) / "PH.json").read_text())["summary"]
        assert s["n_shared"] == 3 and s["up"] == 1 and s["down"] == 1                     # L2H0 up (+1.0), L1H0 down (−0.4), L1H1 equal
        assert s["wavg_sup"] < 0 < s["wavg_own_mistill"]                                   # the supervised weighting and MISTILL's own disagree
        (Path(tmp) / "B2ph" / "Qwen3-4B__mech__s1" / "test250" / "DONE").unlink()
        r = subprocess.run([PY, str(ROOT / "scripts/dt007/perhead_read.py"), "--root", str(Path(tmp) / "B2ph"), "--batch", "test250", "--out", str(Path(tmp) / "PH2")], capture_output=True, text=True)
        assert r.returncode == 2 and "INCOMPLETE" in r.stdout
