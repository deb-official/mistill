"""DT-007 Stage B, without a model: the gold-span parsing, the category index sets, event selection and query roles, the pool matrices,
the masses; and the reader end to end on a synthetic tree (lifts, the teacher validity rule, the primary, the lock and mapping refusals)."""
import json, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts" / "dt007"))
from test_evidence_follow import _raw                                    # noqa: E402
import evidence_heads as EH                                              # noqa: E402
import evidence_heads_read as RD                                         # noqa: E402
import lock as LK                                                        # noqa: E402


def win(q, w, lo):                                                       # mech.window_positions (same rule; mech needs torch)
    return [p for p in range(q - w, q) if p >= lo]


def test_gold_spans_and_categories():
    with tempfile.TemporaryDirectory() as tmp:
        sp = EH.gold_spans(_raw(tmp), "dev")
        assert sp[("docA", "R50.9")] and sp[("docB", "Q62.11")] == [(0, 5)]
        assert ("docA", "BW03ZZZ") not in sp                              # PROCEDIMIENTO rows are not D evidence
    # a prompt laid out by hand: tokens of 2 chars; doc at prompt chars [20, 60); instr [62, 70); two candidate lines
    offs = [(i * 2, i * 2 + 2) for i in range(40)]                       # chat-text coordinates, p0 = 0
    spd = {"doc": [20, 60], "instr": [62, 70], "line": {"R50.9": [0, 10], "J18.9": [10, 20]}}
    notes = [(20, 40), (40, 60)]                                          # two note windows (prompt coordinates)
    code_spans = {"R50.9": [(2, 6)], "J18.9": [(24, 30)]}                 # raw-document coordinates (doc starts at 20)
    stat, per = EH.category_index(offs, 0, spd, notes, code_spans)
    assert list(stat["doc"]) == list(range(10, 30)) and list(stat["instr"]) == list(range(31, 35))
    assert list(per["gold"]["R50.9"]) == [11, 12] and list(per["gwin"]["R50.9"]) == list(range(10, 20))
    assert list(per["other"]["R50.9"]) == [22, 23, 24] and list(per["line"]["R50.9"]) == list(range(0, 5))
    assert set(per["gold"]["R50.9"]) <= set(per["gwin"]["R50.9"]) and not set(per["other"]["J18.9"]) & set(per["gold"]["J18.9"])


def test_events_queries_pools_masses():
    ev = [NS(kind="P1", site="trace", code="R50.9", q=12), NS(kind="P2", site="trace", code="R50.9", q=13),
          NS(kind="P2C", site="trace", code="R50.9", q=14), NS(kind="P1", site="final", code="R50.9", q=30),
          NS(kind="P1", site="trace", code="Z00.0", q=40), NS(kind="NULL", site="", code="", q=5)]
    sel = EH.select_events(ev, {"R50.9"}, "ce00001_x", max_p2=20)
    assert [(e.kind, e.q) for e in sel] == [("P1", 12), ("P2", 13), ("P2C", 14)]   # trace site, evidenced codes only
    qs = EH.queries(sel, 100, win)
    assert qs[0] == (0, "window", list(range(104, 112))) and qs[1] == (0, "P1", [112]) and qs[3] == (2, "P2C", [114])
    many = [NS(kind="P2", site="trace", code="R50.9", q=i) for i in range(50)]
    assert sum(e.kind == "P2" for e in EH.select_events(many, {"R50.9"}, "ce1", 20)) == 20
    assert EH.select_events(many, {"R50.9"}, "ce1", 20) == EH.select_events(many, {"R50.9"}, "ce1", 20)   # seeded
    W = EH.pool_matrix({"L1H2": 3.0, "L0H0": 1.0}, 2, 4)
    assert abs(W.sum() - 1) < 1e-12 and W[1, 2] == 0.75
    r = EH.random_pool(36, 32); assert len(r) == 40 and r == EH.random_pool(36, 32)
    row = np.zeros(200); row[11] = 0.2; row[15] = 0.1; row[150] = 0.3; row[112] = 0.4    # a pooled row at position p = 112
    stat = {"doc": np.arange(10, 30), "cand": np.arange(0, 10), "instr": np.arange(31, 35)}
    per = {"gold": {"R50.9": np.array([11])}, "gwin": {"R50.9": np.arange(10, 20)}, "other": {"R50.9": np.array([24])}, "line": {"R50.9": np.arange(0, 5)}}
    m = EH.masses(row, stat, per, "R50.9", 100, 112)
    assert abs(m["gold"] - 0.2) < 1e-12 and abs(m["gwin"] - 0.3) < 1e-12 and abs(m["doc"] - 0.3) < 1e-12 and m["trace"] == 0.0
    assert abs(m["all"] - 0.7) < 1e-12                                    # keys beyond p never count (row[150] is past p)


def _rec(inp, gw, roles=("window",), pools=("sup", "own", "random"), skipped=False):
    if skipped:
        return {"input": inp, "skipped": "mapping mismatch"}
    ev = []
    for role in roles:
        mass = {p: {"all": 8.0, "doc": 2.0, "gold": gw / 4, "gwin": gw, "other": 0.2, "line": 0.1, "cand": 1.0, "instr": 0.1, "trace": 3.0} for p in pools}
        ev.append({"kind": "P1", "role": role, "code": "R50.9", "q": 10, "n_pos": 8, "n": {"doc": 100, "gold": 5, "gwin": 20, "other": 10, "line": 7}, "mass": mass})
    return {"input": inp, "events": ev}


def _tree(root, batch, arms):
    for arm, recs in arms.items():
        d = Path(root) / arm / batch; d.mkdir(parents=True)
        for r in recs:
            (d / f"{r['input']}.json").write_text(json.dumps(r))
        (d / "META.json").write_text("{}"); (d / "DONE").write_text("ok")


def test_reader_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"; repo.mkdir(); (repo / "code.py").write_text("x = 1\n")
        lk = Path(tmp) / "LOCK.json"; LK.write(lk, repo, ["code.py"], [])
        inputs = [f"ex{i}" for i in range(12)]
        arms = {"teacher": [_rec(i, 0.8, pools=("teacher", "random")) for i in inputs]}          # L_gwin = (0.8/2)/(20/100) = 2.0
        for s in range(3):
            arms[f"Qwen3-4B__mech__s{s}"] = [_rec(i, 0.9 + 0.01 * k) for k, i in enumerate(inputs)]
            arms[f"Qwen3-4B__vanilla_bf16__s{s}"] = [_rec(i, 0.5) for i in inputs]
        _tree(Path(tmp) / "B", "conf", arms)
        out = Path(tmp) / "B_RESULT_conf"
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt007/evidence_heads_read.py"), "--root", str(Path(tmp) / "B"), "--batch", "conf",
                            "--lock", str(lk), "--repo", str(repo), "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        res = json.loads(out.with_suffix(".json").read_text())
        assert res["validity"]["teacher_points_at_gold"] and abs(res["validity"]["teacher_window_L_gwin"]["mean"] - 2.0) < 1e-9
        d = res["decision"]; assert d["detected"] and d["label"] == "detected" and d["mean"] > 0
        c = res["contrasts"]["sup|window|L_gwin"]["bf16_mistill_minus_cotkd"]
        assert c["n_inputs"] == 12 and c["seeds"] == [0, 1, 2]
        assert abs(RD.event_quantities({"all": 8, "doc": 2, "gold": 0.1, "gwin": 0.5, "other": 0.2}, {"doc": 100, "gold": 5, "gwin": 20, "other": 10})["spec"] - 0.0) < 1e-12
        # a changed locked file -> exit 3; a mapping mismatch -> exit 4
        (repo / "code.py").write_text("x = 2\n")
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt007/evidence_heads_read.py"), "--root", str(Path(tmp) / "B"), "--batch", "conf",
                            "--lock", str(lk), "--repo", str(repo), "--out", str(Path(tmp) / "R2")], capture_output=True, text=True)
        assert r.returncode == 3 and "LOCK MISMATCH" in r.stdout
        (repo / "code.py").write_text("x = 1\n")
        (Path(tmp) / "B" / "Qwen3-4B__mech__s0" / "conf" / "ex0.json").write_text(json.dumps(_rec("ex0", 0, skipped=True)))
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt007/evidence_heads_read.py"), "--root", str(Path(tmp) / "B"), "--batch", "conf",
                            "--lock", str(lk), "--repo", str(repo), "--out", str(Path(tmp) / "R3")], capture_output=True, text=True)
        assert r.returncode == 4 and "MAPPING MISMATCH" in r.stdout


def test_teacher_validity_fails_labels_no_target():
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"; repo.mkdir(); (repo / "code.py").write_text("x = 1\n")
        lk = Path(tmp) / "LOCK.json"; LK.write(lk, repo, ["code.py"], [])
        inputs = [f"ex{i}" for i in range(10)]
        arms = {"teacher": [_rec(i, 0.3 + 0.02 * (k % 3), pools=("teacher", "random")) for k, i in enumerate(inputs)]}   # L_gwin <= 1
        for s in range(3):
            arms[f"Qwen3-4B__mech__s{s}"] = [_rec(i, 0.9) for i in inputs]
            arms[f"Qwen3-4B__vanilla_bf16__s{s}"] = [_rec(i, 0.5) for i in inputs]
        _tree(Path(tmp) / "B", "conf", arms)
        out = Path(tmp) / "B_RESULT_conf"
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dt007/evidence_heads_read.py"), "--root", str(Path(tmp) / "B"), "--batch", "conf",
                            "--lock", str(lk), "--repo", str(repo), "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        d = json.loads(out.with_suffix(".json").read_text())["decision"]
        assert not d["teacher_valid"] and d["label"].startswith("no target")
