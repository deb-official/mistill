"""DT-004 lock rules (memo B2 §1b): select_lambda --tie-rule smaller (the smallest lambda within the band among cells above the validity
floor; selection failure when none passes) and m4_paired --group-map (common-support pairing; group bootstrap). Standard library + numpy.
Run: python tests/test_dt004_lock_rules.py"""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cell(root, lam, f1, valid):
    d = root / f"Qwen3-4B__mech_mq_l{lam}__s0_val"; d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"n": 1203, "split": "val", "answer_f1": f1, "answer_valid_rate": valid}))


def _select(root, *extra):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/select_lambda.py"), "--eval-dir", str(root), "--family", "mech_mq", "--task", "musique",
                        "--tie", "0.017", "--valid-floor", "0.95", "--tie-rule", "smaller", "--json", str(root / "pick.json"), *extra],
                       capture_output=True, text=True)
    return r.returncode, (json.loads((root / "pick.json").read_text()) if (root / "pick.json").exists() else None), r.stdout + r.stderr


def test_smaller_lambda_within_band():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _cell(root, "0.03", 0.700, 0.99); _cell(root, "0.1", 0.712, 0.99); _cell(root, "0.3", 0.705, 0.96)
        rc, out, log = _select(root)
        assert rc == 0 and out["pick"] == 0.03, (rc, out, log)            # 0.700 is within 0.017 of 0.712 -> the smallest lambda


def test_validity_floor_and_failure():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _cell(root, "0.03", 0.750, 0.90); _cell(root, "0.1", 0.712, 0.99); _cell(root, "0.3", 0.705, 0.97)
        rc, out, log = _select(root)
        assert rc == 0 and out["pick"] == 0.1, (rc, out, log)             # 0.03 is below the floor: not eligible
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _cell(root, "0.03", 0.75, 0.90); _cell(root, "0.1", 0.71, 0.80); _cell(root, "0.3", 0.70, 0.94)
        rc, out, log = _select(root)
        assert rc == 1 and "no eligible cells" in log, (rc, log)           # selection failure: no floor relaxed, no winner


def _arm(root, name, recov):
    for q, v in recov.items():
        nd = root / name / q; nd.mkdir(parents=True)
        (nd / "pass2.done").write_text("ok")
        rows = [{"event": 0, "kind": "P2", "config": "clean", "margin": 5.0}, {"event": 0, "kind": "P2", "config": "corr", "margin": -5.0},
                {"event": 0, "kind": "P2", "config": "all", "margin": 5.0},
                {"event": 0, "kind": "P2", "k": 40, "config": "ki_global", "margin": -5.0 + 10.0 * v}]
        (nd / "patch2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_m4_common_support_and_groups():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _arm(root, "M6mq-A__s0", {"q1": 0.5, "q2": 0.4, "q3": 0.6}); _arm(root, "M6mq-B__s0", {"q1": 0.3, "q2": 0.4})   # q3 lacks B: not common
        (root / "g.json").write_text(json.dumps({"q1": "g1", "q2": "g1", "q3": "g2"}))
        r = subprocess.run([sys.executable, str(ROOT / "scripts/m4_paired.py"), "--artifacts", str(root), "--prefix", "M6mq-", "--kind", "P2",
                            "--pairs", "A__s0:B__s0", "--cluster-notes", "--group-map", str(root / "g.json")], capture_output=True, text=True)
        out = r.stdout + r.stderr
        assert r.returncode == 0, out
        assert "coverage A__s0 3 / B__s0 2 / joint 2 questions" in out, out
        assert "2 notes; 1 groups, group bootstrap" in out, out
        assert "mean Δ +0.100" in out, out                                 # (0.2 + 0.0) / 2 over the common questions only


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: PASS")
    print("ALL PASS")
