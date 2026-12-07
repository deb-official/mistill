"""DT-007 Stage A (scripts/dt007/a_units.py + a_read.py) on the synthetic CodiEsp layout of test_evidence_follow.py: the per-unit counts
equal the frozen reader's own, traceability, the seed-paired contrast, the self-check refusal and the no-overwrite rule."""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_evidence_follow import _raw, _run                              # noqa: E402  (the frozen reader's own fixtures)

PY = sys.executable
EF = ROOT / "scripts/dt005/codiesp/evidence_follow.py"
UNITS = ROOT / "scripts/dt007/a_units.py"
READ = ROOT / "scripts/dt007/a_read.py"

RECS_M = [("ex0", "docA", ["R50.9", "J18.9"], ["R50.9", "Q62.11"], True,
           "<think>Hay fiebre alta; considero R50.9. La unión pieloureteral muestra estenosis derecha.</think>[\"R50.9\", \"Q62.11\"]"),
          ("ex1", "docB", ["Q62.11"], ["Q62.11"], True, "<think>estenosis en la unión pieloureteral derecha: q62.11</think>[\"Q62.11\"]")]
RECS_V = [("ex0", "docA", ["R50.9", "J18.9"], ["R50.9"], True, "<think>Paciente febril.</think>[\"R50.9\"]"),
          ("ex1", "docB", ["Q62.11"], ["Q62.11"], True, "<think>Dolor lumbar.</think>[\"Q62.11\"]")]


def _arm(tmp, root, arm, raw, recs):
    sub = Path(tmp) / arm; sub.mkdir()
    data, run = _run(sub, recs)
    out = root / arm; out.mkdir(parents=True)
    subprocess.run([PY, str(EF), "--raw", str(raw), "--data", str(data), "--run", str(run), "--out", str(out / "EVFOLLOW_conf.json")], check=True, capture_output=True)
    subprocess.run([PY, str(UNITS), "--raw", str(raw), "--data", str(data), "--run", str(run), "--out", str(out / "units_conf")], check=True, capture_output=True)
    return data, run, out


def test_units_match_frozen_and_read():
    with tempfile.TemporaryDirectory() as tmp:
        raw = _raw(tmp); root = Path(tmp) / "A"
        _, _, om = _arm(tmp, root, "Qwen3-4B__mech__s0", raw, RECS_M)
        _arm(tmp, root, "Qwen3-4B__vanilla_bf16__s0", raw, RECS_V)
        s = json.loads((om / "units_conf.summary.json").read_text()); fz = json.loads((om / "EVFOLLOW_conf.json").read_text())
        assert all(s["counts"][g] == fz["groups"][g]["counts"] for g in s["counts"])        # the replicated loop = the frozen reader
        rows = [json.loads(l) for l in (om / "units_conf.jsonl").read_text().splitlines()]
        em = {(r["ex"], r["code"]): r["named"] for r in rows if r["group"] == "emitted"}
        assert em == {("ex0", "Q62.11"): False, ("ex0", "R50.9"): True, ("ex1", "Q62.11"): True}   # lowercase mention counts
        assert all(set(r) <= {"ex", "doc", "group", "code", "cls", "gold", "named"} for r in rows)  # codes and flags only
        out = Path(tmp) / "A_RESULT_conf"
        r = subprocess.run([PY, str(READ), "--root", str(root), "--batch", "conf", "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        res = json.loads(out.with_suffix(".json").read_text())
        c = res["contrasts"]["bf16_mistill_minus_cotkd"]["q"]
        assert c["n_inputs"] == 2 and c["seeds"] == [0] and abs(c["mean"] - 1.0) < 1e-9          # MISTILL quotes both, CoT-KD neither
        assert res["contrasts"]["mistill_minus_randheads"]["q"]["note"] == "no complete seed pair"
        r2 = subprocess.run([PY, str(READ), "--root", str(root), "--batch", "conf", "--out", str(out)], capture_output=True, text=True)
        assert "not overwritten" in r2.stdout


def test_self_check_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        raw = _raw(tmp); root = Path(tmp) / "A"
        _, _, om = _arm(tmp, root, "Qwen3-4B__mech__s0", raw, RECS_M)
        f = om / "EVFOLLOW_conf.json"; fz = json.loads(f.read_text()); fz["groups"]["emitted_gold"]["counts"]["quoted"] += 1
        f.write_text(json.dumps(fz))
        out = Path(tmp) / "A_RESULT_conf"
        r = subprocess.run([PY, str(READ), "--root", str(root), "--batch", "conf", "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 3 and "SELF-CHECK FAILED" in r.stdout and not out.with_suffix(".json").exists()
