"""DT-004: scripts/dt004/verify_eval.py accepts a complete all-vLLM evaluation and rejects a partial HF fallback, a wrong seed, a duplicate
record, a missing id and an unfinished training. Standard library only. Run: python tests/test_dt004_verify_eval.py"""
import json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/dt004"))
from verify_eval import DECODING, check_eval, check_train, split_ids   # noqa: E402

IDS = ["q0", "q1", "q2"]


def _fixture(d, *, meta_ids=IDS, seeds=None, pred_ids=IDS):
    data, ev, run = d / "data", d / "ev", d / "run"
    data.mkdir(); (ev / "generations").mkdir(parents=True); (run / "final").mkdir(parents=True)
    (data / "manifest.jsonl").write_text("".join(json.dumps({"example_id": e, "split": "train"}) + "\n" for e in IDS))
    (ev / "metrics.json").write_text(json.dumps({"task": "musique", "n": len(IDS), "model": str(run / "final"), "answer_f1": 0.5,
                                                "answer_valid_rate": 1.0, "decoding": {**DECODING, "seed": 0}}))
    seeds = seeds or {e: i for i, e in enumerate(IDS)}
    (ev / "gen_meta.jsonl").write_text("".join(json.dumps({"example_id": e, "seed": seeds[e], "n_gen_tokens": 10}) + "\n" for e in meta_ids))
    (ev / "predictions.jsonl").write_text("".join(json.dumps({"example_id": e, "n_gen_tokens": 10}) + "\n" for e in pred_ids))
    for e in pred_ids:
        (ev / "generations" / f"{e}.txt").write_text("x")
    (run / "done").write_text(json.dumps({"steps": 500})); (run / "final" / "config.json").write_text("{}")
    (run / "final" / "model.safetensors").write_text("x"); (run / "metrics.jsonl").write_text(json.dumps({"step": 500, "loss": 0.5}) + "\n")
    return data, ev, run


def test_pass_and_failures():
    with tempfile.TemporaryDirectory() as t:
        data, ev, run = _fixture(Path(t))
        ids = split_ids(data, "train")
        assert check_eval(ev, ids, 0, str(run / "final"), "")[0] and check_train(run, 500)[0]
        (ev / "log.out").write_text("generating with vLLM\nvLLM generation failed (rc=1); falling back to HF generate for the rest\n")
        ok, out = check_eval(ev, ids, 0, str(run / "final"), str(ev / "log.out")); assert not ok and "log" in out["failed"]
        assert not check_train(run, 400)[0]
    with tempfile.TemporaryDirectory() as t:                     # a partial HF fallback: q2 predicted without vLLM metadata
        data, ev, run = _fixture(Path(t), meta_ids=["q0", "q1"])
        ok, out = check_eval(ev, split_ids(data, "train"), 0, "", ""); assert not ok and "gen_meta" in out["failed"]
    with tempfile.TemporaryDirectory() as t:                     # a seed off the locked rule
        data, ev, run = _fixture(Path(t), seeds={"q0": 0, "q1": 1, "q2": 7})
        ok, out = check_eval(ev, split_ids(data, "train"), 0, "", ""); assert not ok and out["seed_mismatch"] == 1
    with tempfile.TemporaryDirectory() as t:                     # a duplicated metadata record and a missing prediction
        data, ev, run = _fixture(Path(t), meta_ids=["q0", "q1", "q2", "q2"], pred_ids=["q0", "q1"])
        ok, out = check_eval(ev, split_ids(data, "train"), 0, "", ""); assert not ok and {"gen_meta", "predictions"} <= set(out["failed"])


if __name__ == "__main__":
    test_pass_and_failures(); print("ok")
