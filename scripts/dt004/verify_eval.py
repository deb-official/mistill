#!/usr/bin/env python3
"""DT-004 Stage 6+ -- acceptance checks run OUTSIDE the pinned launcher (dt004_train.sbatch prints the evaluation's return code without
enforcing it, and eval_student.py labels a run `vllm` whenever any generation metadata exists, even after a partial HF fallback).
A selection or reserved-evaluation score is accepted only when this passes. Counts and ids only; no generation text is read.

  --train-dir <run>  the training finished: `done` with the expected step count, final/config.json + weights, metrics.jsonl reaching it
  --eval-dir <dir>   the evaluation is complete and all-vLLM: metrics.json parses (task, n, decoding block, model path); predictions,
                     generations/ and gen_meta.jsonl each cover exactly the split's ids once; every gen_meta seed = seed + the id's index
                     in the split (the locked per-question rule); n_gen_tokens agree between prediction and gen_meta; with --log, no
                     vLLM-failure / HF-fallback line in the job log
Writes --record (JSON with every check) and exits 0 on PASS, 1 on FAIL.

  python scripts/dt004/verify_eval.py --train-dir $A/DT-004/runs/<run> --eval-dir $A/DT-004/eval/<run>_val \
      --data $D/data/musique/mq_val --log <slurm .out> --record $A/DT-004/eval/_verify/<run>_val.json
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

DECODING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 16384, "yarn_factor": 1.0, "backend": "vllm"}
FALLBACK = ("falling back to HF", "vLLM generation failed")


def split_ids(data, split):
    man = [json.loads(l) for l in (Path(data) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    return [m["example_id"] for m in man if not split or m.get("split", split) == split]


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def check_train(d, steps):
    d = Path(d); out = {}
    done = json.loads((d / "done").read_text()) if (d / "done").exists() else {}
    out["done_steps"] = done.get("steps")
    out["final_config"] = (d / "final" / "config.json").exists()
    out["final_weights"] = any((d / "final").glob("*.safetensors")) if (d / "final").exists() else False
    logged = [r.get("step", 0) for r in jsonl(d / "metrics.jsonl") if "loss" in r]
    out["last_logged_step"] = max(logged) if logged else 0
    ok = out["done_steps"] == steps and out["final_config"] and out["final_weights"] and out["last_logged_step"] == steps
    return ok, out


def check_eval(d, ids, seed, model, log):
    d = Path(d); out, bad = {}, []
    try:
        m = json.loads((d / "metrics.json").read_text())
    except (OSError, ValueError) as e:
        return False, {"metrics": f"unreadable: {e}"}
    exp = {**DECODING, "seed": seed}
    dec = m.get("decoding", {})
    out["decoding_mismatch"] = {k: (dec.get(k), v) for k, v in exp.items() if dec.get(k) != v}
    out["task"], out["n"] = m.get("task"), m.get("n")
    out["model"] = m.get("model")
    if out["decoding_mismatch"]: bad.append("decoding")
    if m.get("task") != "musique": bad.append("task")
    if m.get("n") != len(ids): bad.append("n")
    if model and str(Path(m.get("model", "")).resolve()) != str(Path(model).resolve()) and m.get("model") != model: bad.append("model")
    for k in ("answer_f1", "answer_valid_rate"):
        if not isinstance(m.get(k), (int, float)): bad.append(k)
    want = set(ids); index = {e: i for i, e in enumerate(ids)}
    preds = jsonl(d / "predictions.jsonl"); meta = jsonl(d / "gen_meta.jsonl")
    gens = [p.stem for p in (d / "generations").glob("*.txt")] if (d / "generations").is_dir() else []
    for name, got in (("predictions", [r["example_id"] for r in preds]), ("gen_meta", [r["example_id"] for r in meta]), ("generations", gens)):
        c = Counter(got)
        out[name] = {"n": len(got), "duplicates": sum(1 for v in c.values() if v > 1), "missing": len(want - set(c)), "extra": len(set(c) - want)}
        if out[name]["duplicates"] or out[name]["missing"] or out[name]["extra"]: bad.append(name)
    mm = {r["example_id"]: r for r in meta}
    out["seed_mismatch"] = sum(1 for e, r in mm.items() if e in index and r.get("seed") != seed + index[e])
    out["token_mismatch"] = sum(1 for r in preds if r["example_id"] in mm and r.get("n_gen_tokens") != mm[r["example_id"]].get("n_gen_tokens"))
    if out["seed_mismatch"]: bad.append("seeds")
    if out["token_mismatch"]: bad.append("tokens")
    if log:
        txt = Path(log).read_text(errors="replace") if Path(log).exists() else None
        out["log_fallback_lines"] = None if txt is None else sum(txt.count(s) for s in FALLBACK)
        if txt is None or out["log_fallback_lines"]: bad.append("log")
    out["failed"] = bad
    return not bad, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir"); ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--eval-dir"); ap.add_argument("--data"); ap.add_argument("--split", default="train"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="", help="expected metrics.json model (default: <train-dir>/final)"); ap.add_argument("--log", default="")
    ap.add_argument("--record", default="")
    a = ap.parse_args()
    rec, ok = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, True
    if a.train_dir:
        t_ok, rec["train"] = check_train(a.train_dir, a.steps); ok &= t_ok
    if a.eval_dir:
        model = a.model or (str(Path(a.train_dir) / "final") if a.train_dir else "")
        e_ok, rec["eval"] = check_eval(a.eval_dir, split_ids(a.data, a.split), a.seed, model, a.log); ok &= e_ok
    rec["verdict"] = "PASS" if ok else "FAIL"
    if a.record:
        Path(a.record).parent.mkdir(parents=True, exist_ok=True); Path(a.record).write_text(json.dumps(rec, indent=1))
    print(rec["verdict"], json.dumps({k: v for k, v in rec.items() if k != "checked_at"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
