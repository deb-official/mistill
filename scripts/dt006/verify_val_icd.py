#!/usr/bin/env python3
"""DT-006 Stage 1b-λ -- per-id acceptance check of an ICD validation eval: the ICD analogue of scripts/dt004/verify_eval.py's
--eval-dir check, which is MuSiQue-specific (task 'musique', YaRN 1.0, answer_f1). Playbook 65: a backend label can lie --
eval_student.py labels a run `vllm` whenever generation metadata exists, even after a partial HF fallback -- so a validation
score enters the λ selection only when this passes. Counts, ids, seeds and token counts only; no generation or note text is read.

Checks: metrics.json parses; split == --split; n == the split's id count; decoding == {temperature 0.6, top_p 0.95, top_k 20,
max_new_tokens 16384, yarn_factor --yarn-factor, backend vllm, seed --seed}; model == --model; micro_f1 and answer_valid_rate
numeric; predictions / gen_meta / generations (<id>.txt) each cover exactly the split's ids once; every gen_meta seed = seed + the
id's index in the split (eval_student.py's per-example rule); every gen_meta yarn_factor / max_new_tokens equal the decoding block's;
n_gen_tokens agree between prediction and gen_meta; with --m1, mechanism.json present with P2C n_events > 0 (the tie-break input);
with --log (repeatable), every log exists and none holds a vLLM-failure / HF-fallback line.
Writes --record (JSON with every check) and exits 0 on PASS, 1 on FAIL.

  python scripts/dt006/verify_val_icd.py --eval-dir $A/DT-001/eval/<cell>_val --data $D/data/mimic4/tr006k --split val \
      --model $A/DT-001/runs/<cell>/final --m1 --log <slurm .out> --log <slurm .err> --record $A/DT-001/eval/_verify/<cell>_val.json
"""
import argparse, json, time
from collections import Counter
from pathlib import Path

FALLBACK = ("falling back to HF", "vLLM generation failed")


def jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def split_ids(data, split):
    return [m["example_id"] for m in jsonl(Path(data) / "manifest.jsonl") if m.get("split", split) == split]


def check(a):
    d, out, bad = Path(a.eval_dir), {}, []
    ids = split_ids(a.data, a.split); want, index = set(ids), {e: i for i, e in enumerate(ids)}
    out["split_ids"] = len(ids)
    try:
        m = json.loads((d / "metrics.json").read_text())
    except (OSError, ValueError) as e:
        return False, {"metrics": f"unreadable: {e}"}
    exp = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 16384, "yarn_factor": a.yarn_factor, "backend": "vllm", "seed": a.seed}
    dec = m.get("decoding", {})
    out["decoding_mismatch"] = {k: (dec.get(k), v) for k, v in exp.items() if dec.get(k) != v}
    if out["decoding_mismatch"]: bad.append("decoding")
    out["split"], out["n"], out["model"], out["micro_f1"], out["answer_valid_rate"] = m.get("split"), m.get("n"), m.get("model"), m.get("micro_f1"), m.get("answer_valid_rate")
    if m.get("split") != a.split: bad.append("split")
    if m.get("n") != len(ids) or not ids: bad.append("n")
    if a.model and m.get("model") != a.model and str(Path(m.get("model", "")).resolve()) != str(Path(a.model).resolve()): bad.append("model")
    for k in ("micro_f1", "answer_valid_rate"):
        if not isinstance(m.get(k), (int, float)): bad.append(k)
    preds, meta = jsonl(d / "predictions.jsonl"), jsonl(d / "gen_meta.jsonl")
    gens = [p.stem for p in (d / "generations").glob("*.txt")] if (d / "generations").is_dir() else []
    for name, got in (("predictions", [r["example_id"] for r in preds]), ("gen_meta", [r["example_id"] for r in meta]), ("generations", gens)):
        c = Counter(got)
        out[name] = {"n": len(got), "duplicates": sum(1 for v in c.values() if v > 1), "missing": len(want - set(c)), "extra": len(set(c) - want)}
        if out[name]["duplicates"] or out[name]["missing"] or out[name]["extra"]: bad.append(name)
    mm = {r["example_id"]: r for r in meta}
    out["seed_mismatch"] = sum(1 for e, r in mm.items() if e in index and r.get("seed") != a.seed + index[e])
    out["meta_decoding_mismatch"] = sum(1 for r in meta if r.get("yarn_factor") != a.yarn_factor or r.get("max_new_tokens") != exp["max_new_tokens"])
    out["token_mismatch"] = sum(1 for r in preds if r["example_id"] in mm and r.get("n_gen_tokens") != mm[r["example_id"]].get("n_gen_tokens"))
    for k, tag in (("seed_mismatch", "seeds"), ("meta_decoding_mismatch", "meta_decoding"), ("token_mismatch", "tokens")):
        if out[k]: bad.append(tag)
    if a.m1:
        try:
            p2c = (json.loads((d / "mechanism.json").read_text()).get("P2C") or {})
            out["m1_p2c"] = {"n_events": p2c.get("n_events"), "frac_positive": p2c.get("frac_positive")}
            if not p2c.get("n_events"): bad.append("m1")
        except (OSError, ValueError) as e:
            out["m1_p2c"] = f"unreadable: {e}"; bad.append("m1")
    if a.log:
        out["logs"] = {}
        for lg in a.log:
            txt = Path(lg).read_text(errors="replace") if Path(lg).exists() else None
            out["logs"][lg] = None if txt is None else sum(txt.count(s) for s in FALLBACK)
            if txt is None or out["logs"][lg]: bad.append("log")
    out["failed"] = sorted(set(bad))
    return not bad, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True); ap.add_argument("--data", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--yarn-factor", type=float, default=2.0)
    ap.add_argument("--model", default=""); ap.add_argument("--m1", action="store_true"); ap.add_argument("--log", action="append", default=[])
    ap.add_argument("--record", default="")
    a = ap.parse_args()
    ok, rec = check(a)
    rec = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "eval_dir": a.eval_dir, "verdict": "PASS" if ok else "FAIL", **rec}
    if a.record:
        Path(a.record).parent.mkdir(parents=True, exist_ok=True); Path(a.record).write_text(json.dumps(rec, indent=1))
    print(rec["verdict"], json.dumps({k: v for k, v in rec.items() if k not in ("checked_at", "eval_dir")}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
