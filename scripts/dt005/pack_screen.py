"""DT-005 screen: vLLM generations of a rendered batch -> the teacher-run layout (examples/<ex>/{trace.txt, record.json}) through
the task registry (any task with parse_answer / score_example / degenerate), as scripts/dt004/pack_traces.py does for MuSiQue
(left unchanged: it is pinned in the DT-004 lock). A missing `<think>` opener is prepended so an unclosed block is invalid.
Every manifest row without a generation is reported, never dropped silently.

  python scripts/dt005/pack_screen.py --task eurlex --data $D/data/eurlex57k/screen/b0 --run $A/DT-005/eurlex/TR-b0 --model $D/models/Qwen3-14B
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import TASK_NAMES, get_task   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--max-new-tokens", type=int, default=16384); ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    task = get_task(args.task)
    data, run = Path(args.data), Path(args.run)
    man = {m["example_id"]: m for m in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
    meta = {}
    if (run / "gen_meta.jsonl").exists():
        for l in (run / "gen_meta.jsonl").read_text().splitlines():
            if l.strip():
                g = json.loads(l); meta[g["example_id"]] = g
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    n_new = n_skip = 0
    missing = [ex for ex in man if not (run / "generations" / f"{ex}.txt").exists()]
    for ex, m in man.items():
        g = run / "generations" / f"{ex}.txt"
        if not g.exists():
            continue
        d = run / "examples" / ex
        if (d / "record.json").exists() and not args.force:
            n_skip += 1; continue
        text = g.read_text(); gm = meta.get(ex, {})
        n_gen = int(gm.get("n_gen_tokens", 0)) or len(tok(text, add_special_tokens=False).input_ids)
        norm = text if text.lstrip().startswith("<think>") else "<think>\n" + text
        hit = bool(n_gen >= args.max_new_tokens) or gm.get("finish") == "length"
        pred, valid = task.parse_answer(norm, None, truncated=hit)
        degen = task.degenerate(pred, n_gen, args.max_new_tokens) if valid else hit
        closed = "</think>" in norm
        think = norm.split("</think>", 1)[0] if closed else norm
        rec = {"example_id": ex, "split": m.get("split"), "set": m.get("set"), "source_id": m.get("source_id"), "gold": m.get("gold"),
               "prompt_sha256": m.get("prompt_sha256"), "run_id": run.name, "sampler": "vllm", "model": args.model, "task": args.task,
               "n_prompt_tokens": gm.get("n_prompt_tokens"), "n_gen_tokens": n_gen, "finish": gm.get("finish"), "think_closed": closed,
               "answer_valid": bool(valid), "degenerate": bool(degen), "hit_token_cap": hit, "max_new_tokens": args.max_new_tokens,
               "think_tokens": len(tok(think, add_special_tokens=False).input_ids), "pred": pred,
               "score": task.score_example(pred if valid else [], m.get("gold")), "seed": gm.get("seed"), "packed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        d.mkdir(parents=True, exist_ok=True)
        (d / "trace.txt").write_text(norm)
        (d / "record.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        n_new += 1
    recs = [json.loads((run / "examples" / ex / "record.json").read_text()) for ex in man if (run / "examples" / ex / "record.json").exists()]
    agg = task.aggregate([{"pred": r["pred"], "gold": r["gold"], "answer_valid": r["answer_valid"], "hit_cap": r["hit_token_cap"],
                           "n_gen_tokens": r["n_gen_tokens"]} for r in recs]) if recs else {}
    agg.pop("per_instance", None)
    summ = {"run": str(run), "task": args.task, "n_manifest": len(man), "n_packed": len(recs), "new": n_new, "skipped": n_skip,
            "missing_generations": missing, "valid": sum(r["answer_valid"] for r in recs), "think_closed": sum(r["think_closed"] for r in recs),
            "hit_cap": sum(r["hit_token_cap"] for r in recs), "degenerate": sum(r["degenerate"] for r in recs), **agg}
    (run / "PACK.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
