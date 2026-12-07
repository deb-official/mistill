#!/usr/bin/env python3
"""DT-004 TR-011 pack: vLLM generations on a MuSiQue set -> the teacher-run layout every consumer reads
(train_student.load_corpus, precompute_targets, eval_student, attribute_heads, the knock-in donors): examples/<ex>/trace.txt
(the generated text, verbatim; a missing `<think>` opener is prepended as for TR-009 so an unclosed block is invalid) and
record.json with answer_valid / think_closed / degenerate / pred / score (official EM / F1) / n_gen_tokens / hit_token_cap,
all through the task adapter (mistill.tasks.musique). Idempotent per example unless --force. Public data.

  python scripts/dt004/pack_traces.py --data $D/data/musique/mq_train --run $D/artifacts/TR-011 --model $D/models/Qwen3-14B
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import musique as mq   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--run", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--run-id", default=""); ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--force", action="store_true"); ap.add_argument("--no-tokens", action="store_true")
    args = ap.parse_args()
    data, run = Path(args.data), Path(args.run)
    man = {m["example_id"]: m for m in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
    meta = {}
    if (run / "gen_meta.jsonl").exists():
        for l in (run / "gen_meta.jsonl").read_text().splitlines():
            if l.strip():
                g = json.loads(l); meta[g["example_id"]] = g
    tok = None
    if not args.no_tokens:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
    gens = sorted((run / "generations").glob("*.txt")) if (run / "generations").exists() else []
    n_new = n_skip = n_unknown = 0
    agg = {"valid": 0, "closed": 0, "degenerate": 0, "cap": 0, "em": 0.0, "f1": 0.0, "words": []}
    for g in gens:
        ex = g.stem
        if ex not in man:
            n_unknown += 1; continue
        d = run / "examples" / ex
        if (d / "record.json").exists() and not args.force:
            n_skip += 1; continue
        text = g.read_text(); m = man[ex]; gm = meta.get(ex, {})
        n_gen = int(gm.get("n_gen_tokens", 0)) or (len(tok(text, add_special_tokens=False).input_ids) if tok else 0)
        norm = text if text.lstrip().startswith("<think>") else "<think>\n" + text
        hit = bool(n_gen >= args.max_new_tokens) or gm.get("finish") == "length"
        pred, valid = mq.parse_answer(norm, None, truncated=hit)
        degen = mq.degenerate(pred, n_gen, args.max_new_tokens) if valid else hit
        closed = "</think>" in norm
        think_text = norm.split("</think>", 1)[0] if closed else norm
        score = mq.score_example(pred if valid else "", m["gold"])
        rec = {"example_id": ex, "split": m.get("split"), "set": m.get("set"), "group_id": m.get("group_id"), "n_hops": m.get("n_hops"), "gold": m.get("gold"),
               "prompt_sha256": m.get("prompt_sha256"), "run_id": args.run_id or run.name, "sampler": "vllm", "model": args.model,
               "n_prompt_tokens": gm.get("n_prompt_tokens"), "n_gen_tokens": n_gen, "finish": gm.get("finish"), "think_closed": closed,
               "answer_valid": valid, "degenerate": bool(degen), "hit_token_cap": hit, "max_new_tokens": args.max_new_tokens,
               "gen_chars": len(text), "think_chars": len(think_text), "think_tokens": (len(tok(think_text, add_special_tokens=False).input_ids) if tok else None),
               "pred": pred, "score": score, "answer_words": len(pred.split()),
               "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": gm.get("seed")},
               "chunk_wall_s": gm.get("chunk_wall_s"), "chunk_n": gm.get("chunk_n"), "packed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "trace.txt").exists():
            (d / "trace.txt").write_text(norm)
        (d / "record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        n_new += 1
        agg["valid"] += valid; agg["closed"] += closed; agg["degenerate"] += bool(degen); agg["cap"] += hit; agg["em"] += score["em"]; agg["f1"] += score["f1"]; agg["words"].append(len(pred.split()))
    n = max(n_new, 1)
    print(f"packed {n_new} new ({n_skip} skipped, {n_unknown} not in manifest): valid {agg['valid']}/{n_new}, closed {agg['closed']}, degenerate {agg['degenerate']}, cap {agg['cap']}, "
          f"EM {agg['em'] / n:.3f} F1 {agg['f1'] / n:.3f}, answer words mean {sum(agg['words']) / n:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
