"""Generation with vLLM for eval_student.py (runs under envs/opd). Writes
<out>/generations/<example_id>.txt (+ gen_meta.jsonl: token counts, finish reason) for every
example of the split that has no generation yet; eval_student.py then scores them in the
analysis env. Decoding = the teacher's (temperature 0.6 / top-p 0.95 / top-k 20), seeded per
example (seed + index in the split), cap = the teacher's 16,384; static YaRN on the model via
hf_overrides when --yarn-factor > 1 (mistill.rope). Prefix caching makes the shared candidate
block cheap across a batch."""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.rope import max_len, yarn_config  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True); ap.add_argument("--thinking", action="store_true"); ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--max-model-len", type=int, default=0, help="0: the model's window after YaRN"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=32)
    # DT-002 (PLAN/DT-002-QWQ.md D9): the 32B teacher's traces are sampled here over several GPUs; defaults keep the
    # evaluator's single-GPU behaviour. --split all keeps every manifest row (the dtk manifest interleaves train / test);
    # --stop-after starts no new chunk past the budget, so a 4-h devel shard resumes cleanly (generations are per example).
    ap.add_argument("--tensor-parallel", type=int, default=1, help="vLLM tensor_parallel_size")
    ap.add_argument("--stop-after", type=float, default=0, help="seconds; start no new chunk after this (0 = no limit)")
    ap.add_argument("--shard", default="", help="i/n: this process takes every n-th example of the split (two generators on disjoint subsets; resume by file)")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    (out / "generations").mkdir(parents=True, exist_ok=True)
    man = [m for m in (json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()) if args.split == "all" or m.get("split", args.split) == args.split][: args.limit or None]
    index = {m["example_id"]: i for i, m in enumerate(man)}
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        man_shard = [m for j, m in enumerate(man) if j % n == i]
    else:
        man_shard = man
    todo = [m for m in man_shard if not (out / "generations" / f"{m['example_id']}.txt").exists()]
    print(f"vllm: {len(man)} {args.split} examples{f', shard {args.shard}: {len(man_shard)}' if args.shard else ''}, {len(todo)} to generate", flush=True)
    if todo:
        from vllm import LLM, SamplingParams
        mml = args.max_model_len or max_len(args.model, args.yarn_factor)
        llm = LLM(model=args.model, max_model_len=mml, gpu_memory_utilization=0.88, dtype="bfloat16", enable_prefix_caching=True,
                  hf_overrides=yarn_config(args.model, args.yarn_factor) or None, tensor_parallel_size=args.tensor_parallel)
        tok = llm.get_tokenizer()
        def chat(p):
            # identical to train_student.chat_prefix: the flag is passed only when set -- passing
            # enable_thinking=False put SmolLM3-3B into its /no_think template at evaluation while it
            # had trained under the template default (/think): its students then skipped reasoning
            kw = {"enable_thinking": True} if args.thinking else {}
            try:
                return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        def sp(m):
            return SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_tokens=args.max_new_tokens, seed=args.seed + index[m["example_id"]])
        t0 = time.time()
        for s in range(0, len(todo), args.chunk):
            if args.stop_after and time.time() - t0 > args.stop_after:
                print(f"stop-after budget spent with {len(todo) - s} left; rerun to resume", flush=True); break
            batch = todo[s:s + args.chunk]; tc = time.time()
            outs = llm.generate([chat((data / m["example_id"] / "prompt.txt").read_text()) for m in batch], [sp(m) for m in batch])
            tc = time.time() - tc
            with open(out / "gen_meta.jsonl", "a") as f:
                for m, o in zip(batch, outs):
                    (out / "generations" / f"{m['example_id']}.txt").write_text(o.outputs[0].text)
                    f.write(json.dumps({"example_id": m["example_id"], "n_gen_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                                        "n_prompt_tokens": len(o.prompt_token_ids), "seed": args.seed + index[m["example_id"]],
                                        "chunk_wall_s": round(tc, 1), "chunk_n": len(batch), "tensor_parallel": args.tensor_parallel,
                                        "max_new_tokens": args.max_new_tokens, "yarn_factor": args.yarn_factor, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
            print(f"  {min(s + args.chunk, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s; chunk {tc:.0f}s, "
                  f"{sum(len(o.outputs[0].token_ids) for o in outs) / max(tc, 1e-9):.0f} gen tok/s)", flush=True)
    print("VLLM_GENERATE_DONE", flush=True)
    # vLLM's engine-core teardown hung at interpreter exit (0.29.0: the process kept 87 GB of the
    # card at 0% for 20+ min and the caller waited on it), and a bare os._exit leaves the engine
    # subprocess alive holding the card (the scorer then OOMs). Everything is on disk: kill the
    # children, then leave hard.
    import psutil
    for c in psutil.Process().children(recursive=True):
        try:
            c.kill()
        except psutil.Error:
            pass
    os._exit(0)


if __name__ == "__main__":
    # vLLM spawns (rather than forks) its engine-core process when CUDA is already initialized in the parent, and a
    # spawned child re-imports this module: the guard keeps the child from re-running the script (box, TP = 2, 2026-10-12).
    main()
