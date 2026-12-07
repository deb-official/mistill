#!/usr/bin/env python3
"""DT-003 A1: the behavioural half's generations -- vLLM with the eval's decoding (temperature 0.6, top-p 0.95,
top-k 20, 16,384 generated-token cap, thinking on, static YaRN via hf_overrides: `vllm_generate.py`'s kit, one engine
per arm here so that every condition x sample of an arm runs through one model load). The sampling key is
(case index, sample index) -- `ef_common.sample_seed` -- shared by the four conditions (the condition is NOT in the
key): pairing, not determinism. Memo A1 §1.3; PLAN §1.2.

Reads the condition sets <data-root>/<prefix>_<cond>/ (identical case order; asserted) and writes per condition
<out>/<cond>/generations/<case>__s<k>.txt + <out>/<cond>/gen_meta.jsonl (case, sample, seed, token counts, finish),
<out>/config.json and <out>/timing.json (load and generation wall, tokens / s -- the Stage 5 throughput benchmark
feeds on it). Resumable per generation file; --stop-after starts no new chunk past the budget. Runs under envs/opd
(source slurm/vllm_env.sh); prints counts only.

  ( source slurm/vllm_env.sh; python scripts/rebuttal/ef_generate.py --model $D/models/Qwen3-14B --yarn-factor 4.0 \
      --data-root $D/data/mimic4 --set-prefix ef_smoke3 --n-samples 2 --out $D/artifacts/REBUTTAL/A1/smoke_dev3/gen/teacher )
  ( ... --model $D/artifacts/DT-001/runs/Qwen3-4B__mech__s0/final --yarn-factor 2.0 ... --out .../gen/Qwen3-4B__mech__s0 )
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ef_common import CONDS, load_jsonl, sample_seed, set_dir      # noqa: E402
from mistill.rope import max_len, yarn_config                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--set-prefix", default="ef_dev")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--n-samples", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yarn-factor", type=float, default=1.0, help="Qwen3-14B: 4.0; Qwen3-4B students: 2.0; SmolLM3: 1.0")
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--no-thinking", action="store_true", help="omit enable_thinking=True (the eval passes it for every arm)")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N cases")
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    args = ap.parse_args()
    conds = [c for c in args.conds.split(",") if c]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mans = {c: load_jsonl(set_dir(args.data_root, args.set_prefix, c) / "manifest.jsonl") for c in conds}
    ids = [m["example_id"] for m in mans[conds[0]]]
    for c in conds[1:]:
        assert [m["example_id"] for m in mans[c]] == ids, f"case order differs between {conds[0]} and {c}"
    if args.limit:
        ids = ids[: args.limit]
    index = {cid: i for i, cid in enumerate(ids)}
    reqs = []
    for c in conds:
        (out / c / "generations").mkdir(parents=True, exist_ok=True)
        for cid in ids:
            for k in range(args.n_samples):
                if not (out / c / "generations" / f"{cid}__s{k}.txt").exists():
                    reqs.append((c, cid, k, sample_seed(args.seed_base, index[cid], k)))
    cfg = {"model": args.model, "yarn_factor": args.yarn_factor, "decoding": {"temperature": args.temperature, "top_p": args.top_p,
           "top_k": args.top_k, "max_new_tokens": args.max_new_tokens, "thinking": not args.no_thinking, "seed_base": args.seed_base,
           "seed_rule": "seed_base + 1000 * case_index + sample"}, "set_prefix": args.set_prefix, "conds": conds, "n_cases": len(ids),
           "n_samples": args.n_samples, "backend": "vllm", "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"ef_generate: {len(ids)} cases x {len(conds)} conditions x {args.n_samples} samples = {len(ids) * len(conds) * args.n_samples} "
          f"generations, {len(reqs)} to do", flush=True)
    if not reqs:
        print("EF_GENERATE_DONE", flush=True); return 0
    t_load = time.time()
    from vllm import LLM, SamplingParams
    mml = args.max_model_len or max_len(args.model, args.yarn_factor)
    llm = LLM(model=args.model, max_model_len=mml, gpu_memory_utilization=args.gpu_mem, dtype="bfloat16", enable_prefix_caching=True,
              hf_overrides=yarn_config(args.model, args.yarn_factor) or None, tensor_parallel_size=args.tensor_parallel)
    tok = llm.get_tokenizer()
    t_load = time.time() - t_load

    def chat(p):                                   # identical to vllm_generate.chat / train_student.chat_prefix
        kw = {} if args.no_thinking else {"enable_thinking": True}
        try:
            return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)
        except TypeError:
            return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)

    t0 = time.time(); n_gen_tok = n_prompt_tok = n_done = 0
    for s in range(0, len(reqs), args.chunk):
        if args.stop_after and time.time() - t0 > args.stop_after:
            print(f"stop-after budget spent with {len(reqs) - s} left; rerun to resume", flush=True); break
        batch = reqs[s:s + args.chunk]; tc = time.time()
        prompts = [chat((set_dir(args.data_root, args.set_prefix, c) / cid / "prompt.txt").read_text()) for c, cid, k, _ in batch]
        sps = [SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_tokens=args.max_new_tokens, seed=seed)
               for _, _, _, seed in batch]
        outs = llm.generate(prompts, sps)
        tc = time.time() - tc
        for (c, cid, k, seed), o in zip(batch, outs):
            (out / c / "generations" / f"{cid}__s{k}.txt").write_text(o.outputs[0].text)
            ng, npt = len(o.outputs[0].token_ids), len(o.prompt_token_ids)
            n_gen_tok += ng; n_prompt_tok += npt; n_done += 1
            with open(out / c / "gen_meta.jsonl", "a") as f:
                f.write(json.dumps({"example_id": cid, "sample": k, "cond": c, "seed": seed, "case_index": index[cid], "n_gen_tokens": ng,
                                    "finish": o.outputs[0].finish_reason, "n_prompt_tokens": npt, "chunk_wall_s": round(tc, 1),
                                    "chunk_n": len(batch), "max_new_tokens": args.max_new_tokens, "yarn_factor": args.yarn_factor,
                                    "backend": "vllm", "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        print(f"  {min(s + args.chunk, len(reqs))}/{len(reqs)} ({time.time() - t0:.0f}s; chunk {tc:.0f}s, "
              f"{sum(len(o.outputs[0].token_ids) for o in outs) / max(tc, 1e-9):.0f} gen tok/s)", flush=True)
    gen_s = time.time() - t0
    timing = {"model": args.model, "load_s": round(t_load, 1), "gen_s": round(gen_s, 1), "n_generations": n_done,
              "prompt_tokens": n_prompt_tok, "gen_tokens": n_gen_tok, "gen_tok_per_s": round(n_gen_tok / max(gen_s, 1e-9), 1),
              "chunk": args.chunk, "n_samples": args.n_samples, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    prev = json.loads((out / "timing.json").read_text()) if (out / "timing.json").exists() else []
    (out / "timing.json").write_text(json.dumps((prev if isinstance(prev, list) else [prev]) + [timing], indent=1))
    print(f"timing: load {t_load:.0f}s, {n_done} generations in {gen_s:.0f}s, {n_gen_tok:,} gen tokens ({timing['gen_tok_per_s']} tok/s), "
          f"{n_prompt_tok:,} prompt tokens", flush=True)
    print("EF_GENERATE_DONE", flush=True)
    import psutil                                  # vllm_generate.py: the engine-core teardown hangs at exit; leave hard
    for c in psutil.Process().children(recursive=True):
        try:
            c.kill()
        except psutil.Error:
            pass
    os._exit(0)


if __name__ == "__main__":
    main()
