"""Student training fit check (DT-000 §0.1, check 3): does one teacher-forced training step at
the shortlist sequence length fit one GPU, and how long does it take?

Measures, for a student checkpoint and a sequence of `--seq-len` tokens whose last `--n-trace`
tokens are the supervised trace: peak memory and step time of forward + backward + optimizer
step under the configuration the trainer will use --
  * gradient checkpointing on,
  * logits only at trace positions (`logits_to_keep`), never over the prompt: the full-vocab
    logits tensor at every position is what made the earlier 8192-token measurement hit
    106 GiB (LOGBOOK 2026-09-07),
  * fp32 master weights under bf16 autocast (default) or bf16 parameters (`--bf16-params`),
  * micro-batch 1, AdamW.
Uses a real prompt + trace when given (`--prompt-file`, `--trace-file`; the chat template is
applied to the prompt as in training), else synthetic filler of the requested length -- the
memory is length-bound, not content-bound. Prints the numbers that go into the LOGBOOK.
"""
import argparse, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.losses import ce_chunked  # noqa: E402
from mistill.rope import yarn_config  # noqa: E402

GiB = 1024 ** 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--n-trace", type=int, default=3072)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--bf16-params", action="store_true", help="bf16 parameters instead of fp32 master + autocast")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--trace-file", default="")
    ap.add_argument("--yarn-factor", type=float, default=1.0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.bf16_params else torch.float32
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda:0", attn_implementation="sdpa", **yarn_config(args.model, args.yarn_factor))
    model.train()
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    tot = torch.cuda.get_device_properties(0).total_memory / GiB
    print(f"model {args.model}: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params, {'bf16' if args.bf16_params else 'fp32'} params, "
          f"{torch.cuda.memory_allocated() / GiB:.1f} GiB resident of {tot:.1f}, loaded in {time.time() - t0:.0f}s")

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text()
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(text, add_special_tokens=False).input_ids
        t_ids = tok(Path(args.trace_file).read_text(), add_special_tokens=False).input_ids if args.trace_file else []
        ids = p_ids + t_ids
        n_trace = len(t_ids) or args.n_trace
        print(f"real sequence: {len(p_ids)} prompt + {len(t_ids)} trace tokens")
    else:
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(100, min(tok.vocab_size, 50000), (args.seq_len,), generator=g).tolist()
        n_trace = args.n_trace
        print(f"synthetic sequence: {len(ids)} tokens, last {n_trace} supervised")
    x = torch.tensor([ids], device="cuda:0")
    labels = x[:, -n_trace:]

    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
    times = []
    for step in range(args.steps):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t1 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.bf16_params):
            out = model(input_ids=x, logits_to_keep=n_trace + 1)
            loss = ce_chunked(out.logits[0, :-1], labels[0])            # the trainer's chunked CE at the trace positions
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); dt = time.time() - t1
        pk = torch.cuda.max_memory_allocated() / GiB
        times.append(dt)
        print(f"step {step}: loss {loss.item():.3f}  {dt:.2f}s  peak {pk:.1f} GiB ({100 * pk / tot:.0f}% of card)")
    print(f"FIT: seq {len(ids)} trace {n_trace} peak {torch.cuda.max_memory_allocated() / GiB:.1f} GiB of {tot:.1f}, "
          f"step {min(times[1:] or times):.2f}s (best of {len(times)})")
    print("FIT_CHECK_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
