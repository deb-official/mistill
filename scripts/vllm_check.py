"""Does vLLM (envs/opd) run a student on the shortlist prompts, and how fast? DT-000 eval backend check."""
import json, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.rope import max_len, yarn_config  # noqa: E402
model, data, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
yarn = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()][:n]
llm = LLM(model=model, max_model_len=max_len(model, yarn), gpu_memory_utilization=0.85, dtype="bfloat16", enable_prefix_caching=True, hf_overrides=yarn_config(model, yarn) or None)
tok = llm.get_tokenizer()
prompts = []
for m in man:
    p = (data / m["example_id"] / "prompt.txt").read_text()
    try:
        prompts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=True))
    except TypeError:
        prompts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True))
t0 = time.time()
outs = llm.generate(prompts, [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=16384, seed=i) for i in range(len(prompts))])
dt = time.time() - t0
ntok = sum(len(o.outputs[0].token_ids) for o in outs)
print(f"VLLM_OK {len(outs)} prompts, {ntok} generated tokens in {dt:.0f}s = {ntok / dt:.0f} tok/s, {dt / len(outs):.0f} s/prompt")
print(repr(outs[0].outputs[0].text[-300:]))
import os, psutil
for c in psutil.Process().children(recursive=True): c.kill()
os._exit(0)          # vLLM teardown hangs at exit (see vllm_generate.py)
