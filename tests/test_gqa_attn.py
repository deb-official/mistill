"""gqa_attn (rebuttal S2-C) on a tiny GQA Qwen3, against the stock sdpa path: prefill logits, a chunk fed against a
cache (logits), and the HeadTap leaf-mode gradients of a margin over a chunk (the prose-locus window attribution) are
equal. Run: python tests/test_gqa_attn.py"""
import sys
from pathlib import Path

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.intervene import HeadTap  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=8,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=256, attn_implementation="sdpa")
m = Qwen3ForCausalLM(cfg).eval()
for p in m.parameters():
    p.requires_grad_(False)
x = torch.randint(0, 200, (1, 60))
tap = HeadTap(m); tap.attach()


def run():
    out = {}
    with torch.no_grad(), tap.capturing_mean():
        out["prefill"] = m(x[:, :40]).logits[0].clone()
    cache = DynamicCache(config=m.config)
    with torch.no_grad():
        m(input_ids=x[:, :40], past_key_values=cache, use_cache=True)
    with torch.no_grad():
        out["chunk"] = m(input_ids=x[:, 40:52], past_key_values=cache, use_cache=True).logits[0].clone()
    cache.crop(40)
    with torch.enable_grad(), tap.leaf():
        lg = m(input_ids=x[:, 40:60], past_key_values=cache, use_cache=True).logits[0, -1]
        (lg[5] - lg[7]).backward()
    out["grad"] = torch.cat([tap.head_grads_all(l).reshape(-1) for l in tap.layers]).clone()
    tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
    return out


ref = run()
from mistill.gqa_attn import install  # noqa: E402
stats = install(m)
new = run()
for k in ("prefill", "chunk", "grad"):
    assert torch.allclose(ref[k], new[k], atol=1e-5, rtol=1e-4), (k, (ref[k] - new[k]).abs().max())
assert stats["calls"] > 0 and stats["fallback"] == 0, stats
print("gqa_attn OK", stats)
