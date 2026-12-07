"""Memory-light attention for gradient forwards against a long KV cache (rebuttal S2-C, QwQ-32B locus pass).

transformers' sdpa path passes an explicit causal mask for a chunk fed against a cache and, whenever a mask is
present, materializes repeat_kv copies of every KV head to all query heads. Under autograd those copies are saved for
the backward: for a 64-layer GQA model at ~120k cached tokens that is ~2.4 GB per layer, ~156 GB in all, which is what
OOMs the prose-locus window attribution of QwQ-32B on a 178 GB B200 (HD-001's 40-layer 14B teacher just fitted on an
H200).

`install(model)` fronts the "sdpa" attention function (the instance the modeling code reads; config untouched) with one
that calls torch's scaled_dot_product_attention with enable_gqa=True and the chunk's causality expressed as
`causal_lower_right(q_len, k_len)` -- query i of a chunk of length L appended to a cache sees keys [0, k_len - L + i],
which is exactly the mask transformers builds when there is no padding. No KV head is repeated and no mask is
materialized. Only for the configurations this code base runs: batch 1, no padding, causal decoder. The wrapper ignores
the incoming mask (it is the plain causal one there) and falls back to the original function for batch > 1.
Checked against the stock path on a tiny GQA Qwen3 (tests/test_gqa_attn.py): logits and leaf gradients equal.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def install(model):
    from torch.nn.attention.bias import causal_lower_right
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    impl = getattr(model.config, "_attn_implementation", "sdpa")
    if impl != "sdpa":
        raise RuntimeError(f"gqa_attn fronts the sdpa attention function; the model runs {impl!r}")
    orig = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if getattr(orig, "_mistill_gqa", False):
        return
    stats = {"calls": 0, "fallback": 0}

    def wrapper(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        b, H, L, d = query.shape
        S = key.shape[2]
        if b != 1 or kw.get("output_attentions"):
            stats["fallback"] += 1
            return orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
        stats["calls"] += 1
        mask = causal_lower_right(L, S) if L > 1 else None
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.0, scale=scaling,
                                             enable_gqa=key.shape[1] != H)
        return out.transpose(1, 2).contiguous(), None

    wrapper._mistill_gqa = True
    wrapper.stats = stats
    ALL_ATTENTION_FUNCTIONS["sdpa"] = wrapper
    return stats
