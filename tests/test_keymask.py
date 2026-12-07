"""KeyMask (rebuttal S2-A) on a tiny random Qwen3 with sdpa, against independent computations:
  pass-through and empty masks leave the logits unchanged; under a mask on (layer l, head h) the other heads of
  layer l and every earlier layer are bit-identical; keeping a single key p makes head h's output exactly V[p] of
  its KV group; removing one key p equals the eager attention row with p zeroed and renormalized, times V.
Run: python tests/test_keymask.py (needs torch, transformers)."""
import sys
from pathlib import Path

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.intervene import HeadTap  # noqa: E402
from mistill.keymask import KeyMask  # noqa: E402

torch.manual_seed(0)
kw = dict(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
          num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
m = Qwen3ForCausalLM(Qwen3Config(**kw, attn_implementation="sdpa")).eval()
me = Qwen3ForCausalLM(Qwen3Config(**kw, attn_implementation="eager")).eval()
me.load_state_dict(m.state_dict())
T = 30
x = torch.randint(0, 200, (1, T + 1))
H, d, G = 4, 8, 2                       # heads, head_dim, query heads per KV head
L, h = 1, 3                             # the intervened head

tap = HeadTap(m); tap.attach()
km = KeyMask(m); km.attach()


def step(spec=None):
    cache = DynamicCache(config=m.config)
    with torch.no_grad():
        m(input_ids=x[:, :T], past_key_values=cache, use_cache=True)
        if spec is None:
            with tap.capturing():
                lo = m(input_ids=x[:, T:T + 1], past_key_values=cache, use_cache=True).logits[0, -1]
        else:
            with km.masking(spec), tap.capturing():
                lo = m(input_ids=x[:, T:T + 1], past_key_values=cache, use_cache=True).logits[0, -1]
    return lo, {l: v.clone() for l, v in tap.captured.items()}, cache


lo0, cap0, cache0 = step()
lo_pass, cap_pass, _ = step({L + 10: [(h, [])]})
assert torch.equal(lo0, lo_pass), "pass-through changed the logits"
lo_empty, cap_empty, _ = step({L: [(h, [])]})
assert torch.allclose(lo0, lo_empty, atol=1e-5), (lo0 - lo_empty).abs().max()

# keep a single key p: head h's output is V[p] of its KV group
p = 7
lo1, cap1, cache1 = step({L: [(h, [j for j in range(T + 1) if j != p])]})
V = cache1.layers[L].values[0, h // G]                      # (T+1, d)
got = cap1[L].view(H, d)[h]
assert torch.allclose(got, V[p], atol=1e-5), (got - V[p]).abs().max()
for hh in range(H):
    if hh != h:
        assert torch.equal(cap1[L].view(H, d)[hh], cap_empty[L].view(H, d)[hh]), f"head {hh} of L{L} changed"
assert torch.equal(cap1[0], cap_empty[0]), "an earlier layer changed"
assert not torch.allclose(lo1, lo0), "masking every key but one left the logits unchanged"

# remove one key p: eager row with p zeroed and renormalized
with torch.no_grad():
    att = me(input_ids=x, output_attentions=True).attentions[L][0, h, T]     # (T+1,)
w = att.clone(); w[p] = 0; w = w / w.sum()
_, cap2, cache2 = step({L: [(h, [p])]})
V2 = cache2.layers[L].values[0, h // G]
exp = w @ V2
got2 = cap2[L].view(H, d)[h]
assert torch.allclose(got2, exp, atol=1e-5), (got2 - exp).abs().max()
# and the unmasked head output equals the eager row times V (the reference is right)
assert torch.allclose(cap0[L].view(H, d)[h], att @ V2, atol=1e-5)
assert km.calls >= 3
km.detach()
print("keymask OK")
