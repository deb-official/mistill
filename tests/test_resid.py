"""ResidTap (rebuttal S2-B) on a tiny random Qwen3: patching a position with its own captured residual is an exact
no-op; patching the LAST layer's output at the last position with a donor's vector gives exactly the donor's logits
there; patching an earlier position after layer l changes later positions only through layers > l (layers <= l at
later positions are untouched). Run: python tests/test_resid.py"""
import sys
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.resid import ResidTap  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=128, attn_implementation="sdpa")
m = Qwen3ForCausalLM(cfg).eval()
x = torch.randint(0, 200, (1, 20)); y = torch.randint(0, 200, (1, 20))
rt = ResidTap(m); rt.attach()
with torch.no_grad():
    lo_x = m(x).logits[0]
    with rt.capturing([0, 1, 2, 3], [5, 19]):
        m(x)
    cap_x = {l: v.clone() for l, v in rt.captured.items()}
    with rt.capturing([3], [19]):
        lo_y = m(y).logits[0]
    donor = rt.captured[3]
    # 1. own vector back in: exact no-op
    with rt.patching({1: ([5], cap_x[1][:1])}):
        lo_same = m(x).logits[0]
    assert torch.equal(lo_same, lo_x), (lo_same - lo_x).abs().max()
    # 2. last layer, last position, donor's vector -> donor's logits at that position, earlier positions unchanged
    with rt.patching({3: ([19], donor)}):
        lo_d = m(x).logits[0]
    assert torch.allclose(lo_d[19], lo_y[19], atol=1e-5), (lo_d[19] - lo_y[19]).abs().max()
    assert torch.equal(lo_d[:19], lo_x[:19])
    # 3. patch position 5 after layer 1: later positions' layer-0/1 residuals are untouched, layer-2 ones change
    hooks_out = {}
    def grab(l):
        def h(mod, a, o):
            hooks_out[l] = (o[0] if isinstance(o, tuple) else o)[0, 12].detach().clone()
        return h
    hs = [rt.blocks[l].register_forward_hook(grab(l)) for l in (0, 1, 2)]
    m(x); clean12 = dict(hooks_out)
    with rt.patching({1: ([5], torch.randn(1, 32))}):
        m(x)
    for h in hs:
        h.remove()
    assert torch.equal(hooks_out[0], clean12[0]) and torch.equal(hooks_out[1], clean12[1])
    assert not torch.allclose(hooks_out[2], clean12[2])
rt.detach()
print("resid OK")
