"""AttentionCapture.attention_rows vs output_attentions on a tiny random Qwen3; gradient
flows through rows when detach=False. Run: python tests/test_attn_capture.py (needs torch,
transformers)."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import Qwen3Config, Qwen3ForCausalLM
from mistill.attn_capture import AttentionCapture

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=128, attn_implementation="eager")
m = Qwen3ForCausalLM(cfg).eval()
x = torch.randint(0, 200, (1, 24))
with torch.no_grad():
    ref = m(x, output_attentions=True).attentions            # tuple of (1, H, S, S)
cap = AttentionCapture(m, layers=[0, 1])
with cap.capturing(), torch.no_grad():
    m(x)
rows = cap.attention_rows(1, [3, 10, 23])
assert rows.shape == (4, 3, 24)
assert torch.allclose(rows, ref[1][0][:, [3, 10, 23]], atol=1e-5), (rows - ref[1][0][:, [3, 10, 23]]).abs().max()
assert torch.allclose(rows[2, 0, :4], cap.attention_row(1, 2, 3), atol=1e-6)
assert rows[:, 0, 4:].abs().max() == 0                         # causal mask
# restricted capture + differentiable rows
cap2 = AttentionCapture(m, layers=[0], query_positions=[5, 20], detach=False)
with cap2.capturing():
    out = m(x)
r2 = cap2.attention_rows(0)
assert r2.shape == (4, 2, 24) and r2.requires_grad
r2[:, :, :6].sum().backward()
assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if "layers.0.self_attn.q_proj" in n)
print("attn_capture OK")
