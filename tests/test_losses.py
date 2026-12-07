"""Tensor-level tests for mistill.losses (DT-000). Run: python tests/test_losses.py (needs torch)"""
import math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.losses import (attention_bucket_kl, hidden_mse, kl_topk, l_cot, pool_attention, student_bins,
                            teacher_topk, uld_chunked, uld_topk, uniform_layer_map)

torch.manual_seed(0)
T, V, k = 7, 50, 8
lt = torch.randn(T, V) * 3
ids, lp, tail = teacher_topk(lt, k)
assert ids.shape == (T, k) and torch.allclose(lp.exp().sum(-1) + tail.exp(), torch.ones(T), atol=1e-5)
# KL is zero when the student equals the teacher, positive otherwise, and zero-tail is exact
assert kl_topk(lt, ids, lp, tail).abs() < 1e-5
ls = lt + torch.randn(T, V)
assert kl_topk(ls, ids, lp, tail) > 0
full = (torch.softmax(lt, -1) * (torch.log_softmax(lt, -1) - torch.log_softmax(ls, -1))).sum(-1).mean()
ids_all, lp_all, tail_all = teacher_topk(lt, V)
assert torch.allclose(kl_topk(ls, ids_all, lp_all, tail_all), full, atol=1e-4)       # k = V recovers the full KL
assert kl_topk(ls, ids, lp, tail) <= full + 1e-5                                      # binned KL is a lower bound
tokens = lt.argmax(-1)
loss, parts = l_cot(ls, tokens, ids, lp, tail, lambda_kl=0.5)
assert math.isclose(loss.item(), parts["ce"].item() + 0.5 * parts["kl"].item(), rel_tol=1e-5)
# chunked == unchunked, values and gradients (chunk smaller than T)
import mistill.losses as L
ls_g = ls.clone().requires_grad_(True)
full = torch.nn.functional.cross_entropy(ls_g.float(), tokens) + 0.5 * kl_topk(ls_g, ids, lp, tail); full.backward(); g_full = ls_g.grad.clone(); ls_g.grad = None
L.CHUNK = 3
chunked, _ = l_cot(ls_g, tokens, ids, lp, tail, lambda_kl=0.5); chunked.backward()
assert torch.allclose(full, chunked, atol=1e-5) and torch.allclose(g_full, ls_g.grad, atol=1e-6)
assert torch.allclose(uld_chunked(ls, lp, tail), uld_topk(ls, lp, tail), atol=1e-5)
L.CHUNK = 1024

# ULD over the same bins: zero when the student equals the teacher, positive otherwise, tokenizer-free
assert uld_topk(lt, lp, tail).abs() < 1e-4 and uld_topk(ls, lp, tail) > 0
assert uld_topk(torch.randn(T, 37) * 3, lp, tail) > 0                             # a different vocabulary size works
# attention pooling: rows still sum to one; equal attention -> zero KL; different -> positive
H, Q, K, B = 3, 4, 10, 4
att = torch.softmax(torch.randn(H, Q, K), -1)
tb = torch.tensor([0, 1, 1, 2, 2, 2, 3, 3, 0, 1])
pooled = pool_attention(att, tb, B)
assert pooled.shape == (H, Q, B) and torch.allclose(pooled.sum(-1), torch.ones(H, Q), atol=1e-5)
assert torch.allclose(pooled[:, :, 2], att[:, :, 3:6].sum(-1))
assert attention_bucket_kl(att, att, tb, tb, B) < 1e-6
# a student with a different tokenisation (more tokens) but the same bucket mass -> zero KL
att_s = torch.zeros(2, Q, 12); tb_s = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 1])
pt = pool_attention(att, tb, B).mean(0)                                            # (Q, B)
for b in range(B):
    cols = (tb_s == b).nonzero().flatten()
    att_s[:, :, cols] = (pt[:, b] / len(cols)).unsqueeze(0).unsqueeze(-1)
assert attention_bucket_kl(att, att_s, tb, tb_s, B) < 1e-5
att2 = torch.softmax(torch.randn(H, Q, K) * 3, -1)
assert attention_bucket_kl(att, att2, tb, tb, B) > 1e-3

# hidden MSE with an adapter; layer map
ad = torch.nn.Linear(8, 16)
hs, ht = torch.randn(Q, 8), torch.randn(Q, 16)
assert hidden_mse(hs, ht, ad) > 0 and hidden_mse(ht, ht) == 0
assert uniform_layer_map(4, 8) == [(0, 0), (1, 2), (2, 4), (3, 6)]
assert uniform_layer_map(36, 40, n_pairs=4) == [(8, 9), (17, 19), (26, 29), (35, 39)]
print("losses OK")
