"""Rebuttal W2.1: per-position weights in l_cot / ce_chunked (event-weighted CoT-KD control)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.losses import ce_chunked, l_cot, student_bins  # noqa: E402


def test_weights_identity_and_extra():
    torch.manual_seed(0)
    T, V, k = 50, 97, 5
    logits = torch.randn(T, V, requires_grad=True)
    tokens = torch.randint(0, V, (T,))
    top_ids = torch.randint(0, V, (T, k)); lp = torch.log_softmax(torch.randn(T, k + 1), -1)
    top_lp, log_tail = lp[:, :k], lp[:, -1]
    l0, p0 = l_cot(logits, tokens, top_ids, top_lp, log_tail, 1.0)
    lw, _ = l_cot(logits, tokens, top_ids, top_lp, log_tail, 1.0, weights=torch.ones(T))
    assert torch.allclose(l0, lw)
    w = torch.ones(T); w[[3, 7, 11]] = 4.0
    l1, p1 = l_cot(logits, tokens, top_ids, top_lp, log_tail, 1.0, weights=w)
    assert torch.allclose(p1["ce"], p0["ce"]) and torch.allclose(p1["kl"], p0["kl"])      # logged parts stay unweighted
    assert torch.allclose(l1 - l0, p1["ev_extra"], atol=1e-5)
    per = F.cross_entropy(logits, tokens, reduction="none")
    t = torch.cat([top_lp, log_tail.unsqueeze(-1)], -1); klp = (t.exp() * (t - student_bins(logits, top_ids))).sum(-1)
    expect = 3.0 * (per[[3, 7, 11]] + klp[[3, 7, 11]]).sum() / T
    assert torch.allclose(p1["ev_extra"], expect, atol=1e-5)
    assert torch.allclose(ce_chunked(logits, tokens, weights=torch.ones(T)), ce_chunked(logits, tokens))
    l1.backward()
    assert logits.grad is not None


if __name__ == "__main__":
    test_weights_identity_and_extra(); print("ok")
