"""Distillation losses (DT-000). Everything here is a pure function of tensors; the trainer
decides where the tensors come from (stored targets or an online teacher).

L_CoT  -- token supervision + distribution matching (the paper's App. cot_distill):
    ce(student_logits, tokens) + lambda_kl * kl_topk(student_logits, teacher_topk)
    where the teacher distribution is stored as its top-k ids and log-probs per position plus
    the log tail mass, and the KL is taken over the k+1 bins (top-k tokens and "everything
    else"); the student's bins are formed from its own logits. This is the standard top-k
    approximation of the full-vocabulary KL and is exact when the tail mass is zero.

feature-KD baseline (MiniLM / TinyBERT / attention-transfer lineage; the review's generic
attention-KD control):
    attention_bucket_kl  -- KL between teacher and student attention distributions pooled
        over span buckets (tokenizer-invariant) at the same query positions, averaged over
        the heads of a mapped layer pair (teacher and student head counts differ, so heads
        are averaged within a layer; disclosed)
    hidden_mse           -- MSE between the student's hidden state through a linear adapter
        and the teacher's hidden state at mapped layers, at the same positions (FitNets)
    uniform_layer_map    -- student layer i -> teacher layer round(i * L_T / L_S)

Cross-tokenizer (SmolLM3 / Llama student): the token-level KL is replaced by `uld_topk`,
the Universal Logit Distillation loss over the same bins, with teacher positions mapped to
student positions by trace character offset; the bucket-pooled and scalar terms need no
alignment. MISTILL's L_P1 / L_P2 are
added here under DT-001 on the same pooled-attention machinery.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ L_CoT
def teacher_topk(logits, k=32):
    """Store a teacher distribution as (ids, logprobs, log_tail) per position."""
    lp = F.log_softmax(logits.float(), dim=-1)
    top_lp, top_ids = lp.topk(k, dim=-1)
    log_tail = torch.log1p(-top_lp.exp().sum(-1).clamp(max=1 - 1e-6))
    return top_ids, top_lp, log_tail


def student_bins(logits, top_ids):
    """Student log-probs over the teacher's top-k ids plus a tail bin, per position."""
    lp = F.log_softmax(logits.float(), dim=-1)
    top = lp.gather(-1, top_ids)
    tail = torch.log1p(-top.exp().sum(-1).clamp(max=1 - 1e-6))
    return torch.cat([top, tail.unsqueeze(-1)], -1)


def kl_topk(student_logits, top_ids, top_lp, log_tail):
    """KL(teacher || student) over the k+1 bins, mean over positions."""
    t = torch.cat([top_lp, log_tail.unsqueeze(-1)], -1)
    s = student_bins(student_logits, top_ids)
    return (t.exp() * (t - s)).sum(-1).mean()


def uld_topk(student_logits, top_lp, log_tail, k=None):
    """Universal Logit Distillation (Boizard et al. 2024): L1 between the SORTED probability
    vectors of teacher and student, which needs no vocabulary alignment. Here over the same
    k+1 bins the top-k KL uses: the teacher's stored top-k probabilities + tail, the student's
    own top-k probabilities + tail (its own vocabulary). Cross-tokenizer L_CoT term."""
    k = k or top_lp.shape[-1]
    t = torch.cat([top_lp.exp(), log_tail.exp().unsqueeze(-1)], -1)
    lp = F.log_softmax(student_logits.float(), dim=-1)
    s_top = lp.topk(k, dim=-1).values.exp()
    s = torch.cat([s_top, (1 - s_top.sum(-1, keepdim=True)).clamp_min(0)], -1)
    return (t.sort(-1, descending=True).values - s.sort(-1, descending=True).values).abs().sum(-1).mean()


CHUNK = 1024


def chunked_sum(fn, logits, *per_pos, chunk=None, head=None):
    """sum over positions of fn(logits[c], *per_pos[c]) computed chunk by chunk under
    activation checkpointing, so the fp32 full-vocabulary buffers (T x V x 4 B: 4.5 GB at a
    7.5k-token trace, twice that with their backward buffers) never exist for more than one
    chunk at a time. fn must return a per-position (chunk,) tensor.

    head: when given, `logits` are the final hidden states (T, D) and the LM head is applied
    inside each chunk, so the (T, V) logits and their gradient (bf16: 5 GB each at a
    16k-token trace) never exist in full either -- the same numbers, chunk by chunk."""
    from torch.utils.checkpoint import checkpoint
    chunk = chunk or CHUNK
    total = logits.new_zeros((), dtype=torch.float32)
    inner = (lambda lg, *a: fn(head(lg), *a).sum()) if head is not None else (lambda lg, *a: fn(lg, *a).sum())
    for s in range(0, logits.shape[0], chunk):
        args = (logits[s:s + chunk],) + tuple(a[s:s + chunk] for a in per_pos)
        if torch.is_grad_enabled() and (logits.requires_grad or head is not None):
            total = total + checkpoint(inner, *args, use_reentrant=False)
        else:
            total = total + inner(*args)
    return total


def l_cot(student_logits, tokens, top_ids, top_lp, log_tail, lambda_kl=1.0, head=None, weights=None):
    """CE + lambda * top-k KL, both as means over positions, chunked (see chunked_sum;
    `student_logits` are hidden states when `head` is given). `weights` (T,) multiplies both
    per-position losses before the mean (the event-weighted CoT-KD control: 1 everywhere, W at
    event tokens); the returned "ev_extra" is the loss mass the weights add beyond the
    unweighted mean, so the control's extra-loss scale is logged and can be matched."""
    T = student_logits.shape[0]
    ones = torch.ones(T, device=student_logits.device, dtype=torch.float32) if weights is None else weights.float()
    ce = chunked_sum(lambda lg, tk, w: w * F.cross_entropy(lg.float(), tk, reduction="none"), student_logits, tokens, ones, head=head) / T
    kl = chunked_sum(lambda lg, ti, tl, lt, w: w * (torch.cat([tl, lt.unsqueeze(-1)], -1).exp() * (torch.cat([tl, lt.unsqueeze(-1)], -1) - student_bins(lg, ti))).sum(-1),
                     student_logits, top_ids, top_lp, log_tail, ones, head=head) / T
    parts = {"ce": ce.detach(), "kl": kl.detach()}
    if weights is not None:
        with torch.no_grad():
            ce0 = chunked_sum(lambda lg, tk: F.cross_entropy(lg.float(), tk, reduction="none"), student_logits.detach(), tokens, head=head) / T
            kl0 = chunked_sum(lambda lg, ti, tl, lt: (torch.cat([tl, lt.unsqueeze(-1)], -1).exp() * (torch.cat([tl, lt.unsqueeze(-1)], -1) - student_bins(lg, ti))).sum(-1),
                              student_logits.detach(), top_ids, top_lp, log_tail, head=head) / T
        parts.update({"ce": ce0, "kl": kl0, "ev_extra": (ce + lambda_kl * kl).detach() - (ce0 + lambda_kl * kl0)})
    return ce + lambda_kl * kl, parts


def ce_chunked(student_logits, tokens, head=None, weights=None):
    if weights is None:
        return chunked_sum(lambda lg, tk: F.cross_entropy(lg.float(), tk, reduction="none"), student_logits, tokens, head=head) / student_logits.shape[0]
    return chunked_sum(lambda lg, tk, w: w * F.cross_entropy(lg.float(), tk, reduction="none"), student_logits, tokens, weights.float(), head=head) / student_logits.shape[0]


def uld_chunked(student_logits, top_lp, log_tail, head=None, weights=None):
    def f(lg, tl, lt, w):
        k = tl.shape[-1]
        t = torch.cat([tl.exp(), lt.exp().unsqueeze(-1)], -1)
        s_top = F.log_softmax(lg.float(), dim=-1).topk(k, dim=-1).values.exp()
        s = torch.cat([s_top, (1 - s_top.sum(-1, keepdim=True)).clamp_min(0)], -1)
        return w * (t.sort(-1, descending=True).values - s.sort(-1, descending=True).values).abs().sum(-1)
    ones = torch.ones(student_logits.shape[0], device=student_logits.device, dtype=torch.float32) if weights is None else weights.float()
    return chunked_sum(f, student_logits, top_lp, log_tail, ones, head=head) / student_logits.shape[0]


# ------------------------------------------------------------------ feature KD
def pool_attention(att, token_bucket, n_buckets):
    """att: (H, Q, K) attention rows; token_bucket: (K,) bucket index per key token.
    Returns (H, Q, B) bucket-pooled distributions (rows still sum to 1)."""
    H, Q, K = att.shape
    out = att.new_zeros(H, Q, n_buckets)
    idx = token_bucket.view(1, 1, K).expand(H, Q, K)
    out.scatter_add_(2, idx, att)
    return out


def attention_bucket_kl(att_t, att_s, tb_t, tb_s, n_buckets, eps=1e-8, teacher_pooled=False):
    """KL(teacher || student) between head-averaged, bucket-pooled attention at the same
    query positions. att_*: (H, Q, K) in their own token coordinates; with teacher_pooled
    the teacher side is already the normalised (Q, B) distribution (pooled where it was
    computed, so the rows never cross devices)."""
    if teacher_pooled:
        pt = att_t.float()
    else:
        pt = pool_attention(att_t.float(), tb_t, n_buckets).mean(0)      # (Q, B)
        pt = pt / pt.sum(-1, keepdim=True).clamp_min(eps)
    ps = pool_attention(att_s.float(), tb_s, n_buckets).mean(0)
    ps = ps / ps.sum(-1, keepdim=True).clamp_min(eps)
    return (pt * (torch.log(pt + eps) - torch.log(ps + eps))).sum(-1).mean()


def hidden_mse(h_s, h_t, adapter=None, normalize=True):
    """FitNets / TinyBERT: MSE between adapted student and teacher hidden states at the same
    positions. TinyBERT's hidden states are post-LayerNorm by construction (BERT is post-LN);
    in a pre-norm decoder the residual stream is unnormalised and carries massive activations
    (Qwen3-14B: the raw MSE sat at 10-12 for a whole run and swamped the CE term, which
    trained worse than vanilla), so both sides are RMS-normalised per position first --
    the same quantity TinyBERT matches, and the adapter then fits a unit-scale target."""
    hs = adapter(h_s.float()) if adapter is not None else h_s.float()
    ht = h_t.float()
    if normalize:
        hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + 1e-6)
        ht = ht * torch.rsqrt(ht.pow(2).mean(-1, keepdim=True) + 1e-6)
    return F.mse_loss(hs, ht)


def uniform_layer_map(n_student, n_teacher, n_pairs=None):
    """Student layer -> teacher layer, uniformly spaced; optionally only n_pairs of them."""
    pairs = [(i, min(round(i * n_teacher / n_student), n_teacher - 1)) for i in range(n_student)]
    if n_pairs and n_pairs < len(pairs):
        step = len(pairs) / n_pairs
        pairs = [pairs[min(int((j + 1) * step) - 1, len(pairs) - 1)] for j in range(n_pairs)]
    return pairs
