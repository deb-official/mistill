"""DistiLLM-2 loss (Ko et al., ICML 2025), vendored from the official implementation.

Source: https://github.com/jongwooko/distillm-2, `src/distillm_trainer.py`
        (`DistiLLMTrainer.get_batch_logps`, loss_type == "distillm_v2"; `kd_loss`),
        commit fe4cf9bfbb4f83219dd1d69219800164b59685fa, Apache-2.0.
The arithmetic below is theirs, re-expressed as a pure function of the two models' logits
over one response so it runs inside our trainer; nothing about the objective was changed:

  chosen  (teacher-generated response y_T):   skewed FORWARD KL
      KL( p_T || alpha_1 p_T + (1 - alpha_1) p_S ),   per token, mean over the response
  rejected (student-generated response y_S):  skewed REVERSE KL
      KL( p_S || (1 - alpha_2) p_T + alpha_2 sg[p_S] ), per token, mean over the response
  loss = (2 - beta) * chosen + beta * rejected,   beta = 1 (or 1 -> 1.5 with gradual_beta)

  alpha_1, alpha_2 (base 0.1) are made adaptive per sequence once the first optimisation
  step has recorded the anchors logp_logq / logq_logp (sentence-level exp mean log-prob gaps
  of the first batch): alpha = clip(1 - (1 - base) * anchor / (gap + 1e-5), 1e-2, base).
  Upstream tries the adaptive form and falls back to the base value when the anchor is not
  set; `Distillm2State` reproduces that (anchors from the first batch, then fixed).

Everything else in the upstream trainer (DPO-style data collation, LoRA, accelerate) is
harness, not objective, and is replaced by our loop. Their configs: loss_type distillm_v2,
beta 1.0 (0.2 for the coder run is their DPO beta and unused by distillm_v2), lr 5e-5 with
LoRA, 1 epoch, max_length 1024 -- our runs use full fine-tuning at our shared lr/epochs so
the comparison is budget-matched (stated in the paper).
"""
from __future__ import annotations

import math

import torch


def _skew_forward_kl(tea_logps, stu_logps, alpha):
    """KL(p_T || alpha p_T + (1-alpha) p_S) per position; logps are (T, V) log-softmax."""
    la, l1a = _logs(alpha, tea_logps)
    mix = torch.logsumexp(torch.stack([la + tea_logps, l1a + stu_logps], 0), 0)
    return (tea_logps.exp() * (tea_logps - mix)).sum(-1)


def _skew_reverse_kl(tea_logps, stu_logps, alpha):
    """KL(p_S || (1-alpha) p_T + alpha sg[p_S]) per position."""
    la, l1a = _logs(alpha, tea_logps)
    mix = torch.logsumexp(torch.stack([l1a + tea_logps, la + stu_logps.detach()], 0), 0)
    return (stu_logps.exp() * (stu_logps - mix)).sum(-1)


def _logs(alpha, like):
    if isinstance(alpha, torch.Tensor):
        return torch.log(alpha), torch.log(1 - alpha)
    return math.log(alpha), math.log(1 - alpha)


def sentence_gap(tea_logps, stu_logps, labels):
    """Upstream's sentence-level `logps_logqs`: exp(mean teacher token logp) - exp(mean student token logp)."""
    t = tea_logps.gather(-1, labels[:, None]).squeeze(-1).mean().exp()
    s = stu_logps.gather(-1, labels[:, None]).squeeze(-1).mean().exp()
    return t - s


class Distillm2State:
    """Anchors recorded from the first batch, as in the upstream trainer (self.logp_logq /
    self.logq_logp set once from the first stored metrics), then fixed."""

    def __init__(self, base_alpha_1=0.1, base_alpha_2=0.1, beta=1.0, gradual_beta=False):
        self.base_alpha_1, self.base_alpha_2 = base_alpha_1, base_alpha_2
        self.beta, self.gradual_beta = beta, gradual_beta
        self.logp_logq = None                     # anchor for alpha_1 (chosen)
        self.logq_logp = None                     # anchor for alpha_2 (rejected)
        self._first = []

    def alpha(self, base, anchor, gap):
        if anchor is None:
            return base
        a = torch.clip(1 - (1 - base) * anchor / (gap + 1e-5), min=1e-2, max=base)
        return a

    def loss(self, stu_logits_chosen, tea_logits_chosen, labels_chosen,
             stu_logits_rejected, tea_logits_rejected, labels_rejected, step=0, max_steps=1):
        """All logits (T, V) at the positions predicting `labels` (T,). Returns loss, parts."""
        tc, sc = tea_logits_chosen.float().log_softmax(-1), stu_logits_chosen.float().log_softmax(-1)
        tr, sr = tea_logits_rejected.float().log_softmax(-1), stu_logits_rejected.float().log_softmax(-1)
        gap_c = sentence_gap(tc, sc, labels_chosen)
        gap_r = -sentence_gap(tr, sr, labels_rejected)                 # upstream: student minus teacher on rejected
        a1 = self.alpha(self.base_alpha_1, self.logp_logq, gap_c.detach())
        a2 = self.alpha(self.base_alpha_2, self.logq_logp, gap_r.detach())
        chosen = _skew_forward_kl(tc, sc, a1).mean()
        rejected = _skew_reverse_kl(tr, sr, a2).mean()
        beta = (1.0 + 0.5 * min(1.0, 2 * step / max(max_steps, 1))) if self.gradual_beta else self.beta
        loss = (2 - beta) * chosen + beta * rejected
        if self.logp_logq is None:
            self._first.append((gap_c.detach().item(), gap_r.detach().item()))
        return loss, {"chosen_skl": chosen.detach(), "rejected_srkl": rejected.detach(),
                      "alpha_1": float(a1.mean()) if isinstance(a1, torch.Tensor) else a1,
                      "alpha_2": float(a2.mean()) if isinstance(a2, torch.Tensor) else a2, "beta": beta}

    def loss_chunked(self, h_c, tea_logits_c, labels_c, h_r, tea_logits_r, labels_r, head, step=0, max_steps=1):
        """`loss` without ever holding a full (T, V) fp32 student distribution (see the two
        halves below); same value as `loss` (tests/test_distillm2.py)."""
        chosen, gap_c, a1 = self.chosen_half(h_c, tea_logits_c, labels_c, head)
        rejected, gap_r, a2 = self.rejected_half(h_r, tea_logits_r, labels_r, head)
        beta = self.beta_at(step, max_steps)
        loss = (2 - beta) * chosen + beta * rejected
        if self.logp_logq is None:
            self._first.append((gap_c, gap_r))
        return loss, {"chosen_skl": chosen.detach(), "rejected_srkl": rejected.detach(),
                      "alpha_1": float(a1.mean()) if isinstance(a1, torch.Tensor) else a1,
                      "alpha_2": float(a2.mean()) if isinstance(a2, torch.Tensor) else a2, "beta": beta}

    def beta_at(self, step, max_steps):
        return (1.0 + 0.5 * min(1.0, 2 * step / max(max_steps, 1))) if self.gradual_beta else self.beta

    # The two halves are independent (the chosen term's alpha depends only on the chosen
    # gap, the rejected term's only on the rejected gap; beta is a fixed weight), so a
    # trainer can forward + backward them one at a time and never hold both sequences'
    # activations (DT-000: the single-pass version OOM'd on one RTX). h_* are the student's
    # final hidden states (T, D), `head` its LM head, tea_logits_* the teacher's (T, V)
    # logits -- kept on any device: chunks are moved to the student's as they are used.
    # Pass 1 (no grad, chunk 256) gives the sentence gap that sets alpha; pass 2 is the skew
    # KL chunk by chunk under checkpointing (mistill.losses.chunked_sum).
    @staticmethod
    def _gap(h, tl, lab, head, sign):
        from mistill.losses import chunked_sum
        with torch.no_grad():
            t = chunked_sum(lambda lg, tlg, lb: tlg.to(lg.device).float().log_softmax(-1).gather(-1, lb[:, None]).squeeze(-1), h, tl, lab, head=head, chunk=256) / h.shape[0]
            s = chunked_sum(lambda lg, lb: lg.float().log_softmax(-1).gather(-1, lb[:, None]).squeeze(-1), h, lab, head=head, chunk=256) / h.shape[0]
        return sign * float(t.exp() - s.exp())

    def chosen_half(self, h_c, tea_logits_c, labels_c, head):
        from mistill.losses import chunked_sum
        gap_c = self._gap(h_c, tea_logits_c, labels_c, head, 1.0)
        a1 = self.alpha(self.base_alpha_1, self.logp_logq, torch.tensor(gap_c))
        chosen = chunked_sum(lambda lg, tlg: _skew_forward_kl(tlg.to(lg.device).float().log_softmax(-1), lg.float().log_softmax(-1), a1), h_c, tea_logits_c, head=head, chunk=256) / h_c.shape[0]
        return chosen, gap_c, a1

    def rejected_half(self, h_r, tea_logits_r, labels_r, head):
        from mistill.losses import chunked_sum
        gap_r = self._gap(h_r, tea_logits_r, labels_r, head, -1.0)
        a2 = self.alpha(self.base_alpha_2, self.logq_logp, torch.tensor(gap_r))
        rejected = chunked_sum(lambda lg, tlg: _skew_reverse_kl(tlg.to(lg.device).float().log_softmax(-1), lg.float().log_softmax(-1), a2), h_r, tea_logits_r, head=head, chunk=256) / h_r.shape[0]
        return rejected, gap_r, a2

    def end_of_first_step(self):
        """Call after the first optimiser step: fixes the anchors from that batch's mean gaps."""
        if self.logp_logq is None and self._first:
            self.logp_logq = sum(g for g, _ in self._first) / len(self._first)
            self.logq_logp = sum(g for _, g in self._first) / len(self._first)
