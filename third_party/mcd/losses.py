#!/usr/bin/env python3
"""
Loss functions for meta circuit knowledge distillation.
"""

import math
import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import ot
from torch import Tensor

# Handle einops import
einops = None
try:
    import einops
except ImportError:
    pass

from .transcoder_model import TranscoderSAE
from loguru import logger


def sliced_wasserstein_distance(
    true_distribution,
    generated_distribution,
    num_projections=10000,
    micro_num_projections=None
):
    """
    Compute Sliced Wasserstein Distance (SWD); supports micro-batched projection to avoid OOM.

    Paper: Generative Modeling using the Sliced Wasserstein Distance (1803.11188)
    Formula: SWD(p_X, p_Y) = (1/L) * sum_{l=1}^L W_2(S_{theta_l}#p_X, S_{theta_l}#p_Y)

    Args:
        true_distribution: real-distribution samples [batch_size, dim]
        generated_distribution: generated-distribution samples [batch_size, dim]
        num_projections: total number of projection directions L (global_num_projections)
        micro_num_projections: number of projections per micro-batch (used to avoid OOM).
                               If None, all projections are computed in a single pass.
                               If set, it must divide num_projections.

    Returns:
        swd: scalar Tensor

    Example:
        real = torch.randn(64, 32768)
        fake = torch.randn(64, 32768)
        # Single-pass projection (may OOM).
        loss = sliced_wasserstein_distance(real, fake, num_projections=10000)
        # Micro-batched projection (avoids OOM).
        loss = sliced_wasserstein_distance(real, fake, num_projections=32, micro_num_projections=8)
    """
    device = true_distribution.device
    dtype = true_distribution.dtype
    batch_size = true_distribution.size(0)
    dim = true_distribution.size(1)

    # If micro-batching is disabled or micro >= global, compute directly.
    if micro_num_projections is None or micro_num_projections >= num_projections:
        # 1. Sample random projection directions [dim, num_projections].
        theta = torch.randn(dim, num_projections, device=device, dtype=dtype)
        theta = F.normalize(theta, p=2, dim=0)

        # 2. Project samples [batch_size, num_projections].
        projected_real = torch.matmul(true_distribution, theta)
        projected_fake = torch.matmul(generated_distribution, theta)

        # 3. Sort along each projection direction [batch_size, num_projections].
        sorted_real, _ = torch.sort(projected_real, dim=0)
        sorted_fake, _ = torch.sort(projected_fake, dim=0)

        # 4. Compute the L1 distance.
        swd = torch.mean(torch.abs(sorted_real - sorted_fake))
        return swd

    # Micro-batch projection mode: split into multiple passes to avoid OOM.
    # Verify divisibility.
    if num_projections % micro_num_projections != 0:
        raise ValueError(
            f"global_num_projections ({num_projections}) must be divisible by "
            f"micro_num_projections ({micro_num_projections})"
        )

    num_micro_batches = num_projections // micro_num_projections
    total_distance = 0.0

    for _ in range(num_micro_batches):
        # 1. Sample random projection directions [dim, micro_num_projections].
        theta = torch.randn(dim, micro_num_projections, device=device, dtype=dtype)
        theta = F.normalize(theta, p=2, dim=0)

        # 2. Project samples [batch_size, micro_num_projections].
        projected_real = torch.matmul(true_distribution, theta)
        projected_fake = torch.matmul(generated_distribution, theta)

        # 3. Sort along each projection direction [batch_size, micro_num_projections].
        sorted_real, _ = torch.sort(projected_real, dim=0)
        sorted_fake, _ = torch.sort(projected_fake, dim=0)

        # 4. Accumulate the L1 distance.
        micro_distance = torch.sum(torch.abs(sorted_real - sorted_fake))
        total_distance = total_distance + micro_distance

        # Free intermediates.
        del theta, projected_real, projected_fake, sorted_real, sorted_fake

    # Compute the average distance.
    total_elements = batch_size * num_projections
    swd = total_distance / total_elements

    return swd


class KLLoss(torch.nn.Module):
    """KL divergence loss for logit distribution matching."""

    def __init__(
        self,
        kl_top_k: int = -1,
        kl_temperature: float = 2.0,
        kl_beta: float = 0.5,
        device: str = "cuda",
        memory_efficient: bool = True
    ):
        super().__init__()
        self.kl_top_k = kl_top_k
        self.kl_temperature = kl_temperature
        self.kl_beta = kl_beta
        self.device = device
        self.memory_efficient = memory_efficient

        logger.info(f"KLLoss initialized with top_k={kl_top_k}, temperature={kl_temperature}, beta={kl_beta}, memory_efficient={memory_efficient}")

    def forward(
        self,
        teacher_logits: Tensor,
        student_logits: Tensor,
        answer_start_positions: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute KL divergence loss with memory optimization.

        Args:
            teacher_logits: Teacher logits [batch_size, seq_len, vocab_size]
            student_logits: Student logits [batch_size, seq_len, vocab_size]
            answer_start_positions: Start positions of answers for masking

        Returns:
            KL loss value
        """

        # Input validation
        if teacher_logits.shape != student_logits.shape:
            logger.warning(f"Shape mismatch: teacher {teacher_logits.shape} vs student {student_logits.shape}")
            return torch.tensor(0.0, device=self.device)

        if torch.isnan(teacher_logits).any() or torch.isnan(student_logits).any():
            logger.warning("NaN detected in logits")
            return torch.tensor(0.0, device=self.device)

        batch_size, seq_len, vocab_size = teacher_logits.shape

        # Flatten for position-wise processing
        teacher_flat = teacher_logits.reshape(-1, vocab_size)  # [batch_size * seq_len, vocab_size]
        student_flat = student_logits.reshape(-1, vocab_size)  # [batch_size * seq_len, vocab_size]

        # Apply temperature scaling
        teacher_flat = teacher_flat / self.kl_temperature
        student_flat = student_flat / self.kl_temperature

        if self.kl_top_k > 0:
            # Top-k selection
            teacher_top_k, teacher_top_k_indices = torch.topk(
                teacher_flat, k=min(self.kl_top_k, vocab_size), dim=-1
            )
            
            # Memory optimization: delete full teacher logits
            if self.memory_efficient:
                del teacher_flat
                if teacher_logits._base is None:
                    teacher_logits.data = torch.empty(0, device=teacher_logits.device)

            # Create distributions
            teacher_dist = F.softmax(teacher_top_k, dim=-1)

            # Get corresponding student logits
            student_for_top_k = torch.gather(student_flat, -1, teacher_top_k_indices)
            
            # Memory optimization: delete full student logits
            if self.memory_efficient:
                del student_flat
                if student_logits._base is None:
                    student_logits.data = torch.empty(0, device=student_logits.device)
            
            student_dist = F.softmax(student_for_top_k, dim=-1)

            # Mix with uniform distribution for ghost token
            uniform_dist = torch.full_like(teacher_dist, 1.0 / self.kl_top_k) * self.kl_beta
            teacher_dist = (1 - self.kl_beta) * teacher_dist + uniform_dist
            student_dist = (1 - self.kl_beta) * student_dist + uniform_dist

            # Add small epsilon for numerical stability
            teacher_dist = teacher_dist + 1e-8
            teacher_dist = teacher_dist / teacher_dist.sum(dim=-1, keepdim=True)
            student_dist = student_dist + 1e-8
            student_dist = student_dist / student_dist.sum(dim=-1, keepdim=True)

            # Compute KL divergence
            kl_div = F.kl_div(
                student_dist.log(),
                teacher_dist,
                reduction='batchmean',
                log_target=False
            )

        else:
            # Full vocabulary KL divergence
            teacher_dist = F.softmax(teacher_flat, dim=-1)
            student_log_probs = F.log_softmax(student_flat, dim=-1)

            # Mix with uniform distribution for ghost token
            vocab_size = teacher_dist.shape[-1]
            uniform_dist = torch.full_like(teacher_dist, 1.0 / vocab_size) * self.kl_beta
            teacher_dist = (1 - self.kl_beta) * teacher_dist + uniform_dist

            # Add small epsilon for numerical stability
            teacher_dist = teacher_dist + 1e-8
            teacher_dist = teacher_dist / teacher_dist.sum(dim=-1, keepdim=True)

            # Compute KL divergence
            kl_div = F.kl_div(
                student_log_probs,
                teacher_dist,
                reduction='batchmean',
                log_target=False
            )

        # Ensure we always return a valid tensor, not None
        if torch.isnan(kl_div) or torch.isinf(kl_div):
            logger.warning("KL loss is NaN or Inf, returning 0.0")
            return torch.tensor(0.0, device=self.device)

        return kl_div


class TranscoderTrainingLoss(torch.nn.Module):
    """Loss for transcoder training on MLP I/O reconstruction."""

    def __init__(self, l1_coefficient: float = 1e-3):
        super().__init__()
        self.l1_coefficient = l1_coefficient

    def forward(
        self,
        reconstruction: Tensor,
        ground_truth: Tensor,
        feature_activations: Tensor
    ) -> Tuple[Tensor, dict]:
        """
        Compute transcoder training loss.

        Args:
            reconstruction: Reconstructed MLP output [batch_size, d_in]
            ground_truth: True MLP output [batch_size, d_in]
            feature_activations: Transcoder feature activations [batch_size, n_features]

        Returns:
            Loss and metrics
        """
        # Reconstruction loss (MSE)
        mse_loss = F.mse_loss(reconstruction, ground_truth, reduction='mean')

        # Sparsity loss (L1)
        l1_loss = feature_activations.norm(p=1, dim=1).mean()

        # Total loss
        total_loss = mse_loss + self.l1_coefficient * l1_loss

        # Metrics
        metrics = {
            "mse_loss": mse_loss.item(),
            "l1_loss": l1_loss.item(),
            "total_loss": total_loss.item(),
            "feature_sparsity": (feature_activations > 0).float().mean().item()
        }

        return total_loss, metrics


class DPKDLoss(torch.nn.Module):
    """DPKD (DPO-based Knowledge Distillation) Loss from DistilLM."""

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(
        self,
        student_chosen_logps: Tensor,
        student_rejected_logps: Tensor,
        teacher_chosen_logps: Tensor,
        teacher_rejected_logps: Tensor
    ) -> Tensor:
        """
        Compute DPKD loss using DPO-style objective.

        Args:
            student_chosen_logps: Student log probabilities for chosen sequences
            student_rejected_logps: Student log probabilities for rejected sequences
            teacher_chosen_logps: Teacher log probabilities for chosen sequences
            teacher_rejected_logps: Teacher log probabilities for rejected sequences

        Returns:
            DPKD loss value
        """
        # Compute log ratios
        teacher_logratios = teacher_chosen_logps - teacher_rejected_logps
        student_logratios = student_chosen_logps - student_rejected_logps

        # DPO-style loss
        logits = student_logratios - teacher_logratios
        losses = -F.logsigmoid(self.beta * logits)

        return losses.mean()


class DistilLMV1Loss(torch.nn.Module):
    """DistilLM V1 Loss - Simple sum of KL divergences."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        chosen_kl: Tensor,
        rejected_kl: Tensor
    ) -> Tensor:
        """Simply sum KL divergences from chosen and rejected positions."""
        return (chosen_kl + rejected_kl).mean()


class DistilLMV2Loss(torch.nn.Module):
    """DistilLM V2 Loss - Weighted combination with dynamic beta."""

    def __init__(self, beta: float = 1.0, dynamic_beta: bool = False, max_steps: int = -1):
        super().__init__()
        self.beta = beta
        self.dynamic_beta = dynamic_beta
        self.max_steps = max_steps  # Total training steps, needed for proper beta schedule

    def forward(
        self,
        chosen_kl: Tensor,
        rejected_kl: Tensor,
        step: Optional[int] = None
    ) -> Tensor:
        """
        Weighted combination of KL divergences with optional dynamic beta.

        Args:
            chosen_kl: KL divergence for chosen positions
            rejected_kl: KL divergence for rejected positions
            step: Current training step (optional, for dynamic beta)
        """
        if self.dynamic_beta and step is not None and self.max_steps > 0:
            # Official DistiLLM-2 schedule: linearly increases from 1.0 to 1.5 over all training steps
            # beta = 1.0 + 0.5 * min(1, 2 * global_step / max_steps)
            progress = min(1.0, 2.0 * step / self.max_steps)
            self.beta = 1.0 + 0.5 * progress

        return ((2 - self.beta) * chosen_kl + self.beta * rejected_kl).mean()


class GKDLoss(torch.nn.Module):
    """GKD (Generalized Knowledge Distillation) Loss using Jensen-Shannon divergence."""

    def __init__(self, alpha: float = 0.9):
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        chosen_kl: Tensor,
        rejected_kl: Tensor
    ) -> Tensor:
        """
        Compute GKD loss using Jensen-Shannon divergence.
        JS divergence is a mixture of forward and reverse KL divergences.
        """
        return (chosen_kl + rejected_kl).mean()


class ImitKDLoss(torch.nn.Module):
    """ImitKD loss using chosen KL and optional rejected KL."""

    def __init__(self):
        super().__init__()

    def forward(self, chosen_kl: Tensor, rejected_kl: Optional[Tensor] = None) -> Tensor:
        if rejected_kl is None:
            return chosen_kl.mean()
        return (chosen_kl + rejected_kl).mean()


class StandardKDLoss(torch.nn.Module):
    """Standard Knowledge Distillation Loss - Only uses chosen positions."""

    def __init__(self):
        super().__init__()

    def forward(self, chosen_kl: Tensor) -> Tensor:
        """Only use KL divergence from chosen positions."""
        return chosen_kl.mean()


class SeqKDLoss(torch.nn.Module):
    """Sequence-level Knowledge Distillation - Maximizes log probability."""

    def __init__(self):
        super().__init__()

    def forward(self, chosen_logps: Tensor) -> Tensor:
        """
        Maximize log probability of chosen sequences (minimize negative log probability).
        """
        return -chosen_logps.mean()


class SpeculativeKDLoss(torch.nn.Module):
    """Speculative KD Loss - Basic forward KL from chosen positions."""

    def __init__(self):
        super().__init__()

    def forward(self, chosen_kl: Tensor) -> Tensor:
        """Only uses KL divergence from chosen positions, optimized for speculative decoding."""
        return chosen_kl.mean()


class BaselineKDPipelineLoss(torch.nn.Module):
    """Pipeline loss combining baseline KD methods with our attribution loss."""

    def __init__(
        self,
        kd_method: str = "kd",  # 'dpkd', 'distillm_v1', 'distillm_v2', 'gkd', 'imit_kd', 'kd', 'seqkd', 'speculative_kd'
        alpha: float = 0.1,  # weight for attribution loss
        beta: float = 0.5,  # weight for baseline KD loss component
        **kd_kwargs
    ):
        super().__init__()
        self.kd_method = kd_method
        self.alpha = alpha
        self.beta = beta

        # Initialize specific baseline KD loss (extract only relevant kwargs per class)
        if kd_method == "dpkd":
            self.baseline_loss = DPKDLoss(
                beta=kd_kwargs.get("beta_kd", kd_kwargs.get("beta", 1.0))
            )
        elif kd_method == "distillm_v1":
            self.baseline_loss = DistilLMV1Loss()
        elif kd_method == "distillm_v2":
            self.baseline_loss = DistilLMV2Loss(
                beta=kd_kwargs.get("beta_kd", kd_kwargs.get("beta", 1.0)),
                dynamic_beta=kd_kwargs.get("dynamic_beta", False),
                # max_steps will be set later by trainer via model.max_train_steps
            )
        elif kd_method == "gkd":
            self.baseline_loss = GKDLoss(
                alpha=kd_kwargs.get("gkd_alpha", 0.9)
            )
        elif kd_method == "imit_kd":
            self.baseline_loss = ImitKDLoss()
        elif kd_method == "kd":
            self.baseline_loss = StandardKDLoss()
        elif kd_method == "seqkd":
            self.baseline_loss = SeqKDLoss()
        elif kd_method == "speculative_kd":
            self.baseline_loss = SpeculativeKDLoss()
        else:
            raise ValueError(f"Unknown KD method: {kd_method}")

    def forward(
        self,
        # Baseline KD inputs
        student_chosen_logits: Optional[Tensor] = None,
        student_rejected_logits: Optional[Tensor] = None,
        teacher_chosen_logits: Optional[Tensor] = None,
        teacher_rejected_logits: Optional[Tensor] = None,
        student_chosen_logps: Optional[Tensor] = None,
        student_rejected_logps: Optional[Tensor] = None,
        teacher_chosen_logps: Optional[Tensor] = None,
        teacher_rejected_logps: Optional[Tensor] = None,
        chosen_kl: Optional[Tensor] = None,
        rejected_kl: Optional[Tensor] = None,
        # Attribution inputs
        attribution_loss: Optional[Tensor] = None,
        # Training step
        step: Optional[int] = None
    ) -> Tuple[Tensor, Dict[str, float]]:
        """
        Compute combined loss: baseline_kd_loss + alpha * attribution_loss

        Returns:
            Total loss and metrics dictionary
        """
        total_loss = 0.0
        metrics = {}

        # Compute baseline KD loss based on method
        if self.kd_method == "dpkd":
            assert all(x is not None for x in [student_chosen_logps, student_rejected_logps,
                      teacher_chosen_logps, teacher_rejected_logps]), \
                "DPKD requires log probabilities"
            kd_loss = self.baseline_loss(student_chosen_logps, student_rejected_logps,
                                       teacher_chosen_logps, teacher_rejected_logps)

        elif self.kd_method == "distillm_v1":
            assert all(x is not None for x in [chosen_kl, rejected_kl]), \
                "DistilLM V1 requires KL divergences"
            kd_loss = self.baseline_loss(chosen_kl, rejected_kl)

        elif self.kd_method == "distillm_v2":
            assert all(x is not None for x in [chosen_kl, rejected_kl]), \
                "DistilLM V2 requires KL divergences"
            kd_loss = self.baseline_loss(chosen_kl, rejected_kl, step)

        elif self.kd_method == "gkd":
            assert all(x is not None for x in [chosen_kl, rejected_kl]), \
                "GKD requires KL divergences"
            kd_loss = self.baseline_loss(chosen_kl, rejected_kl)

        elif self.kd_method == "imit_kd":
            assert chosen_kl is not None, "ImitKD requires chosen KL divergence"
            kd_loss = self.baseline_loss(chosen_kl, rejected_kl)

        elif self.kd_method == "kd":
            assert chosen_kl is not None, "Standard KD requires chosen KL divergence"
            kd_loss = self.baseline_loss(chosen_kl)

        elif self.kd_method == "seqkd":
            assert student_chosen_logps is not None, "SeqKD requires chosen log probabilities"
            kd_loss = self.baseline_loss(student_chosen_logps)

        elif self.kd_method == "speculative_kd":
            assert chosen_kl is not None, "Speculative KD requires chosen KL divergence"
            kd_loss = self.baseline_loss(chosen_kl)

        total_loss += self.beta * kd_loss
        metrics["baseline_kd_loss"] = kd_loss.item()

        # Add attribution loss if provided
        if attribution_loss is not None:
            total_loss += self.alpha * attribution_loss
            metrics["attribution_loss"] = attribution_loss.item()

        metrics["total_loss"] = total_loss.item()
        metrics["alpha"] = self.alpha
        metrics["beta"] = self.beta

        return total_loss, metrics


def get_batch_logps(logits: Tensor, labels: Tensor, average_log_prob: bool = False, label_pad_token_id: int = -100) -> Tensor:
    """
    Compute log probabilities for a batch of sequences.

    Args:
        logits: Model logits [batch_size, seq_len, vocab_size]
        labels: Target labels [batch_size, seq_len]
        average_log_prob: Whether to average log_prob over sequence length
        label_pad_token_id: Token ID used for padding in labels

    Returns:
        Log probabilities [batch_size]
    """
    if logits.shape[:-1] != labels.shape:
        raise ValueError(f"Logits shape {logits.shape} and labels shape {labels.shape} mismatch")

    # Flatten for easier processing
    batch_size, seq_len = labels.shape
    logits_flat = logits.view(-1, logits.size(-1))  # [batch_size * seq_len, vocab_size]
    labels_flat = labels.view(-1)  # [batch_size * seq_len]

    # Get log probabilities
    log_probs = F.log_softmax(logits_flat, dim=-1)

    # Gather log probabilities for target tokens
    label_log_probs = log_probs.gather(dim=-1, index=labels_flat.unsqueeze(-1)).squeeze(-1)

    # Mask out padding tokens
    padding_mask = (labels_flat != label_pad_token_id)
    label_log_probs = label_log_probs * padding_mask

    # Reshape back to batch_size x seq_len
    label_log_probs = label_log_probs.view(batch_size, seq_len)
    padding_mask = padding_mask.view(batch_size, seq_len)

    if average_log_prob:
        # Average over non-padding tokens
        label_log_probs = label_log_probs.sum(-1) / padding_mask.sum(-1)
    else:
        # Sum over sequence
        label_log_probs = label_log_probs.sum(-1)

    return label_log_probs


def compute_curriculum_alpha(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Tensor,
    anchor: Optional[float],
    base_alpha: float = 0.1,
    temperature: float = 1.0,
    reverse: bool = False,
) -> Tuple[Any, float]:
    """
    Compute curriculum-based adaptive per-sample alpha for DistiLLM-2.

    Follows the official DistiLLM-2 implementation: uses the sentence-level
    log-probability gap between teacher and student at label token positions
    to compute a per-sample alpha that adapts to sample difficulty.

    Logic:
        gap = exp(mean_token_log_p) - exp(mean_token_log_q)   [SKL, reverse=False]
        gap = exp(mean_token_log_q) - exp(mean_token_log_p)   [SRKL, reverse=True]
        alpha = clip(1 - (1 - base_alpha) * anchor / gap, min=0.01, max=base_alpha)

    On the first call (anchor=None), returns base_alpha unchanged and the
    current gap as the initial anchor value.

    Args:
        student_logits: [batch, seq, vocab]
        teacher_logits: [batch, seq, vocab]
        labels: [batch, seq], padding positions must be -100
        anchor: Running reference scalar; None means first call → no adaptation yet
        base_alpha: Upper bound and default for alpha (default 0.1)
        temperature: Logit temperature scaling
        reverse: False for SKL (chosen, teacher-student), True for SRKL (rejected, student-teacher)

    Returns:
        (alpha, gap_scalar):
            alpha: float (base_alpha) if anchor is None, else Tensor [batch, 1, 1]
            gap_scalar: float, mean gap across batch to use as anchor on first call
    """
    with torch.no_grad():
        batch_size, seq_len, vocab_size = student_logits.shape

        # Per-token log probs at label positions only
        student_flat = student_logits.view(-1, vocab_size) / temperature   # [B*S, V]
        teacher_flat = teacher_logits.view(-1, vocab_size) / temperature

        student_log_probs = F.log_softmax(student_flat, dim=-1)  # [B*S, V]
        teacher_log_probs = F.log_softmax(teacher_flat, dim=-1)

        labels_flat = labels.view(-1).clone()       # [B*S]
        loss_mask = (labels_flat != -100)            # [B*S]
        labels_flat[~loss_mask] = 0                  # avoid OOB index

        # Gather label-position log probs: [B*S]
        student_token_lp = student_log_probs.gather(1, labels_flat.unsqueeze(1)).squeeze(1)
        teacher_token_lp = teacher_log_probs.gather(1, labels_flat.unsqueeze(1)).squeeze(1)

        del student_log_probs, teacher_log_probs, student_flat, teacher_flat

        # Sentence-level mean over non-padding positions: [B]
        student_token_lp = student_token_lp.view(batch_size, seq_len)
        teacher_token_lp = teacher_token_lp.view(batch_size, seq_len)
        mask_2d = loss_mask.view(batch_size, seq_len).float()
        seq_len_valid = mask_2d.sum(-1).clamp(min=1)

        mean_s = (student_token_lp * mask_2d).sum(-1) / seq_len_valid  # [B]
        mean_t = (teacher_token_lp * mask_2d).sum(-1) / seq_len_valid  # [B]

        # Gap in probability space
        if reverse:
            gap = mean_s.exp() - mean_t.exp()   # SRKL: q - p
        else:
            gap = mean_t.exp() - mean_s.exp()   # SKL:  p - q

        gap_scalar = gap.mean().item()

        if anchor is None:
            # First batch: return fixed base_alpha, record gap as anchor
            return base_alpha, gap_scalar

        # Per-sample alpha: clip(1 - (1-base_alpha)*anchor/gap, 0.01, base_alpha)
        # Shape: [B, 1, 1] for broadcasting over seq and vocab dims
        alpha_per_sample = torch.clamp(
            1.0 - (1.0 - base_alpha) * anchor / (gap + 1e-5),
            min=1e-2, max=base_alpha
        ).unsqueeze(-1).unsqueeze(-1)   # [B, 1, 1]

        return alpha_per_sample, gap_scalar


def compute_kl_divergence(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Optional[Tensor] = None,
    temperature: float = 1.0,
    top_k: int = -1,
    reduction: str = 'batchmean',
    memory_efficient: bool = True,
    alpha: Optional[Any] = None,
    label_pad_token_id: int = -100,
    is_encoder_decoder: bool = False,
) -> Tensor:
    """
    Compute KL divergence between student and teacher distributions.
    
    When alpha is provided, computes Skew KL (SKL):
        SKL = D_KL(Teacher || alpha*Teacher + (1-alpha)*Student)
    
    Memory-optimized version: when top_k > 0 and memory_efficient=True,
    immediately frees full logits after top-k selection to save VRAM.

    Args:
        student_logits: Student model logits [batch_size, seq_len, vocab_size]
        teacher_logits: Teacher model logits [batch_size, seq_len, vocab_size]
        labels: Labels to create mask for padding positions [batch_size, seq_len]. 
                Positions with label_pad_token_id will be masked out.
        temperature: Temperature for scaling logits
        top_k: If > 0, only consider top k tokens for KL computation
        reduction: Reduction method ('batchmean', 'sum', 'mean', 'none')
                   - 'none': return per-token KL [batch_size, seq_len]
                   - 'mean': return per-sample mean KL [batch_size]
                   - 'batchmean': return mean over all valid tokens (scalar)
                   - 'sum': return sum over all valid tokens (scalar)
        memory_efficient: If True, aggressively free intermediate tensors when top_k > 0
        alpha: If provided, compute Skew KL with mixture coefficient alpha
        label_pad_token_id: Token ID for padding positions (default -100)
        is_encoder_decoder: Whether the model is an encoder-decoder model (default False)

    Returns:
        KL divergence loss. Shape depends on reduction method.
    """
    if student_logits.shape != teacher_logits.shape:
        # Truncate to smaller vocab as fallback (primary alignment happens in models.py)
        min_v = min(student_logits.shape[-1], teacher_logits.shape[-1])
        student_logits = student_logits[..., :min_v]
        teacher_logits = teacher_logits[..., :min_v]

    batch_size, seq_len, vocab_size = student_logits.shape

    # Shift labels and logits for causal LM (matching distillm-2 implementation)
    # For decoder-only models: logits[i] predicts labels[i+1]
    if not is_encoder_decoder and labels is not None:
        labels = labels[:, 1:].contiguous()
        student_logits = student_logits[:, :-1, :].contiguous()
        teacher_logits = teacher_logits[:, :-1, :].contiguous()
        batch_size, seq_len, vocab_size = student_logits.shape

    # Create loss mask from labels if provided
    if labels is not None:
        # labels shape: [batch_size, seq_len]
        loss_mask = (labels != label_pad_token_id).float()  # [batch_size, seq_len]
    else:
        # No labels provided, assume all positions are valid
        loss_mask = torch.ones(batch_size, seq_len, device=student_logits.device, dtype=torch.float32)

    # Flatten for position-wise processing
    student_flat = student_logits.view(-1, vocab_size) / temperature  # [B*S, V]
    teacher_flat = teacher_logits.view(-1, vocab_size) / temperature  # [B*S, V]
    loss_mask_flat = loss_mask.view(-1)  # [B*S]

    # Compute log probabilities
    teacher_log_probs = F.log_softmax(teacher_flat, dim=-1)  # [B*S, V]
    student_log_probs = F.log_softmax(student_flat, dim=-1)  # [B*S, V]

    is_tensor_alpha = isinstance(alpha, Tensor)
    use_skl = alpha is not None and (is_tensor_alpha or (alpha > 0 and alpha < 1))

    if use_skl:
        # Skew KL: D_KL(Teacher || alpha*Teacher + (1-alpha)*Student)
        if is_tensor_alpha:
            # alpha shape [B, 1, 1] → reshape to [B*S, 1] for broadcasting with [B*S, V]
            alpha_2d = alpha.expand(batch_size, seq_len, 1).reshape(batch_size * seq_len, 1)
            log_alpha = torch.log(alpha_2d)
            log_one_minus_alpha = torch.log(1.0 - alpha_2d)
        else:
            log_alpha = math.log(alpha)
            log_one_minus_alpha = math.log(1 - alpha)

        if top_k > 0 and top_k < vocab_size:
            # Top-k memory-efficient SKL: only compute over top-k teacher tokens
            teacher_top_k_vals, teacher_top_k_indices = torch.topk(teacher_flat, k=top_k, dim=-1)

            if memory_efficient:
                del teacher_flat, teacher_log_probs
                if teacher_logits._base is None:
                    teacher_logits.data = torch.empty(0, device=teacher_logits.device)

            teacher_log_probs_topk = F.log_softmax(teacher_top_k_vals, dim=-1)  # [B*S, K]
            student_topk = torch.gather(student_flat, -1, teacher_top_k_indices)  # [B*S, K]

            if memory_efficient:
                del student_flat, student_log_probs
                if student_logits._base is None:
                    student_logits.data = torch.empty(0, device=student_logits.device)

            student_log_probs_topk = F.log_softmax(student_topk, dim=-1)  # [B*S, K]

            mixture_log_probs = torch.logsumexp(
                torch.stack([
                    log_alpha + teacher_log_probs_topk,
                    log_one_minus_alpha + student_log_probs_topk
                ], dim=0), dim=0
            )  # [B*S, K]

            teacher_probs = teacher_log_probs_topk.exp()  # [B*S, K]
            kl_per_token_flat = (teacher_probs * (teacher_log_probs_topk - mixture_log_probs)).sum(-1)  # [B*S]
        else:
            mixture_log_probs = torch.logsumexp(
                torch.stack([
                    log_alpha + teacher_log_probs,
                    log_one_minus_alpha + student_log_probs
                ], dim=0), dim=0
            )  # [B*S, V]

            # SKL = sum(P_t * log(P_t / mixture))
            teacher_probs = teacher_log_probs.exp()  # [B*S, V]
            kl_per_token_flat = (teacher_probs * (teacher_log_probs - mixture_log_probs)).sum(-1)  # [B*S]

        # Reshape to [batch_size, seq_len]
        kl_per_token = kl_per_token_flat.view(batch_size, seq_len)  # [B, S]

        # Apply mask and compute per-sample mean
        masked_kl = kl_per_token * loss_mask  # [B, S]
        seq_lengths = loss_mask.sum(dim=-1).clamp(min=1.0)  # [B]
        kl_per_sample = masked_kl.sum(dim=-1) / seq_lengths  # [B]

        if reduction == 'none':
            # Return per-token KL (masked, padding positions will be 0)
            kl_div = masked_kl
        elif reduction == 'mean':
            # Return per-sample mean KL [batch_size]
            kl_div = kl_per_sample
        elif reduction == 'batchmean':
            # Return mean over all valid tokens across batch
            kl_div = masked_kl.sum() / loss_mask.sum()
        elif reduction == 'sum':
            # Return sum over all valid tokens
            kl_div = masked_kl.sum()
        else:
            kl_div = kl_per_sample.mean()
            
    elif top_k > 0 and top_k < vocab_size:
        # Top-k KL divergence (standard forward KL)
        teacher_top_k, teacher_top_k_indices = torch.topk(
            teacher_flat, k=top_k, dim=-1
        )
        
        # Memory optimization: immediately delete full teacher logits if not needed
        if memory_efficient:
            del teacher_flat, teacher_log_probs
            # If teacher_logits is the original tensor (not a view), try to free it
            if teacher_logits._base is None:
                teacher_logits.data = torch.empty(0, device=teacher_logits.device)
        
        # Create distributions
        teacher_dist = F.softmax(teacher_top_k, dim=-1)
        student_for_top_k = torch.gather(student_flat, -1, teacher_top_k_indices)
        
        # Memory optimization: delete full student logits after gathering
        if memory_efficient:
            del student_flat, student_log_probs
            if student_logits._base is None:
                student_logits.data = torch.empty(0, device=student_logits.device)
        
        student_log_probs_topk = F.log_softmax(student_for_top_k, dim=-1)

        # Compute KL divergence
        kl_div = F.kl_div(
            student_log_probs_topk,
            teacher_dist,
            reduction=reduction,
            log_target=False
        )
    else:
        # Full vocabulary KL divergence (standard forward KL)
        teacher_dist = teacher_log_probs.exp()  # [B*S, V]

        # Compute per-token KL divergence
        # KL(P_teacher || P_student) = sum(P_t * log(P_t / P_s))
        kl_per_token_flat = (teacher_dist * (teacher_log_probs - student_log_probs)).sum(-1)  # [B*S]
        
        # Reshape to [batch_size, seq_len]
        kl_per_token = kl_per_token_flat.view(batch_size, seq_len)  # [B, S]
        
        # Apply mask
        masked_kl = kl_per_token * loss_mask  # [B, S]
        seq_lengths = loss_mask.sum(dim=-1).clamp(min=1.0)  # [B]
        kl_per_sample = masked_kl.sum(dim=-1) / seq_lengths  # [B]

        if reduction == 'none':
            kl_div = masked_kl
        elif reduction == 'mean':
            kl_div = kl_per_sample
        elif reduction == 'batchmean':
            kl_div = masked_kl.sum() / loss_mask.sum()
        elif reduction == 'sum':
            kl_div = masked_kl.sum()
        else:
            kl_div = kl_per_sample.mean()

    return kl_div


def compute_jsd(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Optional[Tensor] = None,
    temperature: float = 1.0,
    jsd_alpha: float = 0.9,
    reduction: str = 'batchmean',
    label_pad_token_id: int = -100,
    is_encoder_decoder: bool = False,
) -> Tensor:
    """
    Compute Jensen-Shannon Divergence between student and teacher distributions.

    JSD = alpha * KL(Teacher || Mix) + (1 - alpha) * KL(Student || Mix)
    where Mix = alpha * Teacher + (1 - alpha) * Student

    This matches the GKD implementation in distillm-2.

    Args:
        student_logits: Student model logits [batch_size, seq_len, vocab_size]
        teacher_logits: Teacher model logits [batch_size, seq_len, vocab_size]
        labels: Labels to create mask for padding positions [batch_size, seq_len]
        temperature: Temperature for scaling logits
        jsd_alpha: Mixture coefficient (default 0.9, matching distillm-2)
        reduction: Reduction method ('batchmean', 'sum', 'mean', 'none')
        label_pad_token_id: Token ID for padding positions (default -100)
        is_encoder_decoder: Whether the model is an encoder-decoder model (default False)

    Returns:
        JSD loss. Shape depends on reduction method.
    """
    if student_logits.shape != teacher_logits.shape:
        min_v = min(student_logits.shape[-1], teacher_logits.shape[-1])
        student_logits = student_logits[..., :min_v]
        teacher_logits = teacher_logits[..., :min_v]

    batch_size, seq_len, vocab_size = student_logits.shape

    # Shift labels and logits for causal LM (matching distillm-2 implementation)
    # For decoder-only models: logits[i] predicts labels[i+1]
    if not is_encoder_decoder and labels is not None:
        labels = labels[:, 1:].contiguous()
        student_logits = student_logits[:, :-1, :].contiguous()
        teacher_logits = teacher_logits[:, :-1, :].contiguous()
        batch_size, seq_len, vocab_size = student_logits.shape

    # Create loss mask from labels if provided
    if labels is not None:
        loss_mask = (labels != label_pad_token_id).float()  # [batch_size, seq_len]
    else:
        loss_mask = torch.ones(batch_size, seq_len, device=student_logits.device, dtype=torch.float32)

    student_flat = student_logits.view(-1, vocab_size) / temperature
    teacher_flat = teacher_logits.view(-1, vocab_size) / temperature

    student_log_probs = F.log_softmax(student_flat, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_flat, dim=-1)

    # Mix = alpha * P_teacher + (1 - alpha) * P_student (in log space)
    log_alpha = math.log(jsd_alpha)
    log_one_minus_alpha = math.log(1.0 - jsd_alpha)
    mix_log_probs = torch.logsumexp(
        torch.stack([
            log_alpha + teacher_log_probs,
            log_one_minus_alpha + student_log_probs
        ], dim=0), dim=0
    )

    # KL(Teacher || Mix)
    teacher_probs = teacher_log_probs.exp()
    kl_teacher = (teacher_probs * (teacher_log_probs - mix_log_probs)).sum(-1)  # [B*S]

    # KL(Student || Mix)
    student_probs = student_log_probs.exp()
    kl_student = (student_probs * (student_log_probs - mix_log_probs)).sum(-1)  # [B*S]

    # JSD = alpha * KL(Teacher || Mix) + (1 - alpha) * KL(Student || Mix)
    jsd_per_token_flat = jsd_alpha * kl_teacher + (1.0 - jsd_alpha) * kl_student  # [B*S]
    
    # Reshape to [batch_size, seq_len]
    jsd_per_token = jsd_per_token_flat.view(batch_size, seq_len)  # [B, S]
    
    # Apply mask
    masked_jsd = jsd_per_token * loss_mask  # [B, S]
    seq_lengths = loss_mask.sum(dim=-1).clamp(min=1.0)  # [B]
    jsd_per_sample = masked_jsd.sum(dim=-1) / seq_lengths  # [B]

    if reduction == 'none':
        return masked_jsd
    elif reduction == 'mean':
        return jsd_per_sample
    elif reduction == 'batchmean':
        return masked_jsd.sum() / loss_mask.sum()
    elif reduction == 'sum':
        return masked_jsd.sum()
    else:
        return jsd_per_sample.mean()


def compute_reverse_kl_divergence(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Optional[Tensor] = None,
    temperature: float = 1.0,
    top_k: int = -1,
    reduction: str = 'batchmean',
    memory_efficient: bool = True,
    alpha: Optional[float] = None,
    label_pad_token_id: int = -100,
    is_encoder_decoder: bool = False,
) -> Tensor:
    """
    Compute reverse KL divergence between student and teacher distributions.
    
    Standard Reverse KL: KL(Student || Teacher) = sum(P_s * log(P_s / P_t))
    
    When alpha is provided, computes Skew Reverse KL (SRKL):
        SRKL = D_KL(Student || (1-alpha)*Teacher + alpha*Student)
    
    Memory-optimized version: when top_k > 0 and memory_efficient=True,
    immediately frees full logits after top-k selection to save VRAM.

    Args:
        student_logits: Student model logits [batch_size, seq_len, vocab_size]
        teacher_logits: Teacher model logits [batch_size, seq_len, vocab_size]
        labels: Labels to create mask for padding positions [batch_size, seq_len].
                Positions with label_pad_token_id will be masked out.
        temperature: Temperature for scaling logits
        top_k: If > 0, only consider top k tokens for KL computation
        reduction: Reduction method ('batchmean', 'sum', 'mean', 'none')
                   - 'none': return per-token KL [batch_size, seq_len]
                   - 'mean': return per-sample mean KL [batch_size]
                   - 'batchmean': return mean over all valid tokens (scalar)
                   - 'sum': return sum over all valid tokens (scalar)
        memory_efficient: If True, aggressively free intermediate tensors when top_k > 0
        alpha: If provided, compute Skew Reverse KL with mixture coefficient alpha
        label_pad_token_id: Token ID for padding positions (default -100)
        is_encoder_decoder: Whether the model is an encoder-decoder model (default False)

    Returns:
        Reverse KL divergence loss. Shape depends on reduction method.
    """
    if student_logits.shape != teacher_logits.shape:
        # Truncate to smaller vocab as fallback (primary alignment happens in models.py)
        min_v = min(student_logits.shape[-1], teacher_logits.shape[-1])
        student_logits = student_logits[..., :min_v]
        teacher_logits = teacher_logits[..., :min_v]

    batch_size, seq_len, vocab_size = student_logits.shape

    # Shift labels and logits for causal LM (matching distillm-2 implementation)
    # For decoder-only models: logits[i] predicts labels[i+1]
    if not is_encoder_decoder and labels is not None:
        labels = labels[:, 1:].contiguous()
        student_logits = student_logits[:, :-1, :].contiguous()
        teacher_logits = teacher_logits[:, :-1, :].contiguous()
        batch_size, seq_len, vocab_size = student_logits.shape

    # Create loss mask from labels if provided
    if labels is not None:
        # labels shape: [batch_size, seq_len]
        loss_mask = (labels != label_pad_token_id).float()  # [batch_size, seq_len]
    else:
        # No labels provided, assume all positions are valid
        loss_mask = torch.ones(batch_size, seq_len, device=student_logits.device, dtype=torch.float32)

    # Flatten for position-wise processing
    student_flat = student_logits.view(-1, vocab_size) / temperature  # [B*S, V]
    teacher_flat = teacher_logits.view(-1, vocab_size) / temperature  # [B*S, V]
    loss_mask_flat = loss_mask.view(-1)  # [B*S]

    # Compute log probabilities
    student_log_probs = F.log_softmax(student_flat, dim=-1)  # [B*S, V]
    teacher_log_probs = F.log_softmax(teacher_flat, dim=-1)  # [B*S, V]

    is_tensor_alpha = isinstance(alpha, Tensor)
    use_srkl = alpha is not None and (is_tensor_alpha or (alpha > 0 and alpha < 1))

    if use_srkl:
        # Skew Reverse KL: D_KL(Student || (1-alpha)*Teacher + alpha*Student)
        if is_tensor_alpha:
            # alpha shape [B, 1, 1] → reshape to [B*S, 1] for broadcasting with [B*S, V]
            alpha_2d = alpha.expand(batch_size, seq_len, 1).reshape(batch_size * seq_len, 1)
            log_alpha = torch.log(alpha_2d)
            log_one_minus_alpha = torch.log(1.0 - alpha_2d)
        else:
            log_alpha = math.log(alpha)
            log_one_minus_alpha = math.log(1 - alpha)

        if top_k > 0 and top_k < vocab_size:
            # Top-k memory-efficient SRKL: select top-k from student (the "p" distribution)
            student_top_k_vals, student_top_k_indices = torch.topk(student_flat, k=top_k, dim=-1)

            if memory_efficient:
                del student_flat, student_log_probs
                if student_logits._base is None:
                    student_logits.data = torch.empty(0, device=student_logits.device)

            student_log_probs_topk = F.log_softmax(student_top_k_vals, dim=-1)  # [B*S, K]
            teacher_topk = torch.gather(teacher_flat, -1, student_top_k_indices)  # [B*S, K]

            if memory_efficient:
                del teacher_flat, teacher_log_probs
                if teacher_logits._base is None:
                    teacher_logits.data = torch.empty(0, device=teacher_logits.device)

            teacher_log_probs_topk = F.log_softmax(teacher_topk, dim=-1)  # [B*S, K]

            # Mixture: log((1-alpha)*exp(teacher) + alpha*exp(student))
            # Student log probs are DETACHED in the mixture (reference distribution)
            mixture_log_probs = torch.logsumexp(
                torch.stack([
                    log_one_minus_alpha + teacher_log_probs_topk,
                    log_alpha + student_log_probs_topk.detach()
                ], dim=0), dim=0
            )  # [B*S, K]

            student_probs = student_log_probs_topk.exp()  # [B*S, K]
            kl_per_token_flat = (student_probs * (student_log_probs_topk - mixture_log_probs)).sum(-1)  # [B*S]
        else:
            # Mixture: log((1-alpha)*exp(teacher) + alpha*exp(student))
            # Student log probs are DETACHED in the mixture (reference distribution),
            # matching the official DistiLLM-2 implementation. Gradients flow only through
            # the numerator P_s*log(P_s), not through P_s's contribution to the denominator.
            mixture_log_probs = torch.logsumexp(
                torch.stack([
                    log_one_minus_alpha + teacher_log_probs,
                    log_alpha + student_log_probs.detach()
                ], dim=0), dim=0
            )  # [B*S, V]

            # SRKL = sum(P_s * log(P_s / mixture))
            student_probs = student_log_probs.exp()  # [B*S, V]
            kl_per_token_flat = (student_probs * (student_log_probs - mixture_log_probs)).sum(-1)  # [B*S]

        # Reshape to [batch_size, seq_len]
        kl_per_token = kl_per_token_flat.view(batch_size, seq_len)  # [B, S]

        # Apply mask and compute per-sample mean
        masked_kl = kl_per_token * loss_mask  # [B, S]
        seq_lengths = loss_mask.sum(dim=-1).clamp(min=1.0)  # [B]
        kl_per_sample = masked_kl.sum(dim=-1) / seq_lengths  # [B]

        if reduction == 'none':
            kl_div = masked_kl
        elif reduction == 'mean':
            kl_div = kl_per_sample
        elif reduction == 'batchmean':
            kl_div = masked_kl.sum() / loss_mask.sum()
        elif reduction == 'sum':
            kl_div = masked_kl.sum()
        else:
            kl_div = kl_per_sample.mean()
            
    elif top_k > 0 and top_k < vocab_size:
        # Top-k reverse KL divergence: select top-k from student distribution
        student_top_k, student_top_k_indices = torch.topk(
            student_flat, k=top_k, dim=-1
        )
        
        # Memory optimization: immediately delete full student logits if not needed
        if memory_efficient:
            del student_flat, student_log_probs
            if student_logits._base is None:
                student_logits.data = torch.empty(0, device=student_logits.device)

        # Create distributions
        student_dist = F.softmax(student_top_k, dim=-1)
        teacher_for_top_k = torch.gather(teacher_flat, -1, student_top_k_indices)
        
        # Memory optimization: delete full teacher logits after gathering
        if memory_efficient:
            del teacher_flat, teacher_log_probs
            if teacher_logits._base is None:
                teacher_logits.data = torch.empty(0, device=teacher_logits.device)
        
        teacher_log_probs_topk = F.log_softmax(teacher_for_top_k, dim=-1)

        # Compute reverse KL divergence: KL(Student || Teacher)
        kl_div = F.kl_div(
            teacher_log_probs_topk,
            student_dist,
            reduction=reduction,
            log_target=False
        )
    else:
        # Full vocabulary reverse KL divergence
        student_dist = student_log_probs.exp()  # [B*S, V]

        # Compute per-token reverse KL: KL(Student || Teacher) = sum(P_s * log(P_s / P_t))
        kl_per_token_flat = (student_dist * (student_log_probs - teacher_log_probs)).sum(-1)  # [B*S]
        
        # Reshape to [batch_size, seq_len]
        kl_per_token = kl_per_token_flat.view(batch_size, seq_len)  # [B, S]
        
        # Apply mask
        masked_kl = kl_per_token * loss_mask  # [B, S]
        seq_lengths = loss_mask.sum(dim=-1).clamp(min=1.0)  # [B]
        kl_per_sample = masked_kl.sum(dim=-1) / seq_lengths  # [B]

        if reduction == 'none':
            kl_div = masked_kl
        elif reduction == 'mean':
            kl_div = kl_per_sample
        elif reduction == 'batchmean':
            kl_div = masked_kl.sum() / loss_mask.sum()
        elif reduction == 'sum':
            kl_div = masked_kl.sum()
        else:
            kl_div = kl_per_sample.mean()

    return kl_div


def compute_joint_kl_divergence(
    student_chosen_logits: Tensor,
    student_rejected_logits: Tensor,
    teacher_chosen_logits: Tensor,
    teacher_rejected_logits: Tensor,
    alpha: float = 0.5,
    temperature: float = 1.0
) -> Tuple[Tensor, Tensor]:
    """
    Compute joint KL divergence for chosen and rejected pairs using mixture distributions.

    Args:
        student_chosen_logits: Student logits for chosen [batch_size, vocab_size]
        student_rejected_logits: Student logits for rejected [batch_size, vocab_size]
        teacher_chosen_logits: Teacher logits for chosen [batch_size, vocab_size]
        teacher_rejected_logits: Teacher logits for rejected [batch_size, vocab_size]
        alpha: Mixture coefficient
        temperature: Temperature for scaling

    Returns:
        Tuple of (chosen_position_kl, rejected_position_kl)
    """
    # Apply temperature
    student_chosen = student_chosen_logits / temperature
    student_rejected = student_rejected_logits / temperature
    teacher_chosen = teacher_chosen_logits / temperature
    teacher_rejected = teacher_rejected_logits / temperature

    # Compute mixture distributions for position-wise loss
    def logsumexp(x, y, alpha):
        """Compute log(alpha * exp(x) + (1-alpha) * exp(y))"""
        max_val = torch.max(x, y)
        return max_val + torch.log(alpha * torch.exp(x - max_val) + (1 - alpha) * torch.exp(y - max_val))

    # Create mixture distributions in log space
    log_alpha = math.log(alpha)
    log_one_minus_alpha = math.log(1 - alpha)

    # Teacher mixture: log(alpha * P_t(chosen) + (1-alpha) * P_t(rejected))
    teacher_chosen_log_probs = F.log_softmax(teacher_chosen, dim=-1)
    teacher_rejected_log_probs = F.log_softmax(teacher_rejected, dim=-1)

    teacher_mixture_chosen = logsumexp(
        teacher_chosen_log_probs + log_alpha,
        teacher_rejected_log_probs + log_one_minus_alpha,
        1.0
    )

    teacher_mixture_rejected = logsumexp(
        teacher_rejected_log_probs + log_alpha,
        teacher_chosen_log_probs + log_one_minus_alpha,
        1.0
    )

    # Student mixture distributions
    student_chosen_log_probs = F.log_softmax(student_chosen, dim=-1)
    student_rejected_log_probs = F.log_softmax(student_rejected, dim=-1)

    student_mixture_chosen = logsumexp(
        student_chosen_log_probs + log_alpha,
        student_rejected_log_probs + log_one_minus_alpha,
        1.0
    )

    student_mixture_rejected = logsumexp(
        student_rejected_log_probs + log_alpha,
        student_chosen_log_probs + log_one_minus_alpha,
        1.0
    )

    # Compute KL divergences
    chosen_position_kl = F.kl_div(
        student_mixture_chosen,
        teacher_mixture_chosen.exp(),  # Convert back to probabilities
        reduction='batchmean',
        log_target=False
    )

    rejected_position_kl = F.kl_div(
        student_mixture_rejected,
        teacher_mixture_rejected.exp(),  # Convert back to probabilities
        reduction='batchmean',
        log_target=False
    )

    return chosen_position_kl, rejected_position_kl
    """
    Compute start and end positions of answers in token sequences.

    Args:
        labels: Labels tensor [batch_size, seq_len]
        pad_token_id: Token ID used for padding (typically -100)

    Returns:
        Answer start positions tensor
    """
    answer_positions = []

    for batch_idx in range(labels.shape[0]):
        label_sequence = labels[batch_idx]

        # Find first non-padding token (start of answer)
        non_pad_mask = label_sequence != pad_token_id
        if non_pad_mask.any():
            first_answer_pos = non_pad_mask.argmax().item()
            answer_positions.append(first_answer_pos)
        else:
            answer_positions.append(0)  # Fallback if no answer tokens

    return torch.tensor(answer_positions, device=labels.device)


class AttributionLoss(torch.nn.Module):
    """Attribution loss for matching cross-layer feature contributions using transcoders."""

    def __init__(
        self,
        attribution_top_k: int = 50,
        attribution_temperature: float = 1.0,
        num_projections: int = 8,
        num_swd_iterations: int = 4,
        device: str = "cuda"
    ):
        super().__init__()
        self.attribution_top_k = attribution_top_k
        self.attribution_temperature = attribution_temperature
        self.num_projections = num_projections
        self.num_swd_iterations = num_swd_iterations
        self.device = device
        self.debug_step = 0

        total_projections = num_projections * num_swd_iterations
        logger.info(
            f"AttributionLoss initialized with top_k={attribution_top_k}, "
            f"temperature={attribution_temperature}, "
            f"num_projections={num_projections} (per iteration), "
            f"num_swd_iterations={num_swd_iterations}, "
            f"total_projections={total_projections}"
        )

    def forward(
        self,
        teacher_first_mlp: Dict[str, torch.Tensor],
        teacher_last_mlp: Dict[str, torch.Tensor],
        student_first_mlp: Dict[str, torch.Tensor],
        student_last_mlp: Dict[str, torch.Tensor],
        teacher_cross_layer_contrib: torch.Tensor,
        student_cross_layer_contrib: torch.Tensor,
        teacher_transcoders: Dict[str, Any],
        student_transcoders: Dict[str, Any],
        answer_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute attribution loss using transcoder activations from MLP I/O.

        Args:
            teacher_first_mlp: Teacher first layer MLP I/O dict with "input" and "output" tensors
            teacher_last_mlp: Teacher last layer MLP I/O dict with "input" and "output" tensors  
            student_first_mlp: Student first layer MLP I/O dict with "input" and "output" tensors
            student_last_mlp: Student last layer MLP I/O dict with "input" and "output" tensors
            teacher_cross_layer_contrib: Cached cross-layer contribution matrix for teacher model [n_features, n_features]
            student_cross_layer_contrib: Cached cross-layer contribution matrix for student model [n_features, n_features]
            answer_mask: Boolean mask for answer tokens [batch_size, seq_len]

        Returns:
            Attribution loss value
        """
        try:
            # Extract shape info [batch, seq_len, hidden_dim].
            # Note: teacher and student may have different hidden sizes
            batch_size, seq_len, teacher_hidden_dim = teacher_first_mlp["input"].shape
            _, _, student_hidden_dim = student_first_mlp["input"].shape
            
            # Flatten per-token MLP I/O to [batch*seq_len, hidden_dim].
            teacher_first_inputs = teacher_first_mlp["input"].reshape(-1, teacher_hidden_dim)
            teacher_last_inputs = teacher_last_mlp["input"].reshape(-1, teacher_hidden_dim)
            
            student_first_inputs = student_first_mlp["input"].reshape(-1, student_hidden_dim)
            student_last_inputs = student_last_mlp["input"].reshape(-1, student_hidden_dim)

            # Use separate transcoders for the first and last layer.
            # Teacher: first-layer transcoder encodes the input; last-layer transcoder encodes the output.
            with torch.no_grad():
                teacher_first_features = teacher_transcoders['first'].get_feature_activations(teacher_first_inputs)  # [batch*seq_len, n_features]
                teacher_last_features = teacher_transcoders['last'].get_feature_activations(teacher_last_inputs)    # [batch*seq_len, n_features]
                
            # Student: keep gradients.
            student_first_features = student_transcoders['first'].get_feature_activations(student_first_inputs)
            student_last_features = student_transcoders['last'].get_feature_activations(student_last_inputs)
            
            # Restore batch and seq_len dims: [batch, seq_len, n_features].
            teacher_first_features = teacher_first_features.reshape(batch_size, seq_len, -1)
            teacher_last_features = teacher_last_features.reshape(batch_size, seq_len, -1)
            student_first_features = student_first_features.reshape(batch_size, seq_len, -1)
            student_last_features = student_last_features.reshape(batch_size, seq_len, -1)
            
            # Compute attribution loss.
            attribution_loss = self._compute_attribution_loss_from_features(
                teacher_first_features=teacher_first_features,
                teacher_last_features=teacher_last_features,
                student_first_features=student_first_features,
                student_last_features=student_last_features,
                teacher_cross_layer_contrib=teacher_cross_layer_contrib,
                student_cross_layer_contrib=student_cross_layer_contrib,
                answer_mask=answer_mask
            )
            
            # Update debug counter.
            self.debug_step += 1
            
            return attribution_loss
            
        except Exception as e:
            logger.warning(f"Error in AttributionLoss forward: {e}")
            import traceback
            logger.warning(traceback.format_exc())
            return torch.tensor(0.0, device=self.device)

    def _compute_attribution_loss_from_features(
        self,
        teacher_first_features: torch.Tensor,
        teacher_last_features: torch.Tensor,
        student_first_features: torch.Tensor,
        student_last_features: torch.Tensor,
        teacher_cross_layer_contrib: torch.Tensor,
        student_cross_layer_contrib: torch.Tensor,
        answer_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute attribution loss from transcoder features.

        Memory-optimized version: releases intermediate tensors per batch.
        """
        batch_size, seq_len, n_features = teacher_first_features.shape
        device = student_first_features.device

        # Compute attribution loss for answer tokens using mask
        if answer_mask is not None:
            total_attribution_loss = torch.tensor(0.0, device=device)
            total_tokens = 0

            for b in range(batch_size):
                # Get answer positions from mask
                answer_positions = answer_mask[b].nonzero(as_tuple=True)[0]

                if len(answer_positions) > 0:
                    # Extract answer part using the mask
                    teacher_first_answer = teacher_first_features[b][answer_mask[b]]
                    teacher_last_answer = teacher_last_features[b][answer_mask[b]]
                    student_first_answer = student_first_features[b][answer_mask[b]]
                    student_last_answer = student_last_features[b][answer_mask[b]]

                    # Debug: log info about the answer span.
                    if hasattr(self, 'debug_step') and self.debug_step % 100 == 0:
                        logger.debug(f"Batch {b}: Answer tokens extracted: {len(answer_positions)} out of {seq_len} total tokens")

                    # Compute attribution for this sample
                    sample_loss = self._compute_sample_attribution(
                        teacher_first_answer, teacher_last_answer,
                        student_first_answer, student_last_answer,
                        teacher_cross_layer_contrib,
                        student_cross_layer_contrib
                    )

                    # Memory opt: release answer tensors after computing loss
                    del teacher_first_answer, teacher_last_answer
                    del student_first_answer, student_last_answer

                    if sample_loss is not None and not torch.isnan(sample_loss) and not torch.isinf(sample_loss):
                        total_attribution_loss = total_attribution_loss + sample_loss
                        total_tokens += len(answer_positions)

                    del sample_loss  # Memory opt: release sample loss

            if total_tokens > 0:
                return total_attribution_loss / total_tokens

        # If no answer positions or failed, return 0 loss
        logger.warning("Failed to compute attribution loss properly, returning 0.0")
        return torch.tensor(0.0, device=device)

    def _compute_sample_attribution(
        self,
        teacher_first_features: torch.Tensor,
        teacher_last_features: torch.Tensor,
        student_first_features: torch.Tensor,
        student_last_features: torch.Tensor,
        teacher_cross_layer_contrib: torch.Tensor,
        student_cross_layer_contrib: torch.Tensor
    ) -> torch.Tensor:
        """Compute attribution loss for a single sample's answer tokens.

        Attribution between feature pairs: z_TC^(l,i) × (f_d^i · f_e^i')
        where l < l', i is source feature, i' is target feature

        Memory-optimized version: explicitly delete intermediate tensors in loop.
        """
        try:
            answer_len, n_features = teacher_first_features.shape
            device = student_first_features.device

            # Safety check: limit answer_len to prevent OOM/SIGSEGV
            max_answer_len = 512  # Limit to prevent memory issues
            if answer_len > max_answer_len:
                logger.debug(f"Truncating answer_len from {answer_len} to {max_answer_len}")
                answer_len = max_answer_len

            top_k = min(self.attribution_top_k, n_features) if self.attribution_top_k > 0 else n_features

            total_loss = torch.tensor(0.0, device=device)

            # Compute attribution for each token
            for t in range(answer_len):
                # Get full attribution matrices for teacher and student
                # Teacher: z_TC^(l,i)(x^(l,t)_mid) × (f_d^i · f_e^i')
                # Use torch.no_grad() for teacher since it doesn't need gradients
                with torch.no_grad():
                    teacher_attribution = teacher_first_features[t].unsqueeze(1) * teacher_cross_layer_contrib  # [n_features, n_features]
                    teacher_flat = teacher_attribution.flatten()  # [n_features * n_features]
                    del teacher_attribution  # Memory opt: release immediately

                    # Select top-k indices from teacher (indices reused for student)
                    if top_k < len(teacher_flat):
                        _, teacher_top_k_indices = torch.topk(teacher_flat, k=top_k)
                        teacher_top_k_flat = teacher_flat[teacher_top_k_indices]
                    else:
                        teacher_top_k_indices = None
                        teacher_top_k_flat = teacher_flat
                    del teacher_flat  # Memory opt: release after extracting top-k

                # Student: needs gradients, so no torch.no_grad()
                student_attribution = student_first_features[t].unsqueeze(1) * student_cross_layer_contrib  # [n_features, n_features]
                student_flat = student_attribution.flatten()  # [n_features * n_features]
                del student_attribution  # Memory opt: release immediately

                # Extract corresponding top-k values from student using teacher indices
                if teacher_top_k_indices is not None:
                    student_top_k_flat = student_flat[teacher_top_k_indices]
                    del teacher_top_k_indices  # Memory opt: release indices
                else:
                    student_top_k_flat = student_flat
                del student_flat  # Memory opt: release after extracting top-k

                # Normalize the top-k attribution values to create probability distributions
                # Apply temperature scaling first
                teacher_scaled = teacher_top_k_flat / self.attribution_temperature
                student_scaled = student_top_k_flat / self.attribution_temperature
                del teacher_top_k_flat, student_top_k_flat  # Memory opt: release scaled versions

                # Create probability distributions with softmax
                teacher_dist = F.softmax(teacher_scaled, dim=-1)
                student_dist = F.softmax(student_scaled, dim=-1)
                del teacher_scaled, student_scaled  # Memory opt: release after softmax

                # Numerical stability - use in-place operations where possible
                teacher_dist = teacher_dist + 1e-8
                teacher_dist_normalized = teacher_dist / teacher_dist.sum()
                student_dist = student_dist + 1e-8
                student_dist_normalized = student_dist / student_dist.sum()
                del teacher_dist, student_dist  # Memory opt: release unnormalized

                # Use sliced Wasserstein distance for distribution matching on top-k positions
                # Reshape to 2D tensors for sliced_wasserstein_distance [1, top_k]
                teacher_dist_2d = teacher_dist_normalized.unsqueeze(0)  # [1, top_k]
                student_dist_2d = student_dist_normalized.unsqueeze(0)  # [1, top_k]

                # Multiple SWD iterations for stability (Monte Carlo averaging)
                # Each iteration uses num_projections random directions independently
                # Total effective projections = num_projections × num_swd_iterations
                swd_losses = []
                for _ in range(self.num_swd_iterations):
                    swd_loss_iter = sliced_wasserstein_distance(
                        teacher_dist_2d,
                        student_dist_2d,
                        num_projections=self.num_projections,
                        micro_num_projections=None  # No internal batching, handled by iterations
                    )
                    swd_losses.append(swd_loss_iter)

                # Stack and average (creates single operation in computation graph)
                swd_loss = torch.stack(swd_losses).mean()
                del swd_losses

                # Accumulate loss
                total_loss = total_loss + swd_loss

                # Memory opt: release distribution tensors
                del teacher_dist_normalized, student_dist_normalized
                del teacher_dist_2d, student_dist_2d, swd_loss

                # Extra aggressive cleanup every 10 tokens to prevent accumulation
                if t % 10 == 0 and t > 0:
                    torch.cuda.empty_cache()

            return total_loss / answer_len if answer_len > 0 else torch.tensor(0.0, device=device)

        except Exception as e:
            logger.warning(f"Error in _compute_sample_attribution: {e}")
            return torch.tensor(0.0, device=self.device)


if __name__ == "__main__":
    logger.info("Thought Graph Knowledge Distillation Loss Functions loaded successfully!")
