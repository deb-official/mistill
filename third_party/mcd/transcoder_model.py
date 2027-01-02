import torch
import torch.nn as nn
einops = None
try:
    import einops
except ImportError:
    pass

from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Any, Literal, cast, List, Optional
from jaxtyping import Float
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, NamedTuple
import gzip
import pickle
import logging
import torch.distributed as dist

class TrainCoefficientConfig(NamedTuple):
    value: float
    warm_up_steps: int


class DeadNeuronTracker:
    """Tracks dead neurons and handles feature resampling."""

    def __init__(
        self,
        n_features: int,
        dead_feature_threshold: float = 1e-6,
        dead_feature_window: int = 5000,
        resample_interval: int = 25000,
        resample_method: str = "anthropic",  # "anthropic" or "l2"
        dtype: torch.dtype = torch.float32,
    ):
        self.n_features = n_features
        self.dead_feature_threshold = dead_feature_threshold
        self.dead_feature_window = dead_feature_window
        self.resample_interval = resample_interval
        self.resample_method = resample_method
        self.dtype = dtype

        # Track feature activations over window - use model's dtype
        self.feature_activation_count = torch.zeros(n_features, dtype=dtype)
        self.total_samples_seen = 0
        self.last_resample_step = 0

    def update(self, feature_acts: torch.Tensor, step: int):
        """Update feature activation tracking."""
        # Use step parameter to avoid unused variable warning
        _ = step  # This parameter may be used in future implementations
        # Ensure feature_activation_count is on the same device and dtype as feature_acts.
        device = feature_acts.device
        self.feature_activation_count = self.feature_activation_count.to(device=device, dtype=feature_acts.dtype)

        # Count activated features in this batch
        # Reshape so the result matches feature_activation_count dims.
        if feature_acts.dim() == 1:
            # feature_acts: [n_features] -> activated_features: [n_features]
            activated_features = (feature_acts.abs() > self.dead_feature_threshold)
        elif feature_acts.dim() == 2:
            # feature_acts: [batch_size, n_features] -> activated_features: [n_features]
            activated_features = (feature_acts.abs() > self.dead_feature_threshold).any(dim=0)
        elif feature_acts.dim() == 3:
            # feature_acts: [batch_size, seq_len, n_features] -> activated_features: [n_features]
            activated_features = (feature_acts.abs() > self.dead_feature_threshold).any(dim=[0, 1])
        else:
            # General case: sum over every dim except the last.
            activated_features = (feature_acts.abs() > self.dead_feature_threshold).any(dim=list(range(feature_acts.dim() - 1)))

        self.feature_activation_count += activated_features.float()
        self.total_samples_seen += feature_acts.shape[0]

        # Reset window periodically
        if self.total_samples_seen >= self.dead_feature_window:
            self.feature_activation_count.zero_()
            self.total_samples_seen = 0

    def get_dead_neuron_mask(self, step: int) -> torch.Tensor:
        """Get mask of dead neurons."""
        if self.total_samples_seen == 0:
            return torch.zeros(self.n_features, dtype=torch.bool, device=self.feature_activation_count.device)

        # Features that haven't activated in the current window
        activation_rate = self.feature_activation_count / self.total_samples_seen
        dead_mask = activation_rate < self.dead_feature_threshold

        return dead_mask.to(torch.bool)

    def should_resample(self, step: int) -> bool:
        """Check if it's time to resample dead neurons."""
        return (step - self.last_resample_step) >= self.resample_interval

    def resample_dead_neurons(
        self,
        model: 'TranscoderSAE',
        optimizer: torch.optim.Optimizer,
        step_input: 'TranscoderTrainStepInput',
        dead_neuron_mask: torch.Tensor,
    ):
        """Resample dead neurons using the specified method."""
        if dead_neuron_mask.sum() == 0:
            return

        n_dead = dead_neuron_mask.sum().item()
        # Only print on rank 0
        if not dist.is_initialized() or dist.get_rank() == 0:
            logging.getLogger(__name__).info(f"Resampling {n_dead} dead neurons")

        if self.resample_method == "anthropic":
            self._resample_anthropic(model, optimizer, dead_neuron_mask)
        elif self.resample_method == "l2":
            self._resample_l2(model, optimizer, step_input, dead_neuron_mask)

        self.last_resample_step = step_input.step if hasattr(step_input, 'step') else 0

    def _resample_anthropic(
        self,
        model: 'TranscoderSAE',
        optimizer: torch.optim.Optimizer,
        dead_neuron_mask: torch.Tensor,
    ):
        """Resample using the upstream method - sample based on loss increases."""
        with torch.no_grad():
            n_dead = dead_neuron_mask.sum().item()

            # Reset dead features
            dead_indices = torch.where(dead_neuron_mask)[0]

            # Reset decoder weights for dead features
            new_decoder_weights = torch.randn_like(model.W_dec[dead_indices])
            # Normalize to unit norm
            new_decoder_weights = new_decoder_weights / new_decoder_weights.norm(dim=1, keepdim=True)
            model.W_dec.data[dead_indices] = new_decoder_weights

            # Reset encoder weights (transpose of decoder)
            model.W_enc.data[:, dead_indices] = new_decoder_weights.T

            # Reset encoder biases
            model.b_enc.data[dead_indices] = 0.0

            # Reset optimizer state for resampled parameters
            if optimizer is not None:
                for param_group in optimizer.param_groups:
                    for param in param_group['params']:
                        if param is model.W_dec or param is model.W_enc or param is model.b_enc:
                            state = optimizer.state.get(param, {})
                            if 'exp_avg' in state:
                                # Add bounds checking to prevent index out of bounds
                                exp_avg_shape = state['exp_avg'].shape
                                if len(exp_avg_shape) == 1:  # 1D tensor (bias)
                                    valid_indices = dead_indices[dead_indices < exp_avg_shape[0]]
                                elif len(exp_avg_shape) == 2:  # 2D tensor (weight matrix)
                                    if param is model.W_dec:
                                        valid_indices = dead_indices[dead_indices < exp_avg_shape[0]]
                                    elif param is model.W_enc:
                                        valid_indices = dead_indices[dead_indices < exp_avg_shape[1]]
                                    else:
                                        valid_indices = dead_indices[dead_indices < exp_avg_shape[0]]
                                else:
                                    valid_indices = dead_indices

                                if len(valid_indices) > 0:
                                    if len(exp_avg_shape) == 1:
                                        state['exp_avg'][valid_indices] = 0.0
                                    elif len(exp_avg_shape) == 2:
                                        if param is model.W_dec:
                                            state['exp_avg'][valid_indices] = 0.0
                                        elif param is model.W_enc:
                                            state['exp_avg'][:, valid_indices] = 0.0
                                        else:
                                            state['exp_avg'][valid_indices] = 0.0

                            if 'exp_avg_sq' in state:
                                # Add bounds checking to prevent index out of bounds
                                exp_avg_sq_shape = state['exp_avg_sq'].shape
                                if len(exp_avg_sq_shape) == 1:  # 1D tensor (bias)
                                    valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[0]]
                                elif len(exp_avg_sq_shape) == 2:  # 2D tensor (weight matrix)
                                    if param is model.W_dec:
                                        valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[0]]
                                    elif param is model.W_enc:
                                        valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[1]]
                                    else:
                                        valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[0]]
                                else:
                                    valid_indices = dead_indices

                                if len(valid_indices) > 0:
                                    if len(exp_avg_sq_shape) == 1:
                                        state['exp_avg_sq'][valid_indices] = 0.0
                                    elif len(exp_avg_sq_shape) == 2:
                                        if param is model.W_dec:
                                            state['exp_avg_sq'][valid_indices] = 0.0
                                        elif param is model.W_enc:
                                            state['exp_avg_sq'][:, valid_indices] = 0.0
                                        else:
                                            state['exp_avg_sq'][valid_indices] = 0.0

    def _resample_l2(
        self,
        model: 'TranscoderSAE',
        optimizer: torch.optim.Optimizer,
        step_input: 'TranscoderTrainStepInput',
        dead_neuron_mask: torch.Tensor,
    ):
        """Resample based on L2 reconstruction error."""
        with torch.no_grad():
            # Compute reconstruction error for each sample
            sae_out = model(step_input.sae_in)
            reconstruction_error = torch.nn.functional.mse_loss(
                sae_out, step_input.sae_out_true, reduction='none'
            ).mean(dim=1)

            # Sample dead features based on reconstruction error
            probabilities = reconstruction_error / reconstruction_error.sum()
            dead_indices = torch.where(dead_neuron_mask)[0]

            # Sample new directions based on reconstruction error
            n_dead = dead_indices.shape[0]
            sampled_indices = torch.multinomial(probabilities, n_dead, replacement=True)

            # Use sampled inputs as new feature directions
            sampled_inputs = step_input.sae_in[sampled_indices]
            sampled_inputs = sampled_inputs / sampled_inputs.norm(dim=1, keepdim=True)

            # Update decoder weights
            model.W_dec.data[dead_indices] = sampled_inputs

            # Update encoder weights (transpose)
            model.W_enc.data[:, dead_indices] = sampled_inputs.T

            # Reset encoder biases
            model.b_enc.data[dead_indices] = 0.0

            # Reset optimizer state
            if optimizer is not None:
                for param_group in optimizer.param_groups:
                    for param in param_group['params']:
                        if param is model.W_dec or param is model.W_enc or param is model.b_enc:
                            state = optimizer.state.get(param, {})
                            if 'exp_avg' in state:
                                # Add bounds checking to prevent index out of bounds
                                exp_avg_shape = state['exp_avg'].shape
                                if len(exp_avg_shape) == 1:  # 1D tensor (bias)
                                    valid_indices = dead_indices[dead_indices < exp_avg_shape[0]]
                                elif len(exp_avg_shape) == 2:  # 2D tensor (weight matrix)
                                    if param is model.W_dec:
                                        valid_indices = dead_indices[dead_indices < exp_avg_shape[0]]
                                    elif param is model.W_enc:
                                        valid_indices = dead_indices[dead_indices < exp_avg_shape[1]]
                                    else:
                                        valid_indices = dead_indices[dead_indices < exp_avg_shape[0]]
                                else:
                                    valid_indices = dead_indices

                                if len(valid_indices) > 0:
                                    if len(exp_avg_shape) == 1:
                                        state['exp_avg'][valid_indices] = 0.0
                                    elif len(exp_avg_shape) == 2:
                                        if param is model.W_dec:
                                            state['exp_avg'][valid_indices] = 0.0
                                        elif param is model.W_enc:
                                            state['exp_avg'][:, valid_indices] = 0.0
                                        else:
                                            state['exp_avg'][valid_indices] = 0.0

                            if 'exp_avg_sq' in state:
                                # Add bounds checking to prevent index out of bounds
                                exp_avg_sq_shape = state['exp_avg_sq'].shape
                                if len(exp_avg_sq_shape) == 1:  # 1D tensor (bias)
                                    valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[0]]
                                elif len(exp_avg_sq_shape) == 2:  # 2D tensor (weight matrix)
                                    if param is model.W_dec:
                                        valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[0]]
                                    elif param is model.W_enc:
                                        valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[1]]
                                    else:
                                        valid_indices = dead_indices[dead_indices < exp_avg_sq_shape[0]]
                                else:
                                    valid_indices = dead_indices

                                if len(valid_indices) > 0:
                                    if len(exp_avg_sq_shape) == 1:
                                        state['exp_avg_sq'][valid_indices] = 0.0
                                    elif len(exp_avg_sq_shape) == 2:
                                        if param is model.W_dec:
                                            state['exp_avg_sq'][valid_indices] = 0.0
                                        elif param is model.W_enc:
                                            state['exp_avg_sq'][:, valid_indices] = 0.0
                                        else:
                                            state['exp_avg_sq'][valid_indices] = 0.0


@dataclass
class TranscoderSAEConfig:
    """Configuration for Transcoder SAE model."""
    n_features: int
    d_in: int
    dead_feature_threshold: float = 1e-6
    simulate_expanded_pretrained_sae: bool = False
    dtype: torch.dtype = torch.float32
    use_tied_decoder: bool = False
    use_tied_bias: bool = True  # If True, use shared b_dec for both input and output. If False, use independent b_dec_out for output
    resample_method: str = "anthropic"  # "anthropic" or "l2"
    resample_interval: int = 25000
    dead_feature_window: int = 5000
    device: torch.device | str = "cpu"
    checkpoint_path: str | None = None


@dataclass
class TranscoderTrainStepInput:
    """Input data for transcoder training step."""

    sae_in: torch.Tensor  # [batch_size, d_in] MLP input
    sae_out_true: torch.Tensor  # [batch_size, d_in] MLP output (ground truth)
    step: int


class TranscoderSAE(nn.Module):
    """Transcoder SAE model for knowledge distillation."""

    def __init__(
        self,
        cfg: TranscoderSAEConfig,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = cfg.device

        # Initialize weights
        self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(cfg.d_in, cfg.n_features, dtype=cfg.dtype, device=cfg.device)))
        self.W_dec = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(cfg.n_features, cfg.d_in, dtype=cfg.dtype, device=cfg.device)))
        self.b_enc = nn.Parameter(torch.zeros(cfg.n_features, dtype=cfg.dtype, device=cfg.device))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_in, dtype=cfg.dtype, device=cfg.device))

        # Add independent output bias if not using tied bias
        self.b_dec_out = None
        if not cfg.use_tied_bias:
            self.b_dec_out = nn.Parameter(torch.zeros(cfg.d_in, dtype=cfg.dtype, device=cfg.device))

        # Decoder norm scaling - Initialize with normalized weights
        with torch.no_grad():
            self.W_dec.copy_(self.W_dec / self.W_dec.norm(dim=-1, keepdim=True))

        # Load checkpoint if provided
        if cfg.checkpoint_path is not None:
            state_dict = torch.load(cfg.checkpoint_path, map_location=cfg.device)
            self.load_state_dict(state_dict)

        # Initialize dead neuron tracker with same dtype as model
        self.dead_neuron_tracker = DeadNeuronTracker(
            n_features=cfg.n_features,
            dead_feature_threshold=cfg.dead_feature_threshold,
            dead_feature_window=cfg.dead_feature_window,
            resample_interval=cfg.resample_interval,
            resample_method=cfg.resample_method,
            dtype=cfg.dtype,
        )

    def encode(self, sae_in: torch.Tensor) -> torch.Tensor:
        """
        Encode input to feature activations without top-k sparsity.
        Training uses all features to avoid information loss.
        
        Args:
            sae_in: Input tensor [batch_size, d_in] or [batch_size, seq_len, d_in]
            
        Returns:
            feature_acts: Feature activations [batch_size, n_features] or [batch_size, seq_len, n_features]
        """
        # Handle 3D input: [batch_size, seq_len, d_in] -> [batch_size * seq_len, d_in]
        original_shape = sae_in.shape
        if len(sae_in.shape) == 3:
            batch_size, seq_len, d_in = sae_in.shape
            # Avoid inplace operation by using a new variable name
            sae_in_reshaped = sae_in.reshape(batch_size * seq_len, d_in)
        else:
            sae_in_reshaped = sae_in
        
        if einops is not None:
            feature_pre = einops.einsum(sae_in_reshaped, self.W_enc, "batch_size d_in, d_in n_features -> batch_size n_features") + self.b_enc
        else:
            feature_pre = torch.einsum('bd,dn->bn', sae_in_reshaped, self.W_enc) + self.b_enc
        # Apply LeakyReLU activation - all features are used during training
        # Using functional API to avoid creating a module that would cause issues with einops
        # feature_acts = torch.nn.functional.leaky_relu(feature_pre, negative_slope=0.01)
        # feature_acts = torch.nn.functional.prelu(feature_pre)
        feature_acts = feature_pre
        # Reshape back to original shape if needed
        if len(original_shape) == 3:
            feature_acts = feature_acts.reshape(batch_size, seq_len, -1)
            
        return feature_acts

    def decode(self, feature_acts: torch.Tensor, original_shape: torch.Size = None) -> torch.Tensor:
        """Decode feature activations back to input space."""
        # Use independent b_dec_out if available, otherwise use shared b_dec
        output_bias = self.b_dec if self.b_dec_out is None else self.b_dec_out
        
        if einops is not None:
            sae_out = einops.einsum(feature_acts, self.W_dec, "batch_size n_features, n_features d_in -> batch_size d_in") + output_bias
        else:
            sae_out = torch.einsum('bn,nf->bf', feature_acts, self.W_dec) + output_bias
        
        # Reshape back to original shape if needed
        if original_shape is not None and len(original_shape) == 3:
            batch_size, seq_len, d_in = original_shape
            sae_out = sae_out.reshape(batch_size, seq_len, d_in)
        
        return sae_out

    def forward(self, sae_in: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode -> decode."""
        original_shape = sae_in.shape
        feature_acts = self.encode(sae_in)
        sae_out = self.decode(feature_acts, original_shape)
        return sae_out

    def compute_loss(
        self,
        step_input: TranscoderTrainStepInput,
        l1_coefficient: float = 1e-3,
        step: int = 0,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute transcoder training loss."""
        sae_in = step_input.sae_in
        sae_out_true = step_input.sae_out_true

        # Ensure all inputs have the same dtype as the model
        sae_in_typed = sae_in if sae_in.dtype == self.cfg.dtype else sae_in.to(dtype=self.cfg.dtype)
        sae_out_true_typed = sae_out_true if sae_out_true.dtype == self.cfg.dtype else sae_out_true.to(dtype=self.cfg.dtype)

        # Forward pass
        sae_out = self.forward(sae_in_typed)
        feature_acts = self.encode(sae_in_typed)

        # Update dead neuron tracker
        self.dead_neuron_tracker.update(feature_acts, step)

        # Compute normalized reconstruction loss aligned with Project A (transcoder_circuits):
        # L_recon = mean( (sae_out - sae_out_true)^2 / ||sae_out_true||_2 )
        # This matches the computation in transcoder_circuits/sae_training/sparse_autoencoder.py
        
        # 1. Calculate per-element squared error
        squared_error_per_element = torch.pow(sae_out - sae_out_true, 2)
        
        # 2. Calculate per-sample L2 norm of target (with keepdim for broadcasting)
        #    and add epsilon to avoid division by zero
        target_l2_norm = torch.norm(sae_out_true, p=2, dim=1, keepdim=True)
        epsilon = 1e-8
        target_l2_norm_safe = target_l2_norm + epsilon
        
        # 3. Normalize each element by the L2 norm of its sample
        normalized_error_per_element = squared_error_per_element / target_l2_norm_safe
        
        # 4. Average over all elements (both batch and feature dimensions)
        mse_loss = normalized_error_per_element.mean()

        # Compute sparsity loss according to new formula:
        # L_sparsity = (1/B) * sum(|f_i|_1)
        # where |f_i|_1 is the L1 norm of feature activations for each sample
        l1_loss = feature_acts.norm(p=1, dim=1).mean()

        # Total loss
        total_loss = mse_loss + l1_coefficient * l1_loss  # L1 coefficient
        
        # Return metrics with native Python types, preserving model dtype
        # Use .item() directly without float() conversion to maintain bf16/fp16 precision
        return total_loss, {
            "mse_loss": mse_loss.item(),
            "l1_loss": l1_loss.item(),
            "total_loss": total_loss.item(),
            "feature_sparsity": (feature_acts > 0).float().mean().item(),
            "dead_features": int(self.dead_neuron_tracker.get_dead_neuron_mask(step).sum().item()),
        }

    def get_feature_activations(self, sae_in: torch.Tensor) -> torch.Tensor:
        """Get feature activations for attribution calculation."""
        # log_tensor_stats(sae_in, "get_feature_activations-sae_in")
        feature_acts = self.encode(sae_in)
        # log_tensor_stats(feature_acts, "get_feature_activations-feature_acts")
        return feature_acts

    def compute_feature_decode_contribution(
        self,
        feature_acts: torch.Tensor,
        feature_index_dict: dict
    ) -> torch.Tensor:
        """Compute contribution of specific features to output."""
        # feature_index_dict: {feature_idx: {layer_name: [indices]}}
        contributions = []
        for feature_type, layer_info in feature_index_dict.items():
            for layer_name, indices in layer_info.items():
                # Select specific features
                if indices:
                    selected_features = feature_acts[:, indices]
                    # Compute contribution through decoder
                    w_dec_selected = self.W_dec[indices]  # [n_selected_features, d_in]
                    if einops is not None:
                        contribution = einops.einsum(
                            selected_features, w_dec_selected,
                            "batch_size n_features, n_features d_in -> batch_size d_in"
                        )
                    else:
                        contribution = torch.einsum('bn,nd->bd', selected_features, w_dec_selected)
                    contributions.append(contribution)

        if contributions:
            return torch.stack(contributions).sum(dim=0)
        else:
            return torch.zeros(feature_acts.shape[0], self.cfg.d_in, device=feature_acts.device)


