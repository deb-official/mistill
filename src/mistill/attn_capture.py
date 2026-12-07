"""Selective attention extraction for long-context mechanistic analysis.

WHY THIS EXISTS
---------------
`output_attentions=True` is infeasible at the scale this project needs. For Qwen3-14B at
86k context a single layer's attention tensor is
    40 heads x 86016 x 86016 x 2 bytes ~= 592 GB
and even one head is 14.8 GB. HuggingFace will OOM immediately.

But the paper's scores are only defined at *selected* query positions (early-CoT positions
for Phase 1, refinement positions for Phase 2) -- a few dozen, not all 86k. One attention
row is 86k floats = 344 KB. So we capture post-RoPE Q and K during a normal
(flash/sdpa) forward pass, then compute attention rows on demand only where needed, and
reduce them to statistics without ever materialising the full matrix.

APPROACH
--------
We wrap the model's attention *interface function* rather than reconstructing Q/K from the
projections ourselves. That means RoPE, Qwen3's per-head q_norm/k_norm, and any future
architecture change are all applied by the model's own code -- we get exactly the tensors
the model used, with no chance of a silent reimplementation drift. The wrapper stashes
Q/K for the requested layers and then delegates to the real implementation, so the forward
pass itself still uses flash/sdpa and stays memory-cheap.

Correctness is verified in tests against `output_attentions=True` at small context.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterable

import torch


def rows_from_qk(q, k, positions, n_rep, scaling, q_index=None):
    """(H, len(positions), K) causal attention rows from post-RoPE Q/K tensors.

    The same computation as AttentionCapture.attention_rows, as a free function so a caller can
    hold Q/K itself -- which the mech arm must do: it needs the layer's projections wrapped in
    gradient checkpointing (they cost ~1.3 GiB of retained intermediates per layer at 36k tokens
    for ~150 MB of tensors it actually uses), and a checkpointed region's outputs have to be
    returned, not stashed as a side effect.

    q: (1, H, Q_kept, d) -- already restricted to the captured positions when q_index is given.
    k: (1, H_kv, K, d).
    """
    kk = _repeat_kv(k, n_rep)
    idx = [q_index[p] for p in positions] if q_index is not None else list(positions)
    qv = q[0, :, idx].float()                                # (H, Q, d)
    kv = kk[0].float()                                       # (H, K, d)
    scores = torch.einsum("hqd,hkd->hqk", qv, kv) * scaling
    pos = torch.tensor(list(positions), device=scores.device)
    mask = torch.arange(kv.shape[1], device=scores.device)[None, :] > pos[:, None]
    return torch.softmax(scores.masked_fill(mask[None], float("-inf")), dim=-1)


class CaptureDone(Exception):
    """Raised by a short-circuiting capture once Q/K/V are stashed, to abandon the rest of the
    layer. Returning zeros instead would still run o_proj on a full-size tensor and leave both
    it and its input in the autograd graph -- hundreds of MB per layer, retained for a result
    the caller discards. The projections that produced Q/K/V are already in the graph, so
    nothing needed is lost by unwinding here."""


def _repeat_kv(k: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand GQA key heads to match query heads. (b, kvh, s, d) -> (b, kvh*n_rep, s, d)"""
    if n_rep == 1:
        return k
    b, kvh, s, d = k.shape
    return k[:, :, None].expand(b, kvh, n_rep, s, d).reshape(b, kvh * n_rep, s, d)


class AttentionCapture:
    """Stashes post-RoPE Q/K for chosen layers during a forward pass.

    Usage:
        cap = AttentionCapture(model, layers=[0, 5, 10])
        with cap.capturing():
            model(input_ids)
        row = cap.attention_row(layer=5, head=3, query_pos=1024)
    """

    def __init__(self, model, layers: Iterable[int] | None = None, keep_on_cpu: bool = False,
                 query_positions: Iterable[int] | None = None, capture_v: bool = False,
                 detach: bool = True, short_circuit: bool = False):
        self.model = model
        # short_circuit: for captured layers, abandon the layer (raising CaptureDone) as soon as
        # Q/K/V are stashed, instead of delegating to the real attention. Only legal when the
        # layer's OUTPUT is discarded and the caller wants Q/K/V alone -- which is the mech arm's
        # re-run (DT-001): it needs rows at ~200 query positions, not the full 36k x 36k
        # attention the delegate would compute for every layer in the pool, and it needs neither
        # o_proj nor anything after it. The model's own q_proj/k_proj/v_proj, RoPE and
        # q_norm/k_norm still run, so the tensors captured are exactly the ones the model used.
        self.short_circuit = short_circuit
        # detach=False keeps Q/K in the autograd graph so attention rows recomputed from
        # them carry gradient -- what a student under an attention-matching loss needs
        # (DT-000). Analysis code leaves the default.
        self.detach = detach
        cfg = model.config
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = getattr(cfg, "num_key_value_heads", self.n_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // self.n_heads)
        self.scaling = self.head_dim ** -0.5
        self.layers = set(range(cfg.num_hidden_layers) if layers is None else layers)
        self.keep_on_cpu = keep_on_cpu
        # Only these query positions are retained from Q. `attention_row` needs one Q
        # vector per call but every K vector, so keeping all of Q costs n_heads/n_kv_heads
        # times more memory than keeping all of K -- 921 MB vs 184 MB per layer at 90k
        # tokens on this model. Restricting Q is what makes all-layer capture affordable.
        self.query_positions = None if query_positions is None else sorted(query_positions)
        self._qpos_index = (None if self.query_positions is None
                            else {p: i for i, p in enumerate(self.query_positions)})
        self.q: dict[int, torch.Tensor] = {}
        self.k: dict[int, torch.Tensor] = {}
        # V is needed only for the OV path -- the residual-stream write
        # Delta^h(q) = W_O^h @ (alpha^h_q . V^h) that CoarseScore's alignment term
        # requires. Capturing it is opt-in because it costs as much memory as K.
        self.v: dict[int, torch.Tensor] = {}
        self.capture_v = capture_v

    def _make_wrapper(self, original):
        def wrapper(module, query, key, value, attention_mask, *args, **kwargs):
            idx = getattr(module, "layer_idx", None)
            if idx in self.layers:
                q, k = (query.detach(), key.detach()) if self.detach else (query, key)
                if self.query_positions is not None and q.shape[2] > 1:
                    # Skip decode steps (seq len 1); slice prefill down to what we need.
                    keep = [p for p in self.query_positions if p < q.shape[2]]
                    if not keep:
                        return original(module, query, key, value, attention_mask,
                                        *args, **kwargs)
                    q = q[:, :, keep, :]
                v = (value.detach() if self.detach else value) if self.capture_v else None
                if self.keep_on_cpu:
                    q, k = q.cpu(), k.cpu()
                    v = v.cpu() if v is not None else None
                self.q[idx], self.k[idx] = q, k
                if v is not None:
                    self.v[idx] = v
                if self.short_circuit:
                    raise CaptureDone
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        return wrapper

    @contextmanager
    def capturing(self):
        """Stash post-RoPE Q/K during a forward pass, then restore the originals.

        Two dispatch paths must be covered. Registry implementations (sdpa,
        flash_attention_*, flex_attention) live in ALL_ATTENTION_FUNCTIONS. `eager` does
        NOT: the model calls

            ALL_ATTENTION_FUNCTIONS.get_interface(impl, eager_attention_forward)

        passing the module-level `eager_attention_forward` as the fallback. Wrapping only
        the registry would silently capture nothing under eager -- or worse, capture from
        a different forward pass than the one being compared against, which manifests as a
        small-but-real numerical discrepancy rather than an obvious failure.
        """
        import sys
        import transformers.modeling_utils as mu

        registry = mu.ALL_ATTENTION_FUNCTIONS
        impl = self.model.config._attn_implementation
        restore = []

        if impl in registry:
            original = registry[impl]
            registry[impl] = self._make_wrapper(original)
            restore.append(lambda o=original: registry.__setitem__(impl, o))

        # eager (and any impl not in the registry) resolves to the modeling module's
        # `eager_attention_forward`; patch that symbol so capture works there too.
        mod = sys.modules.get(type(self.model).__module__)
        if mod is not None and hasattr(mod, "eager_attention_forward"):
            original_eager = mod.eager_attention_forward
            mod.eager_attention_forward = self._make_wrapper(original_eager)
            restore.append(lambda o=original_eager: setattr(mod, "eager_attention_forward", o))

        if not restore:
            raise RuntimeError(
                f"could not hook attn_implementation {impl!r}: not in "
                f"ALL_ATTENTION_FUNCTIONS ({sorted(registry)}) and no "
                f"eager_attention_forward in {type(self.model).__module__}"
            )
        try:
            yield self
        finally:
            for undo in restore:
                undo()

    def clear(self):
        self.q.clear()
        self.k.clear()
        self.v.clear()

    def head_write(self, layer: int, head: int, query_pos: int,
                   device: torch.device | None = None) -> torch.Tensor:
        """Delta^h(q): the residual-stream update written by one head at one position.

        This is the OV half of the circuit -- what the head actually adds to the
        residual stream -- as opposed to `attention_row`, which is the QK half. The
        paper's CoarseScore multiplies attention sharpness by cos(Delta^h(q), anchor),
        so the alignment term cannot be computed from Q and K alone.

            Delta^h(q) = W_O[:, h*d : (h+1)*d] @ (alpha^h_q . V^h)
        """
        if layer not in self.v:
            raise KeyError(
                f"layer {layer} has no V captured; construct with capture_v=True")
        a = self.attention_row(layer, head, query_pos, device=device)      # (pos+1,)
        v = _repeat_kv(self.v[layer], self.n_rep)
        if device is not None:
            v = v.to(device)
        vh = v[0, head, : query_pos + 1].float()                           # (pos+1, d)
        z = a @ vh                                                         # (d,)
        wo = self._out_proj(layer).to(z.device).float()
        d = self.head_dim
        return wo[:, head * d:(head + 1) * d] @ z                          # (d_model,)

    def _out_proj(self, layer: int) -> torch.Tensor:
        """The o_proj weight for a layer, located without assuming a model class."""
        mod = self.model
        for attr in ("model", "layers"):
            mod = getattr(mod, attr, mod)
        blk = mod[layer]
        for name in ("self_attn", "attn", "attention"):
            att = getattr(blk, name, None)
            if att is not None:
                break
        else:
            raise AttributeError(f"no attention submodule on block {layer}")
        for name in ("o_proj", "out_proj", "dense", "wo"):
            proj = getattr(att, name, None)
            if proj is not None:
                return proj.weight
        raise AttributeError(f"no output projection on {type(att).__name__}")

    def attention_row(self, layer: int, head: int, query_pos: int,
                      device: torch.device | None = None) -> torch.Tensor:
        """Causal attention distribution of one head at one query position.

        Returns a 1-D tensor of length (query_pos + 1) -- the softmax over all key
        positions the causal mask permits. Cost is O(seq * head_dim), not O(seq^2).
        """
        if layer not in self.q:
            raise KeyError(f"layer {layer} not captured; captured: {sorted(self.q)}")
        q = self.q[layer]
        k = _repeat_kv(self.k[layer], self.n_rep)
        if device is not None:
            q, k = q.to(device), k.to(device)
        # q: (b, n_heads, seq_kept, head_dim); k: (b, n_heads, seq, head_dim)
        q_idx = query_pos
        if self._qpos_index is not None:
            if query_pos not in self._qpos_index:
                raise KeyError(
                    f"query_pos {query_pos} was not captured; capture was restricted to "
                    f"{self.query_positions}")
            q_idx = self._qpos_index[query_pos]
        qv = q[0, head, q_idx].float()                        # (head_dim,)
        kv = k[0, head, : query_pos + 1].float()              # (query_pos+1, head_dim)
        scores = (kv @ qv) * self.scaling
        return torch.softmax(scores, dim=-1)

    def attention_rows(self, layer: int, query_positions: Iterable[int] | None = None,
                       device: torch.device | None = None) -> torch.Tensor:
        """Causal attention of every head at several query positions at once: (H, Q, K)
        over all K key positions, masked and softmaxed in fp32. Differentiable when the
        capture was made with detach=False. Defaults to the captured positions."""
        if layer not in self.q:
            raise KeyError(f"layer {layer} not captured; captured: {sorted(self.q)}")
        q = self.q[layer]
        k = _repeat_kv(self.k[layer], self.n_rep)
        if device is not None:
            q, k = q.to(device), k.to(device)
        if query_positions is None:
            query_positions = self.query_positions if self.query_positions is not None else list(range(q.shape[2]))
        query_positions = list(query_positions)
        q_idx = [self._qpos_index[p] for p in query_positions] if self._qpos_index is not None else query_positions
        qv = q[0, :, q_idx].float()                              # (H, Q, d)
        kv = k[0].float()                                        # (H, K, d)
        scores = torch.einsum("hqd,hkd->hqk", qv, kv) * self.scaling
        pos = torch.tensor(query_positions, device=scores.device)
        mask = torch.arange(kv.shape[1], device=scores.device)[None, :] > pos[:, None]   # (Q, K)
        scores = scores.masked_fill(mask[None], float("-inf"))
        return torch.softmax(scores, dim=-1)

    def excess_kurtosis(self, layer: int, head: int, query_pos: int,
                        eps: float = 1e-6, device: torch.device | None = None) -> float:
        """Excess kurtosis of an attention row -- the sharpness term of CoarseScore.

        Uses the moment-based estimator on the attention distribution itself, matching
        the paper's Appendix definition.
        """
        a = self.attention_row(layer, head, query_pos, device=device)
        mu = a.mean()
        d = a - mu
        m2 = (d.pow(2)).mean()
        m4 = (d.pow(4)).mean()
        return float(m4 / (m2 + eps) ** 2 - 3.0)
