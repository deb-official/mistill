"""Per-head intervention on the attention output (HD-001).

Each attention layer's `o_proj` takes the concatenated per-head outputs, head-major:
x[..., h*d:(h+1)*d] is head h's output before the output projection. A forward pre-hook on
`o_proj` therefore sees every head of the layer at once and can

    mean    accumulate the per-position mean of x over a prefill -- the mean-ablation baseline
    leaf    replace x with a leaf tensor that requires grad, so a backward from a scalar
            metric yields d metric / d x_h for every head in one pass (attribution patching)
    patch   replace chosen head slices at chosen positions with the baseline (exact patching),
            or with supplied values -- a clean run's head outputs knocked into another context
    capture store the per-head outputs at the last position (the clean values for knock-in)
    ablate  (DT-003 A1, component necessity) replace chosen heads by REFERENCE means at EVERY
            position of every forward run inside the context -- prefill chunks and q_len = 1
            decode steps alike, every batch row -- so a whole generation runs without them.
            The means come from a file written once on development prompts
            (`save_reference_means` / `load_reference_means`, with their provenance); the
            prompt's own means and zeroing are deliberately not offered.

`AttentionCapture` only reads; this is the write side, and it deliberately does not touch
the attention interface -- the model's own attention computation is left alone and only the
tensor entering `o_proj` is manipulated.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def out_proj_module(model, layer):
    mod = model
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
            return proj
    raise AttributeError(f"no output projection on {type(att).__name__}")


class HeadTap:
    def __init__(self, model, layers=None):
        cfg = model.config
        self.model = model
        self.n_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // self.n_heads)
        self.layers = list(range(cfg.num_hidden_layers) if layers is None else layers)
        self.mods = {l: out_proj_module(model, l) for l in self.layers}
        self.mode = None
        self.mean_sum = {l: None for l in self.layers}
        self.mean_n = 0
        self.leaves = {}
        self.alpha = None          # leaf mode: interpolate mu + alpha*(x - mu) for integrated gradients
        self.patch = {}            # layer -> (positions LongTensor, head_mask BoolTensor(H), values or None)
        self.captured = {}         # layer -> (H*d) head outputs at the last position of the last capture
        self.ablate = {}           # ablate mode: layer -> (dims LongTensor, replacement values) for every position
        self._handles = []

    # ------------------------------------------------------------------ hooks
    def _pre_hook(self, layer):
        def hook(module, args):
            x = args[0]
            if self.mode == "mean":
                s = x.detach().float().sum(dim=(0, 1))
                self.mean_sum[layer] = s if self.mean_sum[layer] is None else self.mean_sum[layer] + s
                if layer == self.layers[0]:
                    self.mean_n += x.shape[0] * x.shape[1]
                return None
            if self.mode == "leaf":
                # Keep the graph intact: x already carries gradient from earlier layers' leaves
                # (through later attention layers' Q/K/V at every position), so it must NOT be
                # detached -- until 2026-09-13 it was, which cut every path except the direct
                # residual one at the scored position and left multi-position attribution at
                # zero. A layer whose input has no grad history (the first layer: frozen
                # weights, plain embeddings) gets a fresh leaf; the others retain their grad.
                mu = self.mu(layer).to(x.dtype) if self.alpha is not None else None
                x2 = x.clone() if mu is None else (mu + self.alpha * (x - mu))
                if x2.requires_grad:
                    x2.retain_grad()
                else:
                    x2.requires_grad_(True)
                self.leaves[layer] = x2
                return (x2,) + tuple(args[1:])
            if self.mode == "capture":
                self.captured[layer] = x.detach()[0, -1].clone()
                return None
            if self.mode == "patch" and layer in self.patch:
                pos, hmask, vals = self.patch[layer]
                x2 = x.clone()
                src = (self.mu(layer) if vals is None else vals).to(x.dtype)
                H, d = self.n_heads, self.head_dim
                rep = src.view(H, d)[hmask].reshape(-1)         # replacement for masked heads
                idx = torch.nonzero(hmask.repeat_interleave(d)).squeeze(-1).to(x.device)
                pos = pos.to(x.device)
                # one index_put over (positions x masked dims); x2[:, pos][..., idx] = would write a copy
                x2[0, pos[:, None], idx[None, :]] = rep
                return (x2,) + tuple(args[1:])
            if self.mode == "ablate" and layer in self.ablate:
                idx, rep = self.ablate[layer]
                x2 = x.clone()
                x2[..., idx.to(x.device)] = rep.to(device=x.device, dtype=x.dtype)   # every row, every position
                return (x2,) + tuple(args[1:])
            return None
        return hook

    def attach(self):
        if not self._handles:
            self._handles = [self.mods[l].register_forward_pre_hook(self._pre_hook(l)) for l in self.layers]

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    # ------------------------------------------------------------------ modes
    @contextmanager
    def _in_mode(self, mode):
        prev = self.mode
        self.mode = mode
        try:
            yield self
        finally:
            self.mode = prev

    def capturing_mean(self):
        return self._in_mode("mean")

    def leaf(self):
        self.leaves = {}
        return self._in_mode("leaf")

    def capturing(self):
        self.captured = {}
        return self._in_mode("capture")

    @contextmanager
    def patching(self, spec):
        """spec: {layer: (positions, head_mask[, values])} -- positions are indices within the
        current forward's sequence axis; head_mask is a bool tensor of length n_heads; values,
        if given, is an (H*d) tensor written into the masked heads instead of the mean."""
        self.patch = {}
        for l, entry in spec.items():
            p, m = entry[0], entry[1]
            v = entry[2] if len(entry) > 2 else None
            self.patch[l] = (torch.as_tensor(p, dtype=torch.long), torch.as_tensor(m, dtype=torch.bool),
                             None if v is None else v.to(self.mods[l].weight.device))
        with self._in_mode("patch"):
            yield self
        self.patch = {}

    @contextmanager
    def ablating(self, head_set, means):
        """All-position mean-ablation of `head_set` [(layer, head), ...]: inside the context every forward
        (any q_len, any batch size) has those heads' outputs replaced by their reference means from `means`
        ({layer: (H*d) tensor}, see `load_reference_means`). Positions are not indexed, so a chunked prefill,
        a one-shot prefill and a cached decode are all intervened identically (tests/test_ef_intervene.py)."""
        H, d = self.n_heads, self.head_dim
        self.ablate = {}
        for l, h in head_set:
            if l not in self.ablate:
                self.ablate[l] = torch.zeros(H, dtype=torch.bool)
            self.ablate[l][h] = True
        for l, hmask in list(self.ablate.items()):
            if l not in means:
                raise KeyError(f"no reference mean for layer {l}")
            mu = torch.as_tensor(means[l]).reshape(H, d)
            idx = torch.nonzero(hmask.repeat_interleave(d)).squeeze(-1)
            self.ablate[l] = (idx, mu[hmask].reshape(-1))
        with self._in_mode("ablate"):
            yield self
        self.ablate = {}

    def reference_means(self):
        """{layer: (H*d) float32 CPU tensor} of the means accumulated so far under capturing_mean()."""
        return {l: self.mu(l).detach().float().cpu() for l in self.layers}

    # ------------------------------------------------------------------ readouts
    def mu(self, layer):
        if self.mean_sum[layer] is None or self.mean_n == 0:
            raise RuntimeError("no mean captured; run a forward under capturing_mean() first")
        return self.mean_sum[layer] / self.mean_n

    def head_grads(self, layer):
        """(H, d) gradient of the last backward w.r.t. this layer's head outputs at the
        single scored position (the leaf must be (1, 1, H*d))."""
        g = self.leaves[layer].grad
        return g[0, -1].view(self.n_heads, self.head_dim)

    def head_values(self, layer):
        return self.leaves[layer].detach()[0, -1].view(self.n_heads, self.head_dim)

    def head_grads_all(self, layer):
        """(S, H, d) gradient at every position of the last backward (multi-token forwards,
        e.g. a window of prose positions plus a forcing suffix)."""
        g = self.leaves[layer].grad
        return g[0].view(g.shape[1], self.n_heads, self.head_dim)

    def head_values_all(self, layer):
        z = self.leaves[layer].detach()
        return z[0].view(z.shape[1], self.n_heads, self.head_dim)

    def spec_for(self, head_set, position=0, values=None):
        """Patching spec for a set of (layer, head) pairs at one position (or a list of
        positions along the forward's sequence axis). With `values`
        ({layer: (H*d)}, e.g. `captured` from a clean run) the heads are knocked in rather
        than mean-ablated."""
        pos = [position] if isinstance(position, int) else list(position)
        spec = {}
        for l, h in head_set:
            if l not in spec:
                spec[l] = [pos, torch.zeros(self.n_heads, dtype=torch.bool),
                           None if values is None else values[l]]
            spec[l][1][h] = True
        return {l: tuple(v) for l, v in spec.items()}

    def spec_all(self, position=0, values=None):
        """Every head of every layer at one position (the knock-in ceiling)."""
        return {l: ([position], torch.ones(self.n_heads, dtype=torch.bool),
                    None if values is None else values[l]) for l in self.layers}

    def spec_complement(self, head_set, position=0):
        """Everything EXCEPT head_set, at one position (for sufficiency)."""
        keep = set(head_set)
        spec = {}
        for l in self.layers:
            m = torch.ones(self.n_heads, dtype=torch.bool)
            for h in range(self.n_heads):
                if (l, h) in keep:
                    m[h] = False
            if m.any():
                spec[l] = ([position], m)
        return spec


def save_reference_means(path, means, provenance):
    """Write {layer: (H*d)} reference means with their provenance (which prompts, which positions, which model)
    as one torch file; `provenance` is a JSON-serialisable dict and is stored verbatim beside the tensors."""
    import json
    torch.save({"means": {int(l): torch.as_tensor(v).float().cpu() for l, v in means.items()},
                "provenance": json.loads(json.dumps(provenance))}, path)


def load_reference_means(path, device=None):
    """(means {layer: (H*d) tensor}, provenance dict) from `save_reference_means`."""
    blob = torch.load(path, map_location="cpu")
    means = {int(l): (v.to(device) if device is not None else v) for l, v in blob["means"].items()}
    return means, blob.get("provenance", {})

