"""Residual-stream capture and patching at chosen positions after chosen decoder layers (rebuttal S2-B).

A forward hook on decoder layer l sees the residual stream leaving that layer (the block's output tensor,
(batch, seq, d_model)). `capturing(layers, positions)` stores those vectors; `patching({l: (positions, vectors)})`
overwrites them, so every later layer at that position -- and every later position that attends to it -- runs on the
patched residual. Positions are indices along the current forward's sequence axis (a chunk fed against a cache).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def decoder_layers(model):
    mod = model
    for attr in ("model", "layers"):
        mod = getattr(mod, attr, mod)
    return mod


class ResidTap:
    def __init__(self, model):
        self.blocks = decoder_layers(model)
        self.mode = None
        self.cap_layers, self.cap_pos = set(), []
        self.captured = {}          # layer -> (len(cap_pos), d) float32
        self.patch = {}             # layer -> (LongTensor positions, (n, d) values)
        self._handles = []

    def _hook(self, layer):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            if self.mode == "capture" and layer in self.cap_layers:
                self.captured[layer] = out[0, self.cap_pos].detach().float().clone()
                return None
            if self.mode == "patch" and layer in self.patch:
                pos, vals = self.patch[layer]
                out2 = out.clone()
                out2[0, pos.to(out.device)] = vals.to(out.device, out.dtype)
                return (out2,) + tuple(output[1:]) if isinstance(output, tuple) else out2
            return None
        return hook

    def attach(self):
        if not self._handles:
            self._handles = [b.register_forward_hook(self._hook(i)) for i, b in enumerate(self.blocks)]

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def capturing(self, layers, positions):
        self.cap_layers, self.cap_pos, self.captured = set(layers), list(positions), {}
        prev, self.mode = self.mode, "capture"
        try:
            yield self
        finally:
            self.mode = prev

    @contextmanager
    def patching(self, spec):
        """spec: {layer: (positions, values (n, d))}."""
        self.patch = {int(l): (torch.as_tensor(p, dtype=torch.long), v) for l, (p, v) in spec.items()}
        prev, self.mode = self.mode, "patch"
        try:
            yield self
        finally:
            self.mode = prev
            self.patch = {}
