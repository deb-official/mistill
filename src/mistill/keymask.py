"""Key-side (attention-pattern) intervention on single heads (rebuttal S2-A).

`HeadTap` (mistill.intervene) rewrites what a head WRITES (its output entering o_proj). This module
changes what a head READS: for chosen (layer, head) pairs it removes chosen key positions from that
head's softmax -- the head attends over the remaining keys, renormalized -- and leaves every other
head of the layer, and every other layer, on the model's own computation.

Mechanism: the model's "sdpa" attention function is fronted by a wrapper (installed on the
`ALL_ATTENTION_FUNCTIONS` instance the modeling code reads, so the config is never touched). While
a `KeyMask.masking(spec)` context is active and the layer being run is in `spec`, the wrapper
builds an additive float mask of shape (batch, n_heads, q_len, k_len) -- zero, plus the incoming
mask if any -- writes the dtype minimum at (head, key positions) and calls the original SDPA with
it. With q_len = 1 (a decision step against a cache) the incoming mask is None and SDPA runs
non-causal, so the only change is the removed keys. Outside the context, and for layers not in
`spec`, the wrapper is a pass-through.

Checks (scripts/key_intervene.py --selftest): an empty spec reproduces the clean margin exactly;
under a non-empty spec the other heads of the masked layer are bit-identical at the step and the
masked head's output changes.

DT-003 A1 (additive; defaults leave every existing call byte-identical): `masking(spec, q_from=p)`
removes the keys only for query rows at absolute positions >= p (the generated steps of a run whose
prompt ends at p), so a one-shot forward over prompt + generation reproduces a cached decode that
masks at every q_len = 1 step (tests/test_ef_intervene.py). When the model hands the wrapper no mask
at q_len > 1 (a one-shot or chunked prefill under an active spec), the built mask now carries the
causal structure that SDPA would otherwise have applied through `is_causal` -- before, that path was
never taken (every caller masked at q_len = 1 only).
"""
from __future__ import annotations

from contextlib import contextmanager

import os
import torch
import torch.nn.functional as F

_ACTIVE = None          # the KeyMask whose spec is in force, or None


class KeyMask:
    def __init__(self, model):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.model = model
        self.n_heads = model.config.num_attention_heads
        self.registry = ALL_ATTENTION_FUNCTIONS
        self.spec = {}
        self.q_from = None      # mask only query rows at absolute positions >= q_from (None = every row)
        self.calls = 0          # wrapper calls that applied a mask (selftest: proves the path is live)
        self._orig = None
        # decode-step fast path (opt-in): the removal as a (b, Hkv, g, k) mask on the UN-expanded cache -- see _fast_decode
        self.fast = os.environ.get("MISTILL_KEYMASK_FAST", "0") == "1"
        self.fast_calls = 0
        self._fast_masks = {}   # layer -> (b, Hkv, g, kmax) additive mask built once per masking() context and sliced per step

    def attach(self):
        impl = getattr(self.model.config, "_attn_implementation", "sdpa")
        if impl != "sdpa":
            raise RuntimeError(f"KeyMask fronts the sdpa attention function; the model runs {impl!r}")
        if self._orig is not None:
            return
        self._orig = self.registry["sdpa"]
        orig = self._orig

        def wrapper(module, query, key, value, attention_mask, **kw):
            km = _ACTIVE
            li = getattr(module, "layer_idx", None)
            if km is None or li not in km.spec:
                return orig(module, query, key, value, attention_mask, **kw)
            b, H, q, _ = query.shape
            k = key.shape[2]
            neg = torch.finfo(query.dtype).min
            q0 = k - q                                  # absolute position of query row 0
            if km.q_from is not None:
                r0 = max(int(km.q_from) - q0, 0)
                if r0 >= q:                             # no query row at or after q_from: untouched
                    return orig(module, query, key, value, attention_mask, **kw)
            else:
                r0 = 0
            Hkv = key.shape[1]
            if km.fast and attention_mask is None and q == 1 and Hkv < H and H % Hkv == 0 and kw.get("position_bias") is None:
                return km._fast_decode(module, query, key, value, li, neg, kw)
            if attention_mask is None:
                m = torch.zeros(b, H, q, k, dtype=query.dtype, device=query.device)
                if q > 1 and getattr(module, "is_causal", True):
                    # SDPA would have run with is_causal=True; an explicit mask switches that off, so the
                    # causal structure has to be in the mask (key j visible to query row i iff j <= q0 + i)
                    causal = torch.ones(q, k, dtype=torch.bool, device=query.device).tril(diagonal=q0)
                    m = m.masked_fill(~causal, neg)
            elif attention_mask.dtype == torch.bool:
                m = torch.zeros(b, H, q, k, dtype=query.dtype, device=query.device)
                m = m.masked_fill(~attention_mask[..., :k].expand(b, H, q, k), neg)
            else:
                m = attention_mask[..., :k].to(query.dtype).expand(b, H, q, k).clone()
            for h, pos in km.spec[li]:
                pos = pos[pos < k]                      # a chunked prefill has not cached the later keys yet
                if len(pos):
                    m[:, h, r0:, pos.to(query.device)] = neg
            km.calls += 1
            return orig(module, query, key, value, m, **kw)

        self.registry["sdpa"] = wrapper

    def _fast_decode(self, module, query, key, value, li, neg, kw):
        """Decode step (q = 1) under a key removal WITHOUT expanding K / V to every query head. The general path hands SDPA a
        (b, H, 1, k) additive mask, and with a mask present transformers materialises repeat_kv (five copies of the 30k-token
        cache per layer per step on Qwen3-4B / 14B): masked steps ran at 8.5 vs 21.5 clean steps/s on an H100 (2026-10-17).
        Here the g query heads of each KV group are folded into the query axis -- query (b, H, 1, d) -> (b, Hkv, g, d), mask
        (b, Hkv, g, k) with -inf on the removed keys of each head -- and SDPA runs on the un-expanded cache. Same attention
        (an additive -inf mask on the same keys); only the kernel differs. Opt-in via MISTILL_KEYMASK_FAST=1 or .fast = True."""
        b, H, q, d = query.shape
        Hkv = key.shape[1]; g = H // Hkv; k = key.shape[2]
        mf = self._fast_masks.get(li)
        if mf is None or mf.shape[0] != b or mf.shape[-1] < k or mf.dtype != query.dtype or mf.device != query.device:
            # built once per (layer, context) with headroom for the generation, then sliced to the live key length each step; the
            # removed positions all lie inside the prompt, so a slice [..., :k] is exactly the per-step mask
            kmax = max(k + 16384, (mf.shape[-1] if mf is not None else 0))
            mf = torch.zeros(b, Hkv, g, kmax, dtype=query.dtype, device=query.device)
            for h, pos in self.spec[li]:
                if len(pos):
                    mf[:, h // g, h % g, pos.to(query.device)] = neg
            self._fast_masks[li] = mf
        m = mf[..., :k]
        qf = query.reshape(b, Hkv, g, d)            # rows of each KV group = its g query heads (repeat_kv order: head h -> group h // g)
        out = F.scaled_dot_product_attention(qf, key, value, attn_mask=m, dropout_p=0.0, scale=kw.get("scaling"), is_causal=False)
        out = out.reshape(b, H, 1, d).transpose(1, 2).contiguous()
        self.calls += 1; self.fast_calls += 1
        return out, None

    def detach(self):
        if self._orig is not None:
            self.registry["sdpa"] = self._orig
            self._orig = None

    @contextmanager
    def masking(self, spec, q_from=None):
        """spec: {layer: [(head, key_positions), ...]} -- key positions are absolute indices into the
        key axis (the cache), i.e. token positions of the full sequence. q_from (optional): apply the
        removal only to query rows at absolute positions >= q_from (default: every query row, as before)."""
        global _ACTIVE
        self.spec = {int(l): [(int(h), torch.as_tensor(sorted(set(int(x) for x in p)), dtype=torch.long))
                              for h, p in entries] for l, entries in spec.items()}
        self.q_from = None if q_from is None else int(q_from)
        prev, _ACTIVE = _ACTIVE, self
        try:
            yield self
        finally:
            _ACTIVE = prev
            self.spec = {}
            self.q_from = None
            self._fast_masks = {}
