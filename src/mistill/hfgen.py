"""Free generation under HF forwards with per-row seeds (DT-003 A1, the causal half).

The behavioural half samples through vLLM; every intervened arm of the causal half, and its clean and sham
baselines, must instead run under HF forwards, where `KeyMask` (mistill.keymask) and `HeadTap` (mistill.intervene)
act. This module is that path:

    prefill(...)      the prompt into a DynamicCache, one shot or in chunks (a KeyMask with --mask-prefill needs
                      chunks: its explicit (b, H, q, k) mask at q = 30k would not fit)
    snapshot/restore  the prefix-cache pattern of prefix_edit.py: the clean prompt cache is prefilled once per
                      (case, condition) and re-used by every arm that leaves the prompt alone
    generate(...)     `model.generate` as is -- eos handling, stopping and the cache update are HF's -- with one
                      addition: a LogitsProcessor that applies HF's own warpers (temperature -> top-k -> top-p, the
                      classes and order of GenerationMixin._get_logits_processor) and then draws each row's token
                      with that ROW's torch.Generator, so the sampling key (case, sample index) is honoured per row
                      inside one batch; HF's multinomial then sees a one-hot distribution. generate itself is given
                      neutral warper settings (temperature 1, top_k 0, top_p 1) so nothing is applied twice --
                      transformers 5 merges custom processors BEFORE its warpers, which is why the warpers live in
                      the sampler (tests/test_ef_intervene.py checks token-for-token equality with decode_loop).
    decode_loop(...)  the same decode written out step by step with model forwards; the tests compare the two and
                      use the loop for the cached-vs-non-cached checks.

Nothing here touches the model or the attention interface; the intervention contexts wrap the calls.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache
from transformers.generation.logits_process import (LogitsProcessor, LogitsProcessorList, TemperatureLogitsWarper,
                                                    TopKLogitsWarper, TopPLogitsWarper)


# ------------------------------------------------------------------ cache plumbing
def prefill(model, ids, chunk=0, cache=None):
    """Run `ids` (n, T) into a (fresh) DynamicCache in one shot (chunk = 0) or in chunks of `chunk` tokens.
    Returns (cache, logits at the last position (n, V) float32)."""
    cache = DynamicCache(config=model.config) if cache is None else cache
    T = ids.shape[1]
    step = T if not chunk else int(chunk)
    last = None
    with torch.no_grad():
        for a in range(0, T, step):
            out = model(input_ids=ids[:, a:a + step], past_key_values=cache, use_cache=True, logits_to_keep=1)
            last = out.logits[:, -1, :].float()
    return cache, last


def snapshot(cache):
    return [(lay.keys, lay.values) for lay in cache.layers]


def restore(cache, snap):
    """Reset the cache to a snapshot. The update path concatenates into NEW tensors, so the snapshot's tensors
    are never written to (prefix_edit.py / knockin_bins.py rely on the same fact)."""
    for lay, (k, v) in zip(cache.layers, snap):
        lay.keys, lay.values = k, v


# ------------------------------------------------------------------ sampling
def warpers(temperature, top_k, top_p):
    """HF's default warper stack for do_sample=True, in HF's order (GenerationMixin._get_logits_processor)."""
    ws = []
    if temperature is not None and temperature != 1.0:
        ws.append(TemperatureLogitsWarper(float(temperature)))
    if top_k:
        ws.append(TopKLogitsWarper(top_k=int(top_k), min_tokens_to_keep=1))
    if top_p is not None and top_p < 1.0:
        ws.append(TopPLogitsWarper(top_p=float(top_p), min_tokens_to_keep=1))
    return ws


def row_generators(seeds, device):
    gens = []
    for s in seeds:
        g = torch.Generator(device=device)
        g.manual_seed(int(s))
        gens.append(g)
    return gens


def sample_rows(scores, gens):
    """scores (n, V), already warped: one multinomial draw per row with that row's generator. Returns (n,) long."""
    probs = torch.softmax(scores, dim=-1)
    out = torch.empty(scores.shape[0], dtype=torch.long, device=scores.device)
    for i, g in enumerate(gens):
        out[i] = torch.multinomial(probs[i], 1, generator=g)[0]
    return out


class RowSeededSampler(LogitsProcessor):
    """Warps the scores with `warps` (HF's warpers, HF's order), draws row i's token with generator i, and returns
    scores that are -inf everywhere except that token, so `generate`'s own multinomial reproduces the draw. Rows that
    HF has already finished still receive a draw (it is discarded by generate), which keeps row streams independent
    of the other rows' stopping times."""

    def __init__(self, gens, warps):
        self.gens = gens
        self.warps = list(warps)
        self.steps = 0

    def __call__(self, input_ids, scores):
        s = scores.float()
        for w in self.warps:
            s = w(input_ids, s)
        toks = sample_rows(s, self.gens)
        out = torch.full_like(scores, torch.finfo(scores.dtype).min)
        out[torch.arange(scores.shape[0], device=scores.device), toks] = 0.0
        self.steps += 1
        return out


def eos_ids(model, tok=None):
    e = model.generation_config.eos_token_id
    if e is None and tok is not None:
        e = tok.eos_token_id
    return sorted({int(x) for x in (e if isinstance(e, (list, tuple)) else [e])})


def split_new(seq_new, eos, pad_id):
    """(tokens before the first eos, n_generated incl. the eos, finish) for one row's generated tail."""
    toks = seq_new.tolist()
    for j, t in enumerate(toks):
        if t in eos:
            return toks[:j], j + 1, "stop"
    # no eos: every position was sampled (HF pads only after an eos)
    return [t for t in toks if t != pad_id] if pad_id in eos else toks, len(toks), "length"


def generate(model, prompt_ids, seeds, max_new_tokens, temperature=0.6, top_k=20, top_p=0.95, cache=None,
             greedy=False, eos=None, pad_id=None):
    """Sample len(seeds) rows from ONE prompt (1, T) under `model.generate`. With `cache` (a DynamicCache holding
    prompt_ids[:, :-1] for len(seeds) rows -- see prefill/restore) generate feeds only the last prompt token.
    Returns [(token_ids_before_eos, n_generated_incl_eos, finish)] per row, in seed order."""
    n = len(seeds)
    device = prompt_ids.device
    eos = eos_ids(model) if eos is None else sorted(set(int(x) for x in eos))
    pad_id = (model.generation_config.pad_token_id if pad_id is None else pad_id)
    if pad_id is None:
        pad_id = eos[0]
    ids = prompt_ids.expand(n, -1)
    kw = dict(max_new_tokens=int(max_new_tokens), eos_token_id=eos, pad_token_id=int(pad_id), repetition_penalty=1.0,
              attention_mask=torch.ones_like(ids), return_dict_in_generate=True, output_scores=False, use_cache=True)
    if greedy:
        kw.update(do_sample=False, temperature=None, top_k=None, top_p=None)
    else:
        gens = row_generators(seeds, device)
        kw.update(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,          # neutral: the sampler warps
                  logits_processor=LogitsProcessorList([RowSeededSampler(gens, warpers(temperature, top_k, top_p))]))
    if cache is not None:
        kw["past_key_values"] = cache
    with torch.no_grad():
        out = model.generate(ids, **kw)
    T = ids.shape[1]
    return [split_new(out.sequences[i, T:], set(eos), pad_id) for i in range(n)]


def decode_loop(model, cache, last_logits, seeds, max_new_tokens, temperature=0.6, top_k=20, top_p=0.95,
                greedy=False, eos=None, pad_id=None, return_logits=False):
    """The reference decode: from a cache holding the whole prompt for n rows and the logits at its last
    position, sample step by step with model forwards. Same warpers, same per-row draws as `generate`.
    Returns [(tokens_before_eos, n_generated_incl_eos, finish)] and, with return_logits, the (steps, n, V)
    float32 logits consumed at each step."""
    n = last_logits.shape[0]
    device = last_logits.device
    eos = set(eos_ids(model) if eos is None else eos)
    pad_id = int(next(iter(eos)) if pad_id is None else pad_id)
    ws = warpers(temperature, top_k, top_p)
    gens = row_generators(seeds, device)
    done = [False] * n
    toks = [[] for _ in range(n)]
    n_gen = [0] * n
    finish = [None] * n
    logits, kept = last_logits, []
    with torch.no_grad():
        for t in range(int(max_new_tokens)):
            if return_logits:
                kept.append(logits.clone())
            if greedy:
                nxt = logits.argmax(-1)
            else:
                s = logits
                for w in ws:
                    s = w(None, s)
                nxt = sample_rows(s, gens)
            feed = nxt.clone()
            for i in range(n):
                if done[i]:
                    feed[i] = pad_id
                    continue
                n_gen[i] += 1
                tk = int(nxt[i])
                if tk in eos:
                    done[i] = True
                    finish[i] = "stop"
                else:
                    toks[i].append(tk)
            if all(done) or t == int(max_new_tokens) - 1:
                break
            logits = model(input_ids=feed[:, None], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :].float()
    for i in range(n):
        if finish[i] is None:
            finish[i] = "length"
    res = [(toks[i], n_gen[i], finish[i]) for i in range(n)]
    return (res, kept) if return_logits else res
