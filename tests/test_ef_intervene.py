"""The four invariance tests pre-registered for DT-003 A1's causal half (memo A1 §1.4 "tests before use"), on a tiny
random Qwen3 with sdpa in float32 on CPU, plus the plumbing checks of the HF generation path (mistill.hfgen):

  1. single-position equality: the all-position mean-ablation (`HeadTap.ablating`, reference means from a file)
     restricted to one decode step equals the existing mean necessity patch (`HeadTap.patching(spec_for(S, 0))`
     and `Scorer.patched_margin`) at that step, bit for bit;
  2. cached decoding equals non-cached: under the ablation, under the KeyMask at the generated query steps (q_from)
     and under the KeyMask at every query step incl. the prompt (mask-prefill), a cached prefill + q_len = 1 steps
     reproduces the one-shot forward over prompt + continuation at every generated position;
  3. prefill invariance: one-shot and chunked prefill agree under each intervention (and clean), at the last prompt
     logits and after a decode step;
  4. unselected-head invariance: at the first intervened layer the other heads' o_proj inputs are bit-identical to
     clean at every position, the selected heads' equal the reference mean (ablation) or change (KeyMask), and
     every earlier layer is untouched; rows of a batch are intervened independently.
  5. plumbing: hfgen.generate (HF `generate` + the row-seeded sampler) equals the explicit decode loop token for
     token with the same seeds, equals HF greedy, is deterministic per seed, and is unchanged by prefix-cache reuse.

Run: python tests/test_ef_intervene.py   (or pytest tests/test_ef_intervene.py; needs torch, transformers)
"""
import sys, tempfile
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mistill import hfgen                                   # noqa: E402
from mistill.intervene import HeadTap, load_reference_means, save_reference_means  # noqa: E402
from mistill.keymask import KeyMask                         # noqa: E402

torch.manual_seed(0)
V, T, G = 200, 24, 6
KW = dict(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
          num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
model = Qwen3ForCausalLM(Qwen3Config(**KW, attn_implementation="sdpa")).eval()
model.generation_config.eos_token_id = V - 1
model.generation_config.pad_token_id = 0
for p in model.parameters():
    p.requires_grad_(False)
H, d = 4, 8
S = [(1, 3), (2, 0)]                     # the intervened set: two heads on two layers
L_FIRST = 1
SPEC = {1: [(3, [2, 5, 7, 11])]}         # KeyMask: layer 1 head 3 loses four absolute key positions
ids = torch.randint(1, V - 1, (1, T))
cont = torch.randint(1, V - 1, (1, G))   # a fixed continuation (teacher-forced) for the logit comparisons
full = torch.cat([ids, cont], dim=1)

tap = HeadTap(model); tap.attach()
km = KeyMask(model); km.attach()

# reference means: accumulated over two "development" sequences under capturing_mean, saved, loaded back
with torch.no_grad(), tap.capturing_mean():
    model(input_ids=torch.randint(1, V - 1, (1, 40)))
    model(input_ids=torch.randint(1, V - 1, (1, 31)))
tmp = Path(tempfile.mkdtemp()) / "ref_means.pt"
save_reference_means(tmp, tap.reference_means(), {"prompts": ["synthetic_a", "synthetic_b"], "positions": 71})
MEANS, PROV = load_reference_means(tmp)
assert PROV["positions"] == 71 and set(MEANS) == {0, 1, 2} and MEANS[1].shape == (H * d,)
tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0            # the tap's own means are NOT what ablating uses


def fwd(x, cache=None):
    with torch.no_grad():
        return model(input_ids=x, past_key_values=cache, use_cache=cache is not None).logits.float()


def steps_under(ctx_factory, prefill_ctx_factory, n_prompt, chunk=0):
    """Cached path: prefill ids[:, :n_prompt] under prefill_ctx, then feed the rest of `full` one token at a time
    under ctx; returns the (1, V) logits consumed at absolute positions n_prompt-1 .. T+G-2 (what a decode samples from)."""
    with prefill_ctx_factory():
        cache, last = hfgen.prefill(model, full[:, :n_prompt], chunk=chunk)
    out = [last]
    for p in range(n_prompt, T + G - 1):
        with ctx_factory():
            out.append(fwd(full[:, p:p + 1], cache)[:, -1])
    return torch.stack(out, 0)[:, 0]        # (T+G-n_prompt, V)


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


# ------------------------------------------------------------------ 1. single-position equality
def test_single_position_equality():
    from attribute_heads import Scorer
    cache, _ = hfgen.prefill(model, ids[:, :T - 1])
    snap = hfgen.snapshot(cache)
    with tap.ablating(S, MEANS):
        lo_a = fwd(ids[:, T - 1:T], cache)[0, -1]
    hfgen.restore(cache, snap)
    for l in tap.layers:                                   # hand the patch mode the SAME means
        tap.mean_sum[l] = MEANS[l].clone(); tap.mean_n = 1
    with tap.patching(tap.spec_for(S, 0)):
        lo_b = fwd(ids[:, T - 1:T], cache)[0, -1]
    hfgen.restore(cache, snap)
    assert torch.equal(lo_a, lo_b), float((lo_a - lo_b).abs().max())
    scorer = Scorer(model, tap)
    tgt, comps = 3, [4, 5, 6]
    m_patch = scorer.patched_margin(cache, ids, T - 1, tgt, comps, S)
    m_abl = float(Scorer.margin(lo_a, tgt, comps))
    assert abs(m_patch - m_abl) < 1e-6, (m_patch, m_abl)
    hfgen.restore(cache, snap)
    with tap.ablating(S, MEANS):
        lo_c = fwd(ids[:, T - 1:T], cache)[0, -1]
    assert not torch.allclose(lo_c, fwd(ids[:, T - 1:T], hfgen.prefill(model, ids[:, :T - 1])[0])[0, -1]), "ablation did nothing"
    tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
    print("  1 single-position equality: ablate == patch (bit-identical), == Scorer.patched_margin |dm| %.1e" % abs(m_patch - m_abl))


# ------------------------------------------------------------------ 2. cached == non-cached
def test_cached_equals_noncached():
    rows = slice(T - 1, T + G - 1)
    # (a) all-position ablation: the prompt is ablated too, so the one-shot forward and the cached path both run under it
    abl = lambda: tap.ablating(S, MEANS)
    ref = fwd(full)[0, rows]
    with abl():
        ref_a = fwd(full)[0, rows]
    got_a = steps_under(abl, abl, T)
    d_a = float((ref_a - got_a).abs().max())
    assert d_a < 1e-4, d_a
    assert float((ref_a - ref).abs().max()) > 1e-3, "ablation left the logits unchanged"
    # (b) KeyMask at the generated query steps only (q_from = T-1): clean prefill of ids[:, :T-1], masked steps from T-1
    dec = lambda: km.masking(SPEC, q_from=T - 1)
    with dec():
        ref_b = fwd(full)[0, rows]
    got_b = steps_under(dec, _null, T - 1)[1:]            # row 0 is the clean prefill's logit at T-2 (< q_from)
    d_b = float((ref_b - got_b).abs().max())
    assert d_b < 1e-4, d_b
    assert float((ref_b - ref).abs().max()) > 1e-5, "key mask left the logits unchanged"
    # the prompt rows of that one-shot forward are untouched by q_from (equal to clean)
    with dec():
        pre_b = fwd(full)[0, :T - 1]
    assert torch.allclose(pre_b, fwd(full)[0, :T - 1], atol=1e-5)
    # (c) KeyMask at EVERY query step incl. the prompt (mask-prefill): chunked masked prefill vs one-shot masked forward
    whole = lambda: km.masking(SPEC)
    with whole():
        ref_c = fwd(full)[0, rows]
    got_c = steps_under(whole, whole, T, chunk=7)
    d_c = float((ref_c - got_c).abs().max())
    assert d_c < 1e-4, d_c
    assert float((ref_c - ref_b).abs().max()) > 1e-5, "masking the prompt's own queries changed nothing"
    # (d) and the clean path itself
    got_0 = steps_under(_null, _null, T)
    assert float((ref - got_0).abs().max()) < 1e-4
    print(f"  2 cached == non-cached: ablation {d_a:.1e}, key mask q_from {d_b:.1e}, key mask prefill {d_c:.1e} (all < 1e-4)")


# ------------------------------------------------------------------ 3. prefill invariance
def test_prefill_invariance():
    out = {}
    for name, ctx in (("clean", _null), ("ablation", lambda: tap.ablating(S, MEANS)), ("keymask_prefill", lambda: km.masking(SPEC)),
                      ("keymask_qfrom", lambda: km.masking(SPEC, q_from=T - 1))):
        res = []
        for chunk in (0, 5, 7):
            with ctx():
                cache, last = hfgen.prefill(model, ids, chunk=chunk)
                nxt = fwd(cont[:, :1], cache)[0, -1]
            res.append((last[0], nxt))
        dl = max(float((res[0][0] - r[0]).abs().max()) for r in res[1:])
        dn = max(float((res[0][1] - r[1]).abs().max()) for r in res[1:])
        assert dl < 1e-4 and dn < 1e-4, (name, dl, dn)
        out[name] = (dl, dn)
    print("  3 prefill invariance (one-shot vs chunks 5 / 7): " + ", ".join(f"{k} {v[0]:.1e}/{v[1]:.1e}" for k, v in out.items()))


# ------------------------------------------------------------------ 4. unselected-head invariance
def test_unselected_head_invariance():
    grabbed = {}
    hs = [tap.mods[l].register_forward_pre_hook((lambda l: lambda m, a: grabbed.__setitem__(l, a[0].detach().clone()))(l))
          for l in tap.layers]                             # registered AFTER the tap's hooks: sees what o_proj sees
    try:
        x2 = torch.cat([full, torch.randint(1, V - 1, (1, T + G))], 0)      # two different rows
        fwd(x2); clean = dict(grabbed)
        with tap.ablating(S, MEANS):
            fwd(x2)
        abl = dict(grabbed)
        sel = torch.zeros(H * d, dtype=torch.bool); sel[3 * d:(3 + 1) * d] = True        # layer 1, head 3
        assert torch.equal(abl[0], clean[0]), "an earlier layer changed"
        assert torch.equal(abl[1][..., ~sel], clean[1][..., ~sel]), "an unselected head of the ablated layer changed"
        assert torch.allclose(abl[1][..., sel], MEANS[1][sel].expand_as(abl[1][..., sel])), "selected head != reference mean"
        sel2 = torch.zeros(H * d, dtype=torch.bool); sel2[0:d] = True                       # layer 2, head 0
        assert torch.allclose(abl[2][..., sel2], MEANS[2][sel2].expand_as(abl[2][..., sel2]))
        # rows are independent: each row alone equals its row in the batch
        with tap.ablating(S, MEANS):
            lo_batch = fwd(x2)
            lo_rows = torch.cat([fwd(x2[i:i + 1]) for i in range(2)], 0)
        assert float((lo_batch - lo_rows).abs().max()) < 1e-4
        # key mask: at the masked layer the other heads are unchanged (every position), the masked head changes
        with km.masking(SPEC):
            fwd(x2)
        msk = dict(grabbed)
        assert torch.equal(msk[0], clean[0])
        assert torch.allclose(msk[1][..., ~sel], clean[1][..., ~sel], atol=1e-6), float((msk[1][..., ~sel] - clean[1][..., ~sel]).abs().max())
        assert float((msk[1][..., sel] - clean[1][..., sel]).abs().max()) > 1e-5
        # and with q_from only the rows at/after q_from differ
        with km.masking(SPEC, q_from=T - 1):
            fwd(x2)
        mq = dict(grabbed)
        assert torch.allclose(mq[1][:, :T - 1], clean[1][:, :T - 1], atol=1e-6)
        assert float((mq[1][:, T - 1:][..., sel] - clean[1][:, T - 1:][..., sel]).abs().max()) > 1e-5
    finally:
        for h in hs:
            h.remove()
    print("  4 unselected-head invariance: earlier layer and other heads bit-identical; selected heads = reference mean; rows independent")


# ------------------------------------------------------------------ 5. the generation path
def test_generation_path():
    seeds = [11, 12, 13]
    # greedy: generate == decode loop == HF greedy
    g1 = hfgen.generate(model, ids, [0], G, greedy=True)
    cache, last = hfgen.prefill(model, ids)
    g2 = hfgen.decode_loop(model, cache, last, [0], G, greedy=True)
    with torch.no_grad():
        g3 = model.generate(ids, max_new_tokens=G, do_sample=False, temperature=None, top_k=None, top_p=None,
                            pad_token_id=0, eos_token_id=V - 1, attention_mask=torch.ones_like(ids))[0, T:].tolist()
    assert g1[0][0] == g2[0][0] == [t for t in g3 if t != V - 1][:len(g1[0][0])], (g1, g2, g3)
    # seeded sampling: generate == decode loop per row; deterministic per seed; rows differ
    s1 = hfgen.generate(model, ids, seeds, G, temperature=0.6, top_k=20, top_p=0.95)
    cache, last = hfgen.prefill(model, ids.expand(len(seeds), -1))
    s2 = hfgen.decode_loop(model, cache, last, seeds, G, temperature=0.6, top_k=20, top_p=0.95)
    assert [r[0] for r in s1] == [r[0] for r in s2], (s1, s2)
    assert [r[1:] for r in s1] == [r[1:] for r in s2]
    s3 = hfgen.generate(model, ids, seeds, G, temperature=0.6, top_k=20, top_p=0.95)
    assert s3 == s1, "not deterministic per seed"
    assert len({tuple(r[0]) for r in s1}) > 1, "rows with different seeds drew the same tokens"
    # prefix-cache reuse: a cache holding ids[:, :-1] for n rows gives the same draws
    cache, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1))
    s4 = hfgen.generate(model, ids, seeds, G, temperature=0.6, top_k=20, top_p=0.95, cache=cache)
    assert s4 == s1, (s4, s1)
    cache, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1), chunk=5)      # --prompt-cache fresh: a chunked prefill per slot
    s4c = hfgen.generate(model, ids, seeds, G, temperature=0.6, top_k=20, top_p=0.95, cache=cache)
    assert s4c == s1, (s4c, s1)
    # the same under an intervention (the production call): generate vs loop, both masked at the generated steps
    with km.masking(SPEC, q_from=T - 1):
        cache, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1))
        s5 = hfgen.generate(model, ids, seeds, G, temperature=0.6, top_k=20, top_p=0.95, cache=cache)
        cache, last = hfgen.prefill(model, ids.expand(len(seeds), -1))
        s6 = hfgen.decode_loop(model, cache, last, seeds, G, temperature=0.6, top_k=20, top_p=0.95)
    assert s5 == s6, (s5, s6)
    assert s5 != s1, "the mask changed no draw (possible but unlikely; re-check with another seed)"
    with tap.ablating(S, MEANS):
        cache, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1))
        s7 = hfgen.generate(model, ids, seeds, G, temperature=0.6, top_k=20, top_p=0.95, cache=cache)
        cache, last = hfgen.prefill(model, ids.expand(len(seeds), -1))
        s8 = hfgen.decode_loop(model, cache, last, seeds, G, temperature=0.6, top_k=20, top_p=0.95)
    assert s7 == s8
    print(f"  5 generation path: greedy generate == loop == HF; seeded rows paired generate == loop, deterministic, "
          f"prefix-cache invariant (one-shot and chunked); under mask and ablation generate == loop ({len(seeds)} rows, {G} steps)")


def test_keymask_fast_decode_path():
    """6. the decode-step fast path (K / V un-expanded, the g heads of a KV group folded into the query axis) equals the general
    masked path at every generated position (same removal, different kernel layout); the clean path is untouched."""
    km.fast = False
    slow = steps_under(lambda: km.masking(SPEC, q_from=T - 1), _null, T)
    km.fast = True; km.fast_calls = 0
    fast = steps_under(lambda: km.masking(SPEC, q_from=T - 1), _null, T)
    km.fast = False
    assert km.fast_calls > 0, "the fast path was never taken"
    d = (slow - fast).abs().max().item()
    assert d < 1e-5, f"fast decode path differs from the general path: {d}"
    clean = steps_under(_null, _null, T)
    assert (clean - slow).abs().max().item() > 1e-4, "the mask changed nothing (re-check SPEC)"
    print(f"  6 keymask fast decode path == general path (max |Δlogit| {d:.1e} over {slow.shape[0]} steps; {km.fast_calls} fast calls)")


def test_empty_mask_regime_equivalence():
    """7. (DT-004 B1, PLAN §5.6) an EMPTY key mask leaves both regimes equal to the clean path: the prefill regime's chunked
    masked prefill + generate and the decode regime's q_from path + generate reproduce the clean seeded generation token
    for token and the clean logits to 1e-4, so a case with no evidence positions is the clean arm under either regime and
    the two regimes differ only through the positions they mask."""
    seeds = [11, 12]
    with torch.no_grad():
        cache0, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1), chunk=0)
        clean = hfgen.generate(model, ids, seeds, G, 0.6, 20, 0.95, cache=cache0, eos=hfgen.eos_ids(model), pad_id=0)
        with km.masking({}):                                                            # prefill regime, empty mask
            cache1, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1), chunk=5)
            pre = hfgen.generate(model, ids, seeds, G, 0.6, 20, 0.95, cache=cache1, eos=hfgen.eos_ids(model), pad_id=0)
        cache2, _ = hfgen.prefill(model, ids[:, :-1].expand(len(seeds), -1), chunk=0)
        with km.masking({}, q_from=T - 1):                                             # decode regime, empty mask
            dec = hfgen.generate(model, ids, seeds, G, 0.6, 20, 0.95, cache=cache2, eos=hfgen.eos_ids(model), pad_id=0)
    for name, got in (("prefill", pre), ("decode", dec)):
        for (t0, n0, f0), (t1, n1, f1) in zip(clean, got):
            assert list(t0) == list(t1) and n0 == n1 and f0 == f1, f"{name} regime with an empty mask differs from clean"
    rows = slice(T - 1, T + G - 1)
    ref = fwd(full)[0, rows]
    with km.masking({}):
        d1 = float((fwd(full)[0, rows] - ref).abs().max())
    with km.masking({}, q_from=T - 1):
        d2 = float((fwd(full)[0, rows] - ref).abs().max())
    assert d1 < 1e-4 and d2 < 1e-4, (d1, d2)
    print(f"  7 empty-mask equivalence: prefill and decode regimes == clean (generations identical; max |Δlogit| {max(d1, d2):.1e})")


if __name__ == "__main__":
    test_single_position_equality()
    test_cached_equals_noncached()
    test_prefill_invariance()
    test_unselected_head_invariance()
    test_generation_path()
    test_keymask_fast_decode_path()
    test_empty_mask_regime_equivalence()
    km.detach(); tap.detach()
    print("ef_intervene OK")
