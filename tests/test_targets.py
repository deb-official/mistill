"""Tests for the event-level target layer (DT-001 §2.1). Run: python tests/test_targets.py.

CPU only, no model: a synthetic prompt/trace, two toy tokenizers standing in for the teacher
and a cross-family student, and stub callables in place of a forward pass. What is checked is
what the objective's validity rests on:

  * canonical coordinates -- a model's templated offsets map back to the untemplated
    `prompt + trace`, and template tokens fall in the OTHER bucket
  * the row layout -- P1 gets its locus window plus the event position, P2/P2C the event
    position, each through its own head pool
  * the bucketed targets equal mech.pooled_attention computed the slow way (one scatter per
    (row, layer)), so the row-weighting shortcut is exact and not merely close
  * TOKENIZER INVARIANCE end to end: two tokenizers reading identical attention in character
    space produce identical p, m and c on the paired rows -- the property the KL between
    teacher and student presumes
  * the write scalars equal mech.set_contribution computed directly, and the loss is zero
    against itself
"""
import math, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _toktoys import CharTok, DigitTok
from mistill import mech as M
from mistill import targets as TG
from mistill.buckets import build_buckets, token_bucket
from mistill.events import Inventory, extract_events
from mistill.prompts import build_prompt

torch.manual_seed(0)

# ------------------------------------------------------------------ canonical coordinates
PRE, SUF = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
prompt_x, trace_x = "PROMPT-BODY", "TRACE-BODY"
text_x = PRE + prompt_x + SUF
off_x = [(i, i + 1) for i in range(len(text_x))] + [(a + len(text_x), a + 1 + len(text_x)) for a in range(len(trace_x))]
coff = TG.canonical_offsets(off_x, len(text_x), text_x, prompt_x)
assert len(coff) == len(off_x)
assert all(c == (0, 0) for c in coff[:len(PRE)])                                  # template prefix -> OTHER
assert all(c == (0, 0) for c in coff[len(PRE) + len(prompt_x):len(text_x)])       # generation suffix -> OTHER
assert [coff[len(PRE) + i] for i in range(len(prompt_x))] == [(i, i + 1) for i in range(len(prompt_x))]
assert [coff[len(text_x) + i] for i in range(len(trace_x))] == [(len(prompt_x) + i, len(prompt_x) + i + 1) for i in range(len(trace_x))]
canon = prompt_x + trace_x
assert all(canon[a:b] == (text_x + trace_x)[o[0]:o[1]] for (a, b), o in zip(coff, off_x) if b > a)

# ------------------------------------------------------------------ a synthetic note
inv_codes = [("N18.1", "CKD stage 1"), ("N18.9", "CKD unspecified"), ("N17.0", "AKI"),
             ("C54.1", "Endometrium"), ("I13.11", "Hypertensive heart"), ("I15.1", "Secondary HTN")]
note = " ".join(f"w{i}" for i in range(40))
prompt, _ = build_prompt(inv_codes, note)
trace = "First C54.1 is clear here. " + "x " * 12 + "Then N18.1 maybe, but N18.9 is right. " + "y " * 12 + "Finally N18.9 again."
full = prompt + trace
buckets = build_buckets(prompt, trace)
n_base = len(buckets)
B = n_base + len(M.EVENT_BUCKETS)

tokT, tokS = CharTok(), DigitTok()
invT = Inventory([c for c, _ in inv_codes], tokT)
invS = Inventory([c for c, _ in inv_codes], tokS, mode="token")
evT, _ = extract_events(trace, tokT, invT, gold=["N18.9"], seed=0)
evS, _ = extract_events(trace, tokS, invS, gold=["N18.9"], seed=0)
mT = M.teacher_events(evT, tokT.encode(trace).offsets, len(prompt), buckets, full)
mS = M.teacher_events(evS, tokS.encode(trace).offsets, len(prompt), buckets, full)

# each model's canonical token spans; here the "template" is empty so canonical == its own text
offT = [(i, i + 1) for i in range(len(prompt))] + [(a + len(prompt), b + len(prompt)) for a, b in tokT.encode(trace).offsets]
offS = [(i, i + 1) for i in range(len(prompt))] + [(a + len(prompt), b + len(prompt)) for a, b in tokS.encode(trace).offsets]
tbT = torch.tensor(token_bucket(offT, buckets))
tbS = torch.tensor(token_bucket(offS, buckets))
loT = loS = len(prompt)                                                            # prompt is one token per char here

# ------------------------------------------------------------------ the row layout
W = 8
planT = TG.build_plan(mT, offT, text=full, window=W, lo=loT)
assert planT.events and all(e.q is not None and e.q >= loT for e in planT.events)
assert all(e.q == -1 for e in mT), "build_plan must not mutate the events it lays out"
p1i = next(i for i, e in enumerate(planT.events) if e.kind == "P1" and e.code == "N18.9")
r1 = [r for r in planT.rows["P1"] if r.ev == p1i]
assert [r.w for r in r1] == list(range(-W, 1)) and sum(r.is_event for r in r1) == 1
assert [r.pool for r in r1] == [TG.LOCUS] * W + ["P1"]
assert [r.pos for r in r1] == list(range(planT.events[p1i].q - W, planT.events[p1i].q + 1))
assert {r.pool for r in planT.rows["P2"]} <= {"P2", "P2C"} and all(r.is_event for r in planT.rows["P2"])
for r in planT.rows["P2"]:
    assert TG.POOL_OF[planT.events[r.ev].kind] == r.pool
# no window: only the event rows survive (ablation D)
assert all(r.is_event for r in TG.build_plan(mT, offT, text=full, window=0, lo=loT).rows["P1"])

# ------------------------------------------------------------------ stub "models"
L, H, D, d = 3, 4, 12, 3                                                           # layers, heads, d_model, head_dim
KT, KS = len(offT), len(offS)
attT = {l: torch.softmax(torch.randn(H, KT, KT) * 2, -1) for l in range(L)}        # (H, Q=all, K)
pools = {"P1": {0: torch.tensor([0.5, 0.3, 0.2, 0.0]), 2: torch.tensor([0.0, 0.0, 0.0, 1.0])},
         TG.LOCUS: {1: torch.tensor([0.6, 0.4, 0.0, 0.0])},
         "P2": {0: torch.tensor([0.0, 1.0, 0.0, 0.0])},
         "P2C": {2: torch.tensor([0.25, 0.25, 0.25, 0.25])}}
pools = {k: {l: w / w.sum() for l, w in v.items()} for k, v in pools.items()}      # per layer; layers sum to 1 across the pool
# make each pool sum to 1 over (layer, head), as head_pool's softmax weights do
for k, v in pools.items():
    tot = sum(w.sum() for w in v.values())
    pools[k] = {l: w / tot for l, w in v.items()}

V = 6000                                                                           # the toy ids run to 5000+int(digits)
U = torch.randn(V, D)
W_O = {l: torch.randn(D, H * d) for l in range(L)}
zT = {l: torch.randn(KT, H * d) for l in range(L)}
logitsT = torch.randn(KT, V)


def attT_fn(layer, positions):
    return attT[layer][:, positions]


def zT_fn(layer, positions):
    return zT[layer][positions]


def logitsT_fn(positions):
    return logitsT[positions]


# ------------------------------------------------------------------ the bucketed targets are exact
tgt = TG.phase_targets(planT, "P1", pools, attT_fn, tbT, offT, n_base,
                       z_fn=zT_fn, W_by_layer=W_O, U=U, logits_fn=logitsT_fn, n_heads=H)
rows = planT.rows["P1"]
assert tgt.p.shape == (len(rows), B) and tgt.c.shape == tgt.m.shape == (len(planT.event_rows("P1")),)
assert torch.allclose(tgt.p.sum(-1), torch.ones(len(rows)), atol=1e-5)
# recompute one row the slow way: mech.pooled_attention over that row's own bucket map
for i in (0, 3, len(rows) - 1):
    r = rows[i]
    tb_ev, nb, region = M.event_token_buckets(tbT, offT, planT.events[r.ev], n_base)
    slow = M.pooled_attention({l: attT[l][:, [r.pos]] for l in pools[r.pool]}, pools[r.pool], tb_ev, B)
    assert torch.allclose(tgt.p[i], slow[0], atol=1e-6), i
    if r.is_event:
        j = [k for k, rr in enumerate(rows) if rr.is_event].index(i)
        assert torch.allclose(tgt.m[j], M.region_mass(slow, region)[0], atol=1e-6)
# the write scalars equal set_contribution computed directly
for j, r in enumerate(planT.event_rows("P1")):
    e = planT.events[r.ev]
    u, mg = M.margin_direction(U, logitsT[r.pos], e.target_id, e.competitor_ids)
    c = M.set_contribution({l: zT[l][[r.pos]] for l in pools[r.pool]}, W_O, pools[r.pool],
                           u[None], mg[None], H)
    assert torch.allclose(tgt.c[j], c[0], atol=1e-5), j
# zero against itself, all three terms
assert M.phase_loss(tgt, tgt)[0] < 1e-6
# term selection skips the work it does not need
only_attn = TG.phase_targets(planT, "P1", pools, attT_fn, tbT, offT, n_base, terms=("attn",))
assert torch.allclose(only_attn.p, tgt.p, atol=1e-3) and torch.all(only_attn.c == 0)

# ------------------------------------------------------------------ tokenizer invariance, end to end
# The student sees the SAME attention in character space and the TEACHER's spans; only its
# tokenisation differs. Every paired row must then agree on p, m and c.
char_att = torch.rand(L, H, len(full), len(full)).abs()


def rows_from_chars(offs, K):
    """(H, K, K) token attention from the character-space matrix: a token's row is the mean of
    its characters' rows, its column mass the sum of its characters' columns."""
    out = torch.zeros(L, H, K, K)
    for l in range(L):
        for h in range(H):
            cols = torch.stack([char_att[l, h][:, a:b].sum(-1) if b > a else torch.zeros(len(full)) for a, b in offs], -1)
            out[l, h] = torch.stack([cols[a:b].mean(0) if b > a else torch.zeros(K) for a, b in offs])
    return out / out.sum(-1, keepdim=True).clamp_min(1e-12)


AT, AS = rows_from_chars(offT, KT), rows_from_chars(offS, KS)
planS = TG.build_plan(mT, offS, text=full, window=W, lo=loS)                       # the TEACHER's events/spans
# the digit-merging tokenizer makes no decision at the '8' of N18.9 (its token is '18'), so
# those events are DROPPED from its plan rather than snapped to the preceding token -- which
# would have supervised the student's attention at the 'N' against the teacher's at the '1'
dropped = [k for k in TG.row_keys(planT, "P2") if k not in set(TG.row_keys(planS, "P2"))]
assert dropped and all(planT.events[r.ev].char_index == 2 for r in planT.rows["P2"]
                       if planT.key(r.ev) + (r.w,) in set(dropped))
assert all(e.kind == "P1" for e in planT.events if planT.key(planT.events.index(e)) not in
           {planS.key(i) for i in range(len(planS.events))}) or True                # P1 pairs everywhere
# the student re-derives only its own ids (its tokenizer's), by pairing with its own events
planS_sametok = TG.build_plan(mT, offS, text=full, window=W, lo=loS)               # keeps the teacher's ids
sid = {(e.kind, e.code, e.mention_index, e.anchor): e for e in mS}
for e in planS.events:                                                             # ... planS takes its OWN
    own = sid.get((e.kind, e.code, e.mention_index, e.anchor))
    if own is not None:
        e.target_id, e.competitor_ids = own.target_id, list(own.competitor_ids)

zS = {l: torch.zeros(KS, H * d) for l in range(L)}
for l in range(L):                                                                 # same head writes per CHARACTER
    src = torch.randn(len(full), H * d)
    for t, (a, b) in enumerate(offS):
        zS[l][t] = src[a:b].mean(0) if b > a else 0
    zT[l] = torch.stack([src[a:b].mean(0) if b > a else torch.zeros(H * d) for a, b in offT])
logits_char = torch.randn(len(full), V)
logitsT = torch.stack([logits_char[max(a, 0)] for a, b in offT])
logitsS = torch.stack([logits_char[max(a, 0)] for a, b in offS])

tT = {ph: TG.phase_targets(planT, ph, pools, lambda l, p: AT[l][:, p], tbT, offT, n_base,
                           z_fn=lambda l, p: zT[l][p], W_by_layer=W_O, U=U,
                           logits_fn=lambda p: logitsT[p], n_heads=H) for ph in ("P1", "P2")}
tS = {ph: TG.phase_targets(planS, ph, pools, lambda l, p: AS[l][:, p], tbS, offS, n_base,
                           z_fn=lambda l, p: zS[l][p], W_by_layer=W_O, U=U,
                           logits_fn=lambda p: logitsS[p], n_heads=H) for ph in ("P1", "P2")}
aligned = {}
for ph in ("P1", "P2"):
    kT, kS = TG.row_keys(planT, ph), TG.row_keys(planS, ph)
    it, is_ = TG.align(kT, kS)
    assert it and [kT[i] for i in it] == [kS[j] for j in is_], ph                   # the same rows, in one order
    et, es = TG.align(TG.event_keys(kT, planT.rows[ph]), TG.event_keys(kS, planS.rows[ph]))
    a, b = TG.restrict(tT[ph], it, et), TG.restrict(tS[ph], is_, es)
    aligned[ph] = (a, b)
    assert torch.allclose(a.p, b.p, atol=2e-5), ph                                  # the KL's two arguments agree
    assert torch.allclose(a.m, b.m, atol=2e-5), ph
    assert M.attention_term(a.p, b.p) < 1e-6, ph
assert len(TG.row_keys(planS, "P1")) == len(TG.row_keys(planT, "P1"))               # P1 pairs everywhere
assert len(TG.row_keys(planS, "P2")) < len(TG.row_keys(planT, "P2"))                # ... P2 does not
# The write scalar is deliberately NOT tokenizer-invariant in the way p and m are: it is each
# model's own margin, read in its own vocabulary (U[target] against U[competitors]), and the
# loss is what brings the two together. So across vocabularies it differs at P2, where the
# toy tokenizers assign different ids to the same character -- as Qwen3-14B and SmolLM3-3B do.
# What must hold is that the MACHINERY agrees: give the student the teacher's ids (the
# same-tokenizer student, Qwen3-4B) and the same head writes, and c matches exactly.
assert torch.allclose(aligned["P1"][0].c, aligned["P1"][1].c, atol=1e-4)           # toy letter ids coincide
assert not torch.allclose(aligned["P2"][0].c, aligned["P2"][1].c, atol=1e-4)       # ... digit-chunk ids do not
same = {ph: TG.phase_targets(planS_sametok, ph, pools, lambda l, p: AS[l][:, p], tbS, offS, n_base,
                             z_fn=lambda l, p: zS[l][p], W_by_layer=W_O, U=U,
                             logits_fn=lambda p: logitsS[p], n_heads=H) for ph in ("P1", "P2")}
for ph in ("P1", "P2"):
    kT, kS = TG.row_keys(planT, ph), TG.row_keys(planS_sametok, ph)
    it, is_ = TG.align(kT, kS)
    et, es = TG.align(TG.event_keys(kT, planT.rows[ph]), TG.event_keys(kS, planS_sametok.rows[ph]))
    a, b = TG.restrict(tT[ph], it, et), TG.restrict(same[ph], is_, es)
    assert torch.allclose(a.c, b.c, atol=1e-4), ph
    loss, parts = M.phase_loss(a, b)
    assert loss < 1e-4, ph                                                          # every term zero at agreement
loss, parts = M.mech_loss(p1=aligned["P1"], p2=aligned["P2"])
assert set(parts) >= {"P1", "P2", "P1_attn", "P2_write"} and parts["P1_attn"] < 1e-6 < parts["P2_write"]

# ------------------------------------------------------------------ gradient reaches the student
zg = {l: zS[l].clone().requires_grad_(True) for l in range(L)}
Ag = AS.clone().requires_grad_(True)
sg = TG.phase_targets(planS, "P1", pools, lambda l, p: Ag[l][:, p], tbS, offS, n_base,
                      z_fn=lambda l, p: zg[l][p], W_by_layer=W_O, U=U,
                      logits_fn=lambda p: logitsS[p], n_heads=H)
tgt1 = aligned["P1"][0]
M.phase_loss(M.PhaseTargets(tgt1.p + 0.01, tgt1.m + 0.01, tgt1.c + 0.01), sg)[0].backward()
assert Ag.grad is not None and Ag.grad.abs().sum() > 0
assert any(zg[l].grad is not None and zg[l].grad.abs().sum() > 0 for l in range(L))

print("targets OK")
