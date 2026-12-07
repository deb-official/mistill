"""Tests for the MISTILL phase terms (DT-001 §2.1). Run: python tests/test_mech.py (needs torch).

Checks the identities PLAN/DT-001-MISTILL.md §1 pre-registers: zero when student == teacher;
the attention term reduces to feature-KD's when the pool is uniform over one layer; the write
term is invariant to a common rescaling of the residual and the margin; the margin direction
is the margin's gradient; per-event buckets and event pairing are tokenizer-invariant on a
synthetic pair of tokenizers (one per character vs. one that merges digit runs).
"""
import math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mistill import mech as M
from mistill.buckets import build_buckets, token_bucket
from mistill.events import Inventory, extract_events
from mistill.losses import attention_bucket_kl
from mistill.prompts import build_prompt
from _toktoys import CharTok, DigitTok

torch.manual_seed(0)

# ------------------------------------------------------------------ head pools
sets = {"P1": {"ranking_contrast": ["L2H1", "L0H3", "L2H0", "L1H1"], "I_contrast": {"L2H1": 1.0, "L0H3": 0.8, "L2H0": 0.5, "L1H1": 0.1},
               "weights": {"3": {"tau": 0.2, "w": {"L2H1": 0.6, "L0H3": 0.3, "L2H0": 0.1}}}}}
w = M.head_pool(sets, "P1", k=3)
assert w == {"L2H1": 0.6, "L0H3": 0.3, "L2H0": 0.1}                                  # stored weights used as they are
w2 = M.head_pool(sets, "P1", k=3, tau_scale=100.0)                                 # a huge tau flattens the pool
assert set(w2) == set(w) and max(w2.values()) - min(w2.values()) < 0.02 and abs(sum(w2.values()) - 1) < 1e-9
w4 = M.head_pool(sets, "P1", k=4)                                                   # no stored k=4: recomputed from I with the std rule
assert set(w4) == {"L2H1", "L0H3", "L2H0", "L1H1"} and w4["L2H1"] > w4["L1H1"] and abs(sum(w4.values()) - 1) < 1e-9
# the real artifacts write I_contrast as a FLAT list indexed by l*n_heads+h, while
# ranking_contrast is its descending argsort -- reading it as ranking-aligned would silently
# hand the top heads other heads' (near-zero) importances and flatten the pool
# in file order the importances belong to other heads entirely; only their sorted order lines
# up with the ranking, which is what importances() uses
flat = {"ranking_contrast": ["L2H1", "L0H3", "L2H0", "L1H1"], "I_contrast": [0.8, 0.5, 1.0, 0.1]}
order, I = M.importances(flat)
assert I == {"L2H1": 1.0, "L0H3": 0.8, "L2H0": 0.5, "L1H1": 0.1} and order == flat["ranking_contrast"]
wf = M.head_pool({"P1": flat}, "P1", k=4)
assert wf["L2H1"] > wf["L0H3"] > wf["L2H0"] > wf["L1H1"]                            # the ranking's own order, not the list's
assert M.importances({"ranking_contrast": ["L0H0"], "I_contrast": {"L0H0": 2.0}})[1] == {"L0H0": 2.0}
try:
    M.importances({"ranking_contrast": ["L0H0", "L0H1"], "I_contrast": [1.0]}); raise AssertionError("length not checked")
except ValueError:
    pass
pt = M.pool_tensors(w, n_layers=3, n_heads=4)
assert set(pt) == {0, 2} and pt[2][1] == 0.6 and pt[2][0] == 0.1 and pt[0][3] == 0.3 and pt[0].sum() == 0.3
try:
    M.pool_tensors({"L5H0": 1.0}, 3, 4); raise AssertionError("layer bound not checked")
except ValueError:
    pass

# ------------------------------------------------------------------ attention term
H, Q, K, B = 4, 5, 12, 6
tb = torch.tensor([0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 1])
att = torch.softmax(torch.randn(H, Q, K) * 2, -1)
uni = {0: torch.full((H,), 1.0 / H)}
p = M.pooled_attention({0: att}, uni, tb, B)
assert p.shape == (Q, B) and torch.allclose(p.sum(-1), torch.ones(Q), atol=1e-6)
att2 = torch.softmax(torch.randn(H, Q, K) * 2, -1)
p2 = M.pooled_attention({0: att2}, uni, tb, B)
# uniform pool over one layer == feature-KD's head-averaged bucket KL
assert torch.allclose(M.attention_term(p, p2), attention_bucket_kl(att, att2, tb, tb, B), atol=1e-6)
assert M.attention_term(p, p) < 1e-6                                                # zero at equality
# a pool concentrated on one head reads that head only
one = {0: torch.tensor([0.0, 0.0, 1.0, 0.0])}
assert torch.allclose(M.pooled_attention({0: att}, one, tb, B), M.pool_attention(att, tb, B)[2], atol=1e-6)
# two layers pooled together
two = {0: torch.tensor([0.5, 0.0, 0.0, 0.0]), 1: torch.tensor([0.0, 0.5, 0.0, 0.0])}
p12 = M.pooled_attention({0: att, 1: att2}, two, tb, B)
assert torch.allclose(p12, 0.5 * M.pool_attention(att, tb, B)[0] + 0.5 * M.pool_attention(att2, tb, B)[1], atol=1e-6)
# region mass
assert torch.allclose(M.region_mass(p, [2, 3]), p[:, 2] + p[:, 3]) and torch.all(M.region_mass(p, []) == 0)
# gradient reaches the student's rows
att_g = att2.clone().requires_grad_(True)
M.attention_term(p, M.pooled_attention({0: att_g}, uni, tb, B)).backward()
assert att_g.grad is not None and att_g.grad.abs().sum() > 0

# ------------------------------------------------------------------ write term
V, D, nh, d = 30, 16, 4, 4
U = torch.randn(V, D)
r = torch.randn(D, requires_grad=True)                                              # a final residual
logits = U @ r
t, comp = 3, [7, 11, 19]
u, margin = M.margin_direction(U, logits, t, comp)
assert math.isclose(margin.item(), (logits[t] - torch.logsumexp(logits[comp], 0)).item(), rel_tol=1e-5)
(logits[t] - torch.logsumexp(logits[comp], 0)).backward()
assert torch.allclose(r.grad, u, atol=1e-5)                                         # u is the margin's gradient
u0, m0 = M.margin_direction(U, logits, t, [])
assert torch.allclose(u0, U[t]) and m0 == logits[t]
# per-head effects sum to the full write's projection
z = torch.randn(Q, nh * d); W_O = torch.randn(D, nh * d); uq = torch.randn(Q, D)
eff = M.head_effects(z, W_O, uq, nh)
assert eff.shape == (Q, nh) and torch.allclose(eff.sum(-1), torch.einsum("qe,qe->q", z @ W_O.T, uq), atol=1e-4)
pool = {0: torch.tensor([0.5, 0.5, 0.0, 0.0])}
mg = torch.full((Q,), 3.0)
c = M.set_contribution({0: z}, {0: W_O}, pool, uq, mg, nh)
assert torch.allclose(c, 0.5 * (eff[:, 0] + eff[:, 1]) / 3.0, atol=1e-5)
# invariant to a common rescaling of the residual stream and the margin (above the floor)
c2 = M.set_contribution({0: 2.5 * z}, {0: W_O}, pool, uq, 2.5 * mg, nh)
assert torch.allclose(c, c2, atol=1e-5)
# the floor: a tiny margin does not blow the term up
c3 = M.set_contribution({0: z}, {0: W_O}, pool, uq, torch.full((Q,), 1e-3), nh)
assert torch.allclose(c3, 0.5 * (eff[:, 0] + eff[:, 1]) / M.MARGIN_FLOOR, atol=1e-5)
assert M.write_term(c, c) == 0 and math.isclose(M.write_term(c, c + 1).item(), 1.0, rel_tol=1e-5)
# the standardised write term: zero at equality, and -- the point of it -- a constant student is
# NOT a minimum (it scores the same as any other constant, while a scaled/shifted copy of the
# teacher's pattern scores zero)
cz = torch.randn(Q) * 3 + 2
assert M.write_term(cz, cz, "znote") < 1e-6
assert M.write_term(cz, 4 * cz - 7, "znote") < 1e-5                                 # pattern match, any scale/shift
const_a, const_b = M.write_term(cz, torch.full((Q,), cz.mean()), "znote"), M.write_term(cz, torch.zeros(Q), "znote")
assert math.isclose(const_a.item(), const_b.item(), rel_tol=1e-5) and const_a > 0.9   # every constant is equally bad (~1)
assert M.write_term(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 1.0]), "znote") >= 0   # < 3 events: centred only, no divide
mass = torch.rand(Q)
assert M.interaction_term(mass, c, mass, c) == 0 and M.interaction_term(mass, c, mass, 2 * c) > 0
# gradient flows to z through the contribution, not through the (detached) margin
zg = z.clone().requires_grad_(True); mgg = mg.clone().requires_grad_(True)
M.write_term(c.detach() + 1, M.set_contribution({0: zg}, {0: W_O}, pool, uq, mgg, nh)).backward()
assert zg.grad.abs().sum() > 0 and mgg.grad is None

# ------------------------------------------------------------------ assembling
tp = M.PhaseTargets(p=p, m=M.region_mass(p, [2, 3]), c=c)
sp = M.PhaseTargets(p=p2, m=M.region_mass(p2, [2, 3]), c=c2 + 0.3)
tot, parts = M.phase_loss(tp, sp)
assert set(parts) == {"attn", "write", "inter"} and math.isclose(tot.item(), sum(v.item() for v in parts.values()), rel_tol=1e-5)
assert M.phase_loss(tp, tp)[0] < 1e-6                                                # zero at equality, all three terms
# plumbed through phase_loss / mech_loss
tot_z, parts_z = M.phase_loss(tp, sp, write_norm="znote")
assert "write" in parts_z and not torch.allclose(parts_z["write"], parts["write"])
assert M.mech_loss(p1=(tp, sp), write_norm="znote")[1]["P1_write"].item() == parts_z["write"].item()
tot_a, parts_a = M.phase_loss(tp, sp, terms=("attn",))
assert set(parts_a) == {"attn"} and torch.allclose(tot_a, parts["attn"])
loss, parts = M.mech_loss(p1=(tp, sp), p2=(tp, sp), lambda_p1=1.0, lambda_p2=0.5)
assert math.isclose(loss.item(), 1.5 * tot.item(), rel_tol=1e-5) and "P1_attn" in parts and "P2" in parts
loss_p1, parts_p1 = M.mech_loss(p1=(tp, sp), p2=None)
assert math.isclose(loss_p1.item(), tot.item(), rel_tol=1e-5) and not any(k.startswith("P2") for k in parts_p1)

# ------------------------------------------------------------------ events, buckets, pairing across tokenizers
inv_codes = [("N18.1", "CKD stage 1"), ("N18.9", "CKD unspecified"), ("N17.0", "AKI"), ("C54.1", "Endometrium"), ("I13.11", "Hypertensive heart"), ("I15.1", "Secondary HTN")]
note = " ".join(f"w{i}" for i in range(40))
prompt, _ = build_prompt(inv_codes, note)
trace = "First C54.1 is clear here. " + "x " * 12 + "Then N18.1 maybe, but N18.9 is right. " + "y " * 12 + "Finally N18.9 again."
full = prompt + trace
buckets = build_buckets(prompt, trace)
n_base = len(buckets)
tokT, tokS = CharTok(), DigitTok()
invT, invS = Inventory([c for c, _ in inv_codes], tokT), Inventory([c for c, _ in inv_codes], tokS, mode="token")
evT, _ = extract_events(trace, tokT, invT, gold=["N18.9"], seed=0)
evS, _ = extract_events(trace, tokS, invS, gold=["N18.9"], seed=0)
offT_tr, offS_tr = tokT.encode(trace).offsets, tokS.encode(trace).offsets
mT = M.teacher_events(evT, offT_tr, len(prompt), buckets, full)
mS = M.teacher_events(evS, offS_tr, len(prompt), buckets, full)
assert all(e.kind in ("P1", "P2", "P2C") for e in mT) and len([e for e in mT if e.kind == "P1"]) == 3
p1 = next(e for e in mT if e.kind == "P1" and e.code == "N18.9")
assert full[p1.anchor:p1.anchor + 5] == "N18.9" and len(p1.spans["region"]) == 3       # every N line is the region
p2c = next(e for e in mT if e.kind == "P2C" and e.code == "N18.9" and e.spans["S"])   # the repeat mention: S = earlier N18.9
assert full[p2c.spans["self_line"][0][0]:].startswith("N18.9") and full[p2c.spans["prefix"][0][0]:p2c.spans["prefix"][0][1]] == "N18."
assert "".join(full[a:b] for a, b in p2c.spans["S"]).strip() == "N18.9" and "".join(full[a:b] for a, b in p2c.spans["N"]).strip() == "N18.1"
assert full[p2c.anchor] == "9" and sorted(p2c.spans["region"]) == sorted(p2c.spans["self_line"] + p2c.spans["S"] + p2c.spans["prefix"])
# pairing: every P1 pairs; P2/P2C pair only where the digit-merging tokenizer also decides at that character
pairs = M.pair_events(mT, mS)
assert len([1 for a, _ in pairs if a.kind == "P1"]) == 3
assert all(a.anchor == b.anchor and a.kind == b.kind and a.code == b.code for a, b in pairs)
# chunk-level: the '8'-vs-'7' decision moves to the '18'-vs-'17' chunk (char 1 instead of 2) and is not paired
assert {e.char_index for e in mS if e.kind == "P2" and e.code == "N18.9"} == {1, 4} and {e.char_index for e in mT if e.kind == "P2" and e.code == "N18.9"} == {2, 4}
assert not any(a.kind == "P2" and a.char_index == 2 for a, _ in pairs) and len(pairs) == 3 + 4
assert len(pairs) == len({(a.kind, a.code, a.mention_index, a.anchor) for a, _ in pairs})
# a P2C pair exists at the '.9' vs '.1' divergence for both tokenizers (single-digit chunk after the dot)
assert any(a.kind == "P2C" and a.code == "N18.9" for a, _ in pairs)
# per-event buckets: identical character-level attention gives identical pooled distributions across tokenizers
offT = [(i, i + 1) for i in range(len(prompt))] + [(a + len(prompt), b + len(prompt)) for a, b in offT_tr]
offS = [(i, i + 1) for i in range(len(prompt))] + [(a + len(prompt), b + len(prompt)) for a, b in offS_tr]
tbT0, tbS0 = token_bucket(offT, buckets), token_bucket(offS, buckets)
tbT, nbT, regT = M.event_token_buckets(tbT0, offT, p2c, n_base)
tbS, nbS, regS = M.event_token_buckets(tbS0, offS, p2c, n_base)
assert nbT == nbS == n_base + len(M.EVENT_BUCKETS) and regT == regS and len(regT) == 3
assert set(tbT[t].item() for t in range(len(offT)) if p2c.spans["S"][0][0] <= offT[t][0] < p2c.spans["S"][-1][1]) == {n_base + 2}
char_att = torch.rand(len(full)); char_att /= char_att.sum()                     # one attention row in character space
def tok_att(offs):
    return torch.stack([char_att[a:b].sum() for a, b in offs])
aT, aS = tok_att(offT)[None, None], tok_att(offS)[None, None]                       # (H=1, Q=1, K)
assert abs(aT.sum() - 1) < 1e-5 and abs(aS.sum() - 1) < 1e-5
pool1 = {0: torch.ones(1)}
pT, pS = M.pooled_attention({0: aT}, pool1, tbT, nbT), M.pooled_attention({0: aS}, pool1, tbS, nbS)
assert torch.allclose(pT, pS, atol=1e-5) and M.attention_term(pT, pS) < 1e-6
assert torch.allclose(M.region_mass(pT, regT), M.region_mass(pS, regS), atol=1e-5)
# P1 events add no buckets; their region is the letter's lines
tbP, nbP, regP = M.event_token_buckets(tbT0, offT, p1, n_base)
assert nbP == n_base and len(regP) == 3 and all(buckets[i].code.startswith("N") for i in regP)
# locating the student's q from the anchor and the locus window
qS = M.locate(offS, p1.anchor)
assert full[offS[qS][1]:p1.anchor].strip() == "" and full[offS[qS + 1][0]:offS[qS + 1][1]].strip() == "N"   # q's output token is ' N'
assert M.window_positions(qS, 8, lo=len(prompt)) == list(range(qS - 8, qS))
assert M.window_positions(3, 8, lo=0) == [0, 1, 2]
print("mech OK")
