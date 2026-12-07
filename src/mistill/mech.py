"""MISTILL objective (DT-001, PLAN/DT-001-MISTILL.md §1): the phase terms L_P1 / L_P2.

Everything here is a pure function of tensors and of plain-Python event / bucket records; the
trainer decides where the tensors come from (a student under teacher forcing, stored teacher
targets). Nothing imports a model.

    L = L_CoT + lambda_P1 * L_P1 + lambda_P2 * L_P2

Each phase term is the sum of three quantities matched between teacher and student at the
SAME decision positions (the teacher's events, mapped to the student by character offset),
each read through a head pool w (softmax weights over the phase's top-k heads: w^T from
HD-002 on the teacher, w^S from HD-S on the base student -- different heads, same buckets):

  attention   KL( p^T || p^S ) where p = sum_h w_h * pool(attention row of head h) is the
              pool-weighted attention distribution over SPAN BUCKETS (mistill.buckets: one
              bucket per candidate line, note window, trace sentence, plus per-event buckets
              for the event's own line, sibling line, earlier mentions of the code (S) and of
              the near-miss (N), and the code prefix written so far). Bucket mass is a
              character-span quantity, so the two models' different tokenisations compare.
  write       c = sum_h w_h * (W_O^h z_h) . u  /  max(|margin|, floor): the pooled set's direct
              contribution to the decision margin, in units of that margin (u = the margin's
              gradient direction in the residual stream: unembedding of the target minus the
              competitor-softmax mix; margin = logit(target) - logsumexp(competitors)). A
              scalar per event, free of width, head count and tokenizer; matched by squared
              error. The normaliser is detached and floored so a near-zero student margin
              (the CE term's business) cannot blow the term up.
  interaction m * c, with m = the pooled set's mass on the event's REGION buckets (P1: the
              emitted chapter's candidate lines; P2/P2C: the code's own line, its earlier
              mentions and its prefix) -- the paper's product term, matched as a scalar.

P1 is supervised at the event position q (the token before the chapter letter) and on the
W tokens before it (the prose locus: HD-002's median is 9), with the emission pool at q and
the locus pool on the window. P2 / P2C are supervised at q only. Positions are the student's
own token indices; the pools are fixed for a run (stationary objective; re-ranking is an
ablation).

Identities the implementation satisfies (tests/test_mech.py): every term is 0 when the
student's pooled quantities equal the teacher's; the attention term with a uniform pool over
one layer's heads equals losses.attention_bucket_kl (the feature-KD term); the write term is
invariant to a common rescaling of the residual stream and the margin.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import torch

from .losses import pool_attention

_HEAD = re.compile(r"^L(\d+)H(\d+)$")
MARGIN_FLOOR = 1.0          # nats; the write term's normaliser never goes below this
EPS = 1e-8


# ------------------------------------------------------------------ head pools
def parse_head(name):
    m = _HEAD.match(name)
    if not m:
        raise ValueError(f"bad head name {name!r}")
    return int(m.group(1)), int(m.group(2))


def softmax_weights(I, order, k, tau=None):
    """w_h = softmax(I_h / tau) over the top-k of `order`; tau defaults to the std of the top-k
    importances (read_attribution.py's rule, copied so the pools here match the readouts)."""
    top = np.asarray([I[j] for j in order[:k]], dtype=np.float64)
    tau = tau or max(float(np.std(top)), 1e-6)
    w = np.exp((top - top.max()) / tau); w /= w.sum()
    return {order[j]: float(x) for j, x in enumerate(w)}, tau


def importances(rec):
    """head name -> importance from a head_sets*.json record.

    `I_contrast` is written by read_attribution.py / read_locus.py as a FLAT list indexed by
    the head's own index l * n_heads + h -- NOT aligned with `ranking_contrast`, which is its
    full descending argsort. Both have length n_layers * n_heads, so an index-aligned reading
    is silently wrong rather than an error: the top-k would take near-zero noise values
    (HD-002 P1: 0.001, -0.000, 0.000 for the three best heads, whose real importances are
    0.485, 0.316, 0.257) and softmax them into a nearly uniform pool -- the objective would
    then supervise the top-40 heads equally instead of in proportion to what they do.
    Zipping the ranking with the sorted importances recovers the mapping exactly (the ranking
    IS the argsort) and needs no n_heads, which is how read_readout.py reads the same file."""
    order = rec["ranking_contrast"]
    I = rec["I_contrast"]
    if isinstance(I, dict):
        return order, I
    if not isinstance(I, list) or len(I) != len(order):
        raise ValueError("I_contrast must be a dict head->importance, or a list over every head")
    return order, dict(zip(order, sorted(I, reverse=True)))


def head_pool(sets, kind, k=40, tau_scale=1.0):
    """{ 'L{l}H{h}': weight } for one phase from a head_sets*.json record (HD-002 / HD-S /
    the locus sets). Uses the stored `weights[k]` when present and tau_scale == 1, otherwise
    recomputes from the ranking and the per-head importances with tau scaled (the locus sets
    carry no stored weights, so they always take the recomputed path)."""
    rec = sets[kind]
    stored = rec.get("weights", {}).get(str(k))
    if stored and tau_scale == 1.0:
        return dict(stored["w"])
    order, I = importances(rec)
    tau = None
    if stored:
        tau = stored["tau"] * tau_scale
    else:
        _, tau0 = softmax_weights(I, order, k)
        tau = tau0 * tau_scale
    w, _ = softmax_weights(I, order, k, tau)
    return w


def resample_pool(w, sets, kind, mode, pool_seed, n_layers, n_heads, locus_kind="locus"):
    """RandHeads / the bottom-k control / the uniform control (train_student.MechArm._resample, unchanged algorithm,
    exposed so a pool can be recomputed from a run's config.json without a model -- DT-004 E16): keep the HD pool's
    WEIGHT PROFILE and change only which heads carry it. `random`: random.Random(pool_seed * 104729 + kind offset)
    .sample over the kind's `ranking_contrast` (the locus kind draws from the P1 ranking; no ranking -> every head);
    `bottom`: the ranking reversed; `uniform`: every head of the pool's layers, equal weights."""
    import random as _random
    if mode == "uniform":
        layers = sorted({parse_head(h)[0] for h in w})
        heads = [f"L{l}H{h}" for l in layers for h in range(n_heads)]
        return {h: 1.0 / len(heads) for h in heads}
    weights = sorted(w.values(), reverse=True)
    rank = sets.get(kind if kind != locus_kind else "P1", {}).get("ranking_contrast")
    if mode == "bottom":
        if not rank:
            raise ValueError(f"--heads bottom needs a ranking for {kind}")
        heads = list(reversed(rank))[:len(weights)]
    else:
        rng = _random.Random(pool_seed * 104729 + {"P1": 1, "P2": 2, "P2C": 3, locus_kind: 4}.get(kind, 0))
        pool = rank or [f"L{l}H{h}" for l in range(n_layers) for h in range(n_heads)]
        heads = rng.sample(pool, len(weights))
    return dict(zip(heads, weights))


def pool_tensors(w, n_layers, n_heads, device=None, dtype=torch.float32):
    """{layer: (H,) weights} covering only the layers the pool touches."""
    out = {}
    for name, x in w.items():
        l, h = parse_head(name)
        if l >= n_layers or h >= n_heads:
            raise ValueError(f"{name} outside a {n_layers}x{n_heads} model")
        if l not in out:
            out[l] = torch.zeros(n_heads, dtype=dtype, device=device)
        out[l][h] += x
    return out


# ------------------------------------------------------------------ attention term
def pooled_attention(rows, pool, tb, n_buckets):
    """p (Q, B) = sum_l sum_h w_{l,h} * pool_attention(rows[l][h]); rows[l] is (H, Q, K) at the
    same Q query positions; tb (K,) the token->bucket map of the model that produced them."""
    p = None
    for l, w in pool.items():
        pooled = pool_attention(rows[l].float(), tb, n_buckets)           # (H, Q, B)
        contrib = torch.einsum("h,hqb->qb", w.to(pooled.device, pooled.dtype), pooled)
        p = contrib if p is None else p + contrib
    if p is None:
        raise ValueError("empty pool")
    return p / p.sum(-1, keepdim=True).clamp_min(EPS)


def attention_term(p_t, p_s):
    """mean over rows of KL(p_t || p_s); both (Q, B) distributions over the same buckets."""
    p_t = p_t.float(); p_s = p_s.float().to(p_t.device)
    return (p_t * (torch.log(p_t + EPS) - torch.log(p_s + EPS))).sum(-1).mean()


def region_mass(p, region):
    """(Q,) mass of the pooled distribution on the region's bucket indices."""
    idx = torch.as_tensor(list(region), device=p.device, dtype=torch.long)
    return p[:, idx].sum(-1) if idx.numel() else p.new_zeros(p.shape[0])


# ------------------------------------------------------------------ write term
def margin_direction(U, logits, target_id, competitor_ids):
    """(u, margin): the residual-stream direction of the decision margin at one position and
    the margin itself. U (V, D) unembedding rows; logits (V,) at the position.
    margin = logit[t] - logsumexp(logits[c]); its gradient w.r.t. the final residual (through
    the unembedding, the final norm's scaling treated as constant) is U[t] - sum_c q_c U[c]
    with q = softmax over the competitors' logits."""
    comp = torch.as_tensor(list(competitor_ids), device=U.device, dtype=torch.long)
    if comp.numel() == 0:
        return U[target_id].float(), logits[target_id].float()
    q = torch.softmax(logits[comp].float(), -1)
    u = U[target_id].float() - (q[:, None] * U[comp].float()).sum(0)
    margin = logits[target_id].float() - torch.logsumexp(logits[comp].float(), -1)
    return u, margin


def head_effects(z, W_O, u, n_heads):
    """(Q, H) direct effect of each head's output on the margin direction at each position:
    z (Q, H*d) the o_proj input (the heads' outputs, concatenated), W_O (D, H*d), u (Q, D).
    effect_{q,h} = (W_O^h z_{q,h}) . u_q -- the head's write projected on the margin.

    Contracted over the model dimension FIRST: the obvious order builds (Q, H, D), which is
    Q * 327 KB per layer at this width, where projecting u through W_O first gives (Q, H, d) at
    Q * 16 KB -- the same number, 20x smaller. Identical by associativity:
    sum_e W_O[e,h,d] z[q,h,d] u[q,e] = sum_d z[q,h,d] * (sum_e W_O[e,h,d] u[q,e])."""
    Q, HD = z.shape
    D = W_O.shape[0]
    d = HD // n_heads
    wu = torch.einsum("ehd,qe->qhd", W_O.float().view(D, n_heads, d), u.float())    # (Q, H, d)
    return (z.float().view(Q, n_heads, d) * wu).sum(-1)


def set_contribution(z_by_layer, W_by_layer, pool, u, margin, n_heads, floor=MARGIN_FLOOR):
    """c (Q,) = sum_l sum_h w_{l,h} * effect_{l,h} / max(|margin|, floor); z_by_layer[l] (Q, H*d)
    at the same positions, W_by_layer[l] (D, H*d), u (Q, D), margin (Q,) (detached)."""
    denom = margin.detach().float().abs().clamp_min(floor)
    c = None
    for l, w in pool.items():
        eff = head_effects(z_by_layer[l], W_by_layer[l], u.to(z_by_layer[l].device), n_heads)   # (Q, H)
        part = eff @ w.to(eff.device, eff.dtype)
        c = part if c is None else c + part.to(c.device)
    return c / denom.to(c.device)


def znote(c, eps=1e-6):
    """Standardise a per-event scalar over the note's events (zero mean, unit variance)."""
    c = c.float()
    if c.numel() < 3:
        return c - c.mean()
    return (c - c.mean()) / (c.std(unbiased=False) + eps)


def write_term(c_t, c_s, norm="none"):
    """Squared error between the student's and the teacher's per-event write scalars.

    norm="znote" standardises both sides over the note's events first. Measured 2026-09-20
    (LOGBOOK): with the raw squared error, P1's term fell 93% by driving c^S to a constant near
    the teacher's mean while its correlation with c^T went to zero and slightly negative -- a
    squared error against an uncorrelated target is minimised by a constant, and that constant
    removed the pooled heads' contribution to the chapter margin (M1 P1 0.815 -> 0.300) and put
    every lambda cell below the untrained student. Standardising makes the term about the
    PATTERN across events -- which heads carry which decision -- so a constant is no longer a
    minimum; the magnitude is left to the interaction term, which keeps the raw scale."""
    c_s = c_s.float().to(c_t.device); c_t = c_t.float()
    if norm == "znote":
        c_t, c_s = znote(c_t), znote(c_s)
    return ((c_s - c_t) ** 2).mean()


def interaction_term(m_t, c_t, m_s, c_s):
    return (((m_s.float() * c_s.float()).to(c_t.device) - m_t.float() * c_t.float()) ** 2).mean()


# ------------------------------------------------------------------ assembling the phase terms
@dataclass
class PhaseTargets:
    """Teacher-side quantities of one phase, at N supervised rows (events, or events + window
    positions for P1): pooled distribution over buckets, region mass, set contribution."""
    p: torch.Tensor            # (N, B)
    m: torch.Tensor            # (N,)
    c: torch.Tensor            # (N,)


def phase_loss(t: PhaseTargets, s: PhaseTargets, terms=("attn", "write", "inter"), write_norm="none"):
    """L_phase and its parts; missing terms are simply not added (ablation group C)."""
    parts = {}
    total = t.p.new_zeros(())
    if "attn" in terms:
        parts["attn"] = attention_term(t.p, s.p); total = total + parts["attn"]
    if "write" in terms:
        parts["write"] = write_term(t.c, s.c, write_norm); total = total + parts["write"]
    if "inter" in terms:
        parts["inter"] = interaction_term(t.m, t.c, s.m, s.c); total = total + parts["inter"]
    return total, parts


def mech_loss(p1=None, p2=None, lambda_p1=1.0, lambda_p2=1.0, terms=("attn", "write", "inter"), write_norm="none"):
    """lambda_P1 * L_P1 + lambda_P2 * L_P2 from (teacher, student) PhaseTargets pairs; a phase
    given as None contributes nothing (ablation group A)."""
    total, parts = None, {}
    for name, lam, pair in (("P1", lambda_p1, p1), ("P2", lambda_p2, p2)):
        if pair is None:
            continue
        lp, pp = phase_loss(pair[0], pair[1], terms, write_norm)
        total = lam * lp if total is None else total + lam * lp
        parts.update({f"{name}_{k}": v.detach() for k, v in pp.items()})
        parts[name] = lp.detach()
    if total is None:
        raise ValueError("no phase to supervise")
    return total, parts


# ------------------------------------------------------------------ events: spans, buckets, pairing
@dataclass
class MechEvent:
    """A decision event in character coordinates of the full text [prompt ; trace] (so both
    models locate it), with the spans that define its per-event buckets and region."""
    kind: str                   # P1 | P2 | P2C
    code: str
    mention_index: int
    char_index: int
    anchor: int                 # char offset (full text) where the decision's output token starts
    target_id: int = -1         # in the tokenizer that extracted it; re-derived per student
    competitor_ids: list = field(default_factory=list)
    spans: dict = field(default_factory=dict)   # name -> [(start, end)] char spans, full-text coords
    q: int = -1                 # token position (input token whose output is the decision), model-specific


def _norm_spans(spans):
    return sorted((int(a), int(b)) for a, b in spans if b > a)


def teacher_events(events, offsets, text_offset, buckets, text):
    """MechEvents from events.extract_events output (P1 / P2 / P2C only). `offsets` are the
    trace tokens' char spans within the trace; text_offset the trace's start in the full text;
    `buckets` from build_buckets (full-text coords) give the candidate-line spans; `text` is
    the full text. The letter region of a P1 event is every line whose code starts with its
    letter. The anchor is the first non-blank character the decision emits, so tokenizers that
    attach the space to the letter and ones that do not agree on it."""
    lines = {b.code: (b.start, b.end) for b in buckets if b.kind == "line"}
    out = []
    for e in events:
        if e.kind not in ("P1", "P2", "P2C"):
            continue
        anchor = text_offset + offsets[e.q][1]                      # the output token starts where the input token ends ...
        while anchor < len(text) and text[anchor].isspace():         # ... skipping whitespace, so ' N' (one token) and ' ' + 'N' anchor alike
            anchor += 1
        spans = {}
        if e.kind == "P1":
            spans["region"] = [lines[c] for c in lines if c[0] == e.code[0]]
        else:
            spans["self_line"] = [lines[e.code]] if e.code in lines else []
            cat = e.code[:3]
            spans["sibling_lines"] = [lines[c] for c in lines if c != e.code and c[:3] == cat]
            spans["S"] = [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.S_positions]
            spans["N"] = [(text_offset + offsets[p][0], text_offset + offsets[p][1]) for p in e.N_positions]
            # the prefix written so far: from the code's first character to the anchor
            # (char_index is the decided character's index within the code, tokenizer-free)
            code_start = anchor - e.char_index
            spans["prefix"] = [(code_start, anchor)] if anchor > code_start else []
            spans["region"] = spans["self_line"] + spans["S"] + spans["prefix"]
        out.append(MechEvent(e.kind, e.code, e.mention_index, e.char_index, anchor, e.target_id, list(e.competitor_ids),
                             {k: _norm_spans(v) for k, v in spans.items()}))
    return out


EVENT_BUCKETS = ("self_line", "sibling_lines", "S", "N", "prefix")


def event_token_buckets(base_tb, offsets, ev, n_base, starts=None):
    """Token->bucket map for one event: the base map with the event's own spans carved out
    into extra buckets n_base + i (in EVENT_BUCKETS order; P1 events add none). Returns
    (tb (K,) LongTensor, n_buckets, region bucket ids).

    `starts` (the tokens' start offsets) is hoisted out by callers that loop over events: this
    runs once per event and a note can carry 2,000 of them over 42k tokens, which is enough for
    an unbounded scan to dominate the step (45 s of pure Python on the corpus's worst note)."""
    n = n_base
    region = set()
    if starts is None:
        starts = [a for a, _ in offsets]
    if ev.kind == "P1":
        # P1 adds no buckets and never writes to tb, so the base map is returned as-is rather
        # than cloned -- one 42k-element copy per event, for nothing.
        tb = torch.as_tensor(base_tb, dtype=torch.long)
        for (a, b) in ev.spans.get("region", []):
            region.update(_buckets_in(tb, offsets, a, b, starts))
        return tb, n, sorted(region)
    tb = torch.as_tensor(base_tb, dtype=torch.long).clone()
    for i, name in enumerate(EVENT_BUCKETS):
        spans = ev.spans.get(name, [])
        if not spans:
            continue
        for (a, b) in spans:
            lo = np.searchsorted(starts, a, side="left")
            for t in range(lo, len(offsets)):
                s, e = offsets[t]
                if s >= b:
                    break
                if e > a and s < b and e > s:
                    tb[t] = n + i
        if name in ("self_line", "S", "prefix"):
            region.add(n + i)
    return tb, n + len(EVENT_BUCKETS), sorted(region)


def _buckets_in(tb, offsets, a, b, starts=None):
    """Bucket ids the span [a, b) touches. Bounded by a binary search on the token starts: the
    obvious scan is O(all tokens) per span, and a P1 event's region is every line of a chapter,
    so the two multiply."""
    if starts is None:
        starts = [a_ for a_, _ in offsets]
    lo = max(int(np.searchsorted(starts, a, side="left")) - 1, 0)
    tbl = tb.tolist() if torch.is_tensor(tb) else tb
    out = set()
    for t in range(lo, len(offsets)):
        s, e = offsets[t]
        if s >= b:
            break
        if e > a and s < b and e > s:
            out.add(int(tbl[t]))
    out.discard(0)
    return out


def locate(offsets, anchor, lo=0):
    """Student q for an event: the last token that ends at or before the anchor (the token
    whose OUTPUT is the decision), searching from `lo`."""
    best = None
    for i in range(lo, len(offsets)):
        s, e = offsets[i]
        if e <= anchor and e > s:
            best = i
        if s >= anchor:
            break
    return best


def decides_at(offsets, q, anchor, text=None):
    """Does this model actually make the decision at `anchor` with the output of token q?

    It does when the NEXT token is the one that emits the decision: it must contain the anchor
    character and begin at it, up to whitespace (a tokenizer that attaches the leading space to
    the letter, ' N', begins one character earlier than the anchor and still decides there).
    A tokenizer that merges the decision into a longer chunk -- SmolLM3's '18' for the '8' of
    N18.9 -- does NOT decide at that character, and `locate` will happily return the token
    before the chunk, which is a DIFFERENT text position. Supervising there would match the
    teacher's attention at the '1' against the student's at the 'N': the same failure
    pair_events exists to prevent, so events that fail this test are dropped, not relocated.
    """
    t = q + 1
    if t >= len(offsets):
        return False
    s, e = offsets[t]
    if not (s <= anchor < e):
        return False
    return s == anchor if text is None else text[s:anchor].strip() == ""


def pair_events(t_events, s_events):
    """Teacher event -> student event with the same (kind, code, mention_index) and the same
    anchor character; events without a partner (e.g. a chunk-level tokenizer has no decision
    at that character) are dropped from supervision. Returns [(teacher, student)]."""
    idx = {}
    for e in s_events:
        idx.setdefault((e.kind, e.code, e.mention_index, e.anchor), e)
    pairs = []
    for e in t_events:
        s = idx.get((e.kind, e.code, e.mention_index, e.anchor))
        if s is not None:
            pairs.append((e, s))
    return pairs


def window_positions(q, w, lo):
    """The W positions before q (not below lo): the prose locus rows of a P1 event."""
    return [p for p in range(q - w, q) if p >= lo]
