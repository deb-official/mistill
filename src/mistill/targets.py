"""Event-level MISTILL targets (DT-001 §2.1): the quantities L_P1 / L_P2 match, assembled the
SAME way on both sides.

`mech.py` holds the terms as pure tensor functions; this module holds the layer above them --
which positions are supervised, which head pool reads each position, and how a model's
attention rows / head writes become a `mech.PhaseTargets`. Teacher and student both go through
it (`precompute_targets.py --mech` stores the teacher's; `train_student.py --arm mech` computes
the student's live), which is what makes the two sides comparable by construction rather than
by two implementations agreeing.

Coordinates
-----------
Every span, anchor and bucket is in CANONICAL coordinates: the untemplated text
`prompt + trace`. A model's own token offsets live in its templated text, whose prefix and
generation suffix differ per model, so templated offsets are not comparable across teacher and
student -- canonical ones are, and that is what lets one bucket list and one set of event
anchors serve both. `canonical_offsets` does the conversion; template tokens map to the OTHER
bucket.

Supervised rows
---------------
Per phase, a row is one query position read through one head pool:

    P1   the event position q (pool: the phase's emission set) and the W positions before it
         (pool: the locus set) -- the prose locus, HD-002's median distance is 9 tokens
    P2   the P2 event positions (pool: the P2 set) and the P2C event positions (pool: the P2C
         set), q only

The attention term is taken on every row; the write and interaction terms only at the event
rows, where the decision -- and so its margin -- exists. At a prose position inside the locus
window there is no emitted code and the margin is defined only under HD-001's forcing suffix,
which is an evaluation-time intervention (M5) and cannot be applied under teacher forcing; so
`PhaseTargets.p` has one row per supervised position while `.c` / `.m` have one entry per
event. The three terms are independent, so mech.phase_loss needs no change.

Cross-tokenizer note: window row j of the teacher is matched with window row j of the student,
i.e. the same ORDINAL position before the code, not the same text span (with different
tokenisations those differ). For the same-tokenizer student they are identical. Ablation D
(no-window) is what measures whether the window term earns its place.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch

from .attn_capture import _repeat_kv
from .intervene import out_proj_module
from .mech import (EPS, EVENT_BUCKETS, MARGIN_FLOOR, PhaseTargets, decides_at, event_token_buckets,
                   locate, margin_direction, region_mass, set_contribution, window_positions)

# A probe that exercises everything the event extractor depends on: the chapter letter with and
# without its leading space, a digit run, the decimal, and a multi-character category.
TOK_PROBE = " N18.9 N181 I13.11 x N. 0123456789"


def tokenizer_fingerprint(tok):
    """A short hash of how a tokenizer segments the probe, plus its vocabulary size.

    Whether the student shares the teacher's tokenizer decides whether it can reuse the stored
    event ids or has to re-derive its own, and MODEL NAMES do not answer that: Qwen3-4B and
    Qwen3-14B are different checkpoints with identical tokenizers (DT-000 tokenizer audit), so a
    name comparison calls the primary student "cross-tokenizer" and sends it down the re-derive
    path for nothing. The segmentation itself is the thing that matters, so that is what is
    compared."""
    import hashlib
    ids = tok(TOK_PROBE, add_special_tokens=False)["input_ids"] if hasattr(tok, "__call__") else list(tok.encode(TOK_PROBE).ids)
    h = hashlib.sha256(repr(list(ids)).encode()).hexdigest()[:16]
    try:
        n = len(tok)
    except TypeError:
        n = -1
    return f"{n}:{h}"


PHASE_OF = {"P1": "P1", "P2": "P2", "P2C": "P2"}      # L_P2 covers both P2 and P2C events
POOL_OF = {"P1": "P1", "P2": "P2", "P2C": "P2C"}      # ... read through their own head pools
LOCUS = "locus"


# ------------------------------------------------------------------ coordinates
def canonical_offsets(off, n_prompt, text, prompt):
    """Token char spans in canonical coordinates, from the spans in a model's templated text.

    `off` / `n_prompt` / `text` are what train_student.encode_sequence returns: token spans in
    `text` (the templated prompt) for the first n_prompt tokens, then trace token spans shifted
    by len(text). Tokens of the chat template itself (its prefix and its generation suffix)
    have no canonical span and are given (0, 0), which buckets.token_bucket reads as OTHER.

    A template may drop the message's trailing whitespace (Llama-3.1's `content | trim`; every
    prompt ends with one newline, DT-006 Stage 1c amendment 4). The prompt is then located
    without it and the dropped characters have no token; trace spans keep len(prompt), so the
    canonical text is still prompt + trace. A template that keeps the prompt verbatim takes the
    first branch, which is the code this function had before (same output)."""
    if prompt in text:
        loc = prompt
    else:
        loc = prompt.rstrip()
        if not loc or loc not in text:
            raise ValueError("templated text holds neither the prompt nor the prompt without its trailing whitespace")
    pre = text.index(loc)
    n_p, n_full = len(loc), len(prompt)
    out = []
    for i, (a, b) in enumerate(off):
        if i < n_prompt:
            a2, b2 = a - pre, b - pre
            if b2 <= max(a2, 0) or a2 >= n_p:                    # template prefix / suffix token
                out.append((0, 0))
            else:
                out.append((max(a2, 0), min(b2, n_p)))
        else:
            out.append((a - len(text) + n_full, b - len(text) + n_full))
    return out


# ------------------------------------------------------------------ event identity (DT-014 run A)
# `legacy`: (kind, code, mention_index, anchor) -- what every run before DT-014 used. extract_events emits one P2C
# event per earlier sibling, and two siblings can diverge from the code at the SAME character (E11.9 after E11.65 and
# E11.69), so their P2C events share the legacy key while differing in the competitor and in the near-miss's spans.
# `align` keeps the last teacher row of a repeated key, so every student row of such a group was compared with ONE
# teacher row (PLAN/DT-009-TEACHER-POOL.md note 3: 29,064 of 134,611 P2-phase teacher rows never used).
# `nearmiss`: the legacy key plus near_miss_id -- one key per contrast; align is then one-to-one (strict).
KEY_MODES = ("legacy", "nearmiss")


def near_miss_id(spans):
    """The near-miss's identity: the canonical character spans of its earlier mentions (`spans["N"]`), as a tuple of
    (start, end) pairs; () for an event with no near-miss (P1, P2). Canonical spans are tokenizer-free and stored with
    every teacher event, so the teacher's stored rows and a student's rows built from the same stored events compute
    the same value. Two siblings' earlier mentions are different code occurrences, i.e. disjoint character spans, so
    the value separates every P2C event that the legacy key merges."""
    n = (spans or {}).get("N") or ()
    return tuple((int(a), int(b)) for a, b in n)


def event_key(kind, code, mention_index, anchor, spans=None, mode="legacy"):
    if mode not in KEY_MODES:
        raise ValueError(f"unknown key mode {mode!r}; one of {KEY_MODES}")
    k = (kind, code, mention_index, anchor)
    return k if mode == "legacy" else k + (near_miss_id(spans),)


def stored_row_keys(phase_rec, events, mode="legacy"):
    """Row keys of a STORED teacher phase (precompute_targets.py: rows (pos, pool, ev, w), keys, events). `legacy`
    returns the stored keys unchanged; `nearmiss` rebuilds every key from the stored event the row points at, after
    checking that the legacy part equals the stored key (so the two can never disagree about which row is which)."""
    stored = [tuple(k) for k in phase_rec["keys"]]
    if mode == "legacy":
        return stored
    out = []
    for (pos, pool, ev, w), k in zip(phase_rec["rows"], stored):
        e = events[ev]
        base = event_key(e["kind"], e["code"], e["mention_index"], e["anchor"])
        if base + (w,) != k:
            raise ValueError(f"stored key {k} does not match its event {base} + w {w}")
        out.append(event_key(e["kind"], e["code"], e["mention_index"], e["anchor"], e.get("spans"), mode) + (w,))
    return out


def duplicate_keys(keys):
    """{key: count} for keys that occur more than once."""
    seen = {}
    for k in keys:
        seen[k] = seen.get(k, 0) + 1
    return {k: n for k, n in seen.items() if n > 1}


# ------------------------------------------------------------------ the supervised rows
@dataclass
class Row:
    pos: int            # query position, in this model's token indices
    pool: str           # which head pool reads it: P1 | locus | P2 | P2C
    ev: int             # index into MechPlan.events
    w: int              # 0 at the event position, -j on the j-th window position before it

    @property
    def is_event(self):
        return self.w == 0


@dataclass
class MechPlan:
    """The rows of one note, per phase, plus the events they belong to (with `q` filled in)."""
    events: list = field(default_factory=list)
    rows: dict = field(default_factory=dict)

    def key(self, ev, mode="legacy"):
        """The event's identity across teacher and student. `legacy` = (kind, code, mention_index, anchor): the key
        every run before DT-014 trained with; it does not name the near-miss, so the P2C events of one code occurrence
        against several earlier siblings that diverge at the same character share it (see KEY_MODES). `nearmiss`
        appends near_miss_id(event)."""
        e = self.events[ev]
        return event_key(e.kind, e.code, e.mention_index, e.anchor, e.spans, mode)

    def positions(self, phase):
        return [r.pos for r in self.rows[phase]]

    def event_rows(self, phase):
        return [r for r in self.rows[phase] if r.is_event]

    def all_positions(self):
        return sorted({r.pos for rs in self.rows.values() for r in rs})


def build_plan(events, offsets, text=None, window=8, lo=0, phases=("P1", "P2"), phase_of=None, pool_of=None):
    """Locate each event in THIS model's tokens and lay out its supervised rows.

    `events` are mech.MechEvents in canonical coordinates (mech.teacher_events), `offsets` this
    model's canonical token spans, `text` the canonical text. An event this tokenizer does not
    decide at is DROPPED (mech.decides_at) rather than snapped to the nearest token, so the two
    models' plans can differ in length -- `align` then selects the rows both sides kept. The
    teacher's plan is the superset; a same-tokenizer student keeps all of it."""
    phase_of = PHASE_OF if phase_of is None else phase_of          # a task's own maps (tasks.base); ICD = these defaults
    pool_of = POOL_OF if pool_of is None else pool_of
    rows = {p: [] for p in phases}
    kept = []
    for e in events:
        phase = phase_of.get(e.kind)
        if phase not in rows:
            continue
        q = locate(offsets, e.anchor, lo)
        if q is None or q < lo or not decides_at(offsets, q, e.anchor, text):
            continue
        e = replace(e, q=q)                     # a copy: the same events lay out rows for BOTH
        i = len(kept)                           # models, and each model's q must not overwrite the other's
        kept.append(e)
        if e.kind == "P1" and window:
            wp = window_positions(q, window, lo)
            rows[phase] += [Row(p, LOCUS, i, j - len(wp)) for j, p in enumerate(wp)]
        rows[phase].append(Row(q, pool_of[e.kind], i, 0))
    return MechPlan(kept, rows)


# ------------------------------------------------------------------ attention side
ROW_CHUNK = 128       # supervised rows per attention-row materialisation; see weighted_rows


def weighted_rows(att_fn, pool, positions, chunk=0):
    """(Q, K) pool-weighted attention sum_l sum_h w_{l,h} * att_{l,h} at `positions`.

    Bucket pooling is linear in the attention, so weighting the ROWS first and bucketing once
    per row costs one scatter per row instead of one per (row, layer): ~200 scatters over the
    36k-token key axis per note instead of ~8,000.

    `chunk` splits the ROW axis. The intermediate a model actually materialises here is
    (H, rows, K), and on the worst note of the dtk corpus that is (40, 1543, 41,839) fp32 =
    **9.6 GiB** for a single pool. Under no_grad -- the teacher pass -- it is transient and the
    pass runs fine. With autograd it would be retained for backward once per pooled layer, and
    the mech pools span ~23 layers: ~177 GiB, which fits no card we have. So the student chunks
    the rows and hands `att_fn` a checkpointed row computation, which caps the live tensor at
    (H, chunk, K) (~0.7 GiB at chunk 128) and keeps only the (rows, K) accumulator."""
    blocks = ([positions] if not chunk or chunk >= len(positions)
              else [positions[i:i + chunk] for i in range(0, len(positions), chunk)])
    outs = []
    for blk in blocks:
        a = None
        for l, w in pool.items():
            rows = att_fn(l, blk)                                      # (H, len(blk), K)
            contrib = torch.einsum("h,hqk->qk", w.to(rows.device, rows.dtype), rows)
            a = contrib if a is None else a + contrib.to(a.device)
            del rows, contrib
        if a is None:
            raise ValueError("empty pool")
        outs.append(a)
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def bucket_targets(a, rows, plan, base_tb, offsets, n_base):
    """(p (N, B), m (N_ev,)): each row's pooled distribution over buckets, and the region mass
    at the event rows. B = n_base + len(EVENT_BUCKETS) for every row, so P1 rows (which add no
    per-event buckets) simply leave the last columns at zero and every note's p has the same
    width for a given prompt."""
    B = n_base + len(EVENT_BUCKETS)
    by_ev = {}
    for i, r in enumerate(rows):
        by_ev.setdefault(r.ev, []).append(i)
    order, chunks, m = [], [], {}
    starts = [a for a, _ in offsets]                 # hoisted: one per note, not one per event
    for ev, ids in by_ev.items():
        tb, _, region = event_token_buckets(base_tb, offsets, plan.events[ev], n_base, starts)
        sub = a[ids]                                                    # (n, K)
        idx = tb.to(sub.device).view(1, -1).expand(sub.shape[0], -1)
        q = sub.new_zeros(sub.shape[0], B).scatter_add(1, idx, sub)
        q = q / q.sum(-1, keepdim=True).clamp_min(EPS)
        chunks.append(q)
        order += ids
        for j, i in enumerate(ids):
            if rows[i].is_event:
                m[i] = region_mass(q[j:j + 1], region)
    p = torch.cat(chunks)[torch.argsort(torch.tensor(order, device=a.device))]
    ev_ids = [i for i, r in enumerate(rows) if r.is_event]
    mass = torch.cat([m[i] for i in ev_ids]) if ev_ids else a.new_zeros(0)
    return p, mass


def head_outputs(rows, v, n_heads):
    """(Q, H*d) head outputs at the rows' query positions, from attention rows (H, Q, K) and the
    layer's values (1, H_kv, K, d) -- i.e. z_h(q) = sum_k a_h(q,k) v_h(k), which is exactly the
    tensor o_proj receives.

    The teacher reads z straight off o_proj's input (WriteTap, one forward, no grad). The student
    cannot: under gradient checkpointing the forward runs with grad disabled and a pre-hook would
    capture tensors outside the graph, so the mech arm re-runs the pooled layers' attention from
    their (checkpoint-boundary) hidden states -- and there it is cheaper to build z from the rows
    it already needs than to let the real attention run over all 36k positions to produce it.
    The two routes agree by construction and are checked against each other in
    tests/test_targets_model.py.

    The grouping matters for memory, not just tidiness. Materialising the GQA expansion
    (`_repeat_kv` to n_heads, upcast to the rows' fp32) is a (32, 36k, 128) fp32 tensor = 573 MB
    per layer, and it lands outside the checkpointed region, so it is retained for backward: on
    one note that was 237 MB per supervised event and it is what made the write term cost 46.8
    GiB at P2 against the attention side's 0.09. Contracting per KV group instead leaves V in its
    own dtype and its own 8-head shape."""
    n_kv = v.shape[1]
    n_rep = n_heads // n_kv
    H, Q, K = rows.shape
    g = rows.view(n_kv, n_rep, Q, K)
    z = torch.einsum("gnqk,gkd->gnqd", g, v[0].to(rows.dtype))           # (n_kv, n_rep, Q, d)
    return z.permute(2, 0, 1, 3).reshape(Q, -1)


# ------------------------------------------------------------------ write side
class WriteTap:
    """The o_proj input (every head's output, concatenated) at chosen positions.

    HeadTap's capture mode keeps only the last position, which is what HD-001's single-position
    scoring needs; the write term needs ~200 positions per note. Nothing else about the forward
    is touched: like HeadTap this is a pre-hook on the output projection, so the model's own
    attention code runs unmodified."""

    def __init__(self, model, layers, detach=True):
        self.mods = {l: out_proj_module(model, l) for l in layers}
        self.detach = detach
        self.positions = None
        self.z = {}
        self._handles = []

    def _hook(self, layer):
        def hook(module, args):
            x = args[0]
            if self.positions is not None and x.shape[1] > 1:
                keep = [p for p in self.positions if p < x.shape[1]]
                if keep:
                    sel = x[0, keep]
                    self.z[layer] = sel.detach() if self.detach else sel
            return None
        return hook

    def attach(self, positions):
        self.positions = sorted(positions)
        self.index = {p: i for i, p in enumerate(self.positions)}
        self.z = {}
        if not self._handles:
            self._handles = [m.register_forward_pre_hook(self._hook(l)) for l, m in self.mods.items()]
        return self

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def at(self, layer, positions):
        """(Q, H*d) head outputs of `layer` at `positions` (a subset of the captured ones)."""
        if layer not in self.z:
            raise KeyError(f"layer {layer} not captured; captured {sorted(self.z)}")
        return self.z[layer][[self.index[p] for p in positions]]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def write_targets(rows, plan, z_fn, W_by_layer, pools, U, logits_fn, n_heads, floor=MARGIN_FLOOR):
    """c (N_ev,) at the event rows, each read through its own phase's pool.

    `z_fn(layer, positions) -> (Q, H*d)`, `logits_fn(positions) -> (Q, V)`; the target and
    competitor ids come from each event (they are in the tokenizer that extracted it, so each
    model uses its own). The margin normaliser is detached inside set_contribution."""
    ev_rows = [r for r in rows if r.is_event]
    if not ev_rows:
        return U.new_zeros(0)
    out = {}
    for kind in sorted({r.pool for r in ev_rows}):
        ids = [i for i, r in enumerate(ev_rows) if r.pool == kind]
        pos = [ev_rows[i].pos for i in ids]
        pool = pools[kind]
        lg = logits_fn(pos)                                             # (Q, V)
        us, margins = [], []
        for j, i in enumerate(ids):
            e = plan.events[ev_rows[i].ev]
            u, mg = margin_direction(U, lg[j], e.target_id, e.competitor_ids)
            us.append(u); margins.append(mg)
        c = set_contribution({l: z_fn(l, pos) for l in pool}, {l: W_by_layer[l] for l in pool},
                             pool, torch.stack(us), torch.stack(margins), n_heads, floor)
        for j, i in enumerate(ids):
            out[i] = c[j]
    return torch.stack([out[i] for i in range(len(ev_rows))])


# ------------------------------------------------------------------ one phase, both sides
def phase_targets(plan, phase, pools, att_fn, base_tb, offsets, n_base, *, terms=("attn", "write", "inter"),
                  z_fn=None, W_by_layer=None, U=None, logits_fn=None, n_heads=None, floor=MARGIN_FLOOR,
                  chunk=0, mem=None):
    """The PhaseTargets of one phase for one model. `terms` decides what is computed, so an
    ablation that drops a term also drops its cost (group C); the attention side is computed
    whenever the region mass is needed, since m is read off the pooled distribution."""
    rows = plan.rows[phase]
    if not rows:
        return None
    need_p = "attn" in terms or "inter" in terms
    B = n_base + len(EVENT_BUCKETS)
    n_ev = len(plan.event_rows(phase))
    if need_p:
        a = None
        for kind in sorted({r.pool for r in rows}):
            idx = [i for i, r in enumerate(rows) if r.pool == kind]
            aw = weighted_rows(att_fn, pools[kind], [rows[i].pos for i in idx], chunk=chunk)
            if a is None:
                a = aw.new_zeros(len(rows), aw.shape[1])
            a = a.index_copy(0, torch.tensor(idx, device=a.device), aw.to(a.device))
        if mem:
            mem(f"{phase} attention rows")
        p, m = bucket_targets(a, rows, plan, base_tb, offsets, n_base)
        if mem:
            mem(f"{phase} bucketed")
    else:
        p, m = None, None
    c = None
    if "write" in terms or "inter" in terms:
        c = write_targets(rows, plan, z_fn, W_by_layer, pools, U, logits_fn, n_heads, floor)
        if mem:
            mem(f"{phase} write ({n_ev} ev)")
    dev = (p if p is not None else c).device
    return PhaseTargets(p=p if p is not None else torch.zeros(len(rows), B, device=dev),
                        m=m if m is not None else torch.zeros(n_ev, device=dev),
                        c=c if c is not None else torch.zeros(n_ev, device=dev))


def event_keys(keys, rows):
    return [k for k, r in zip(keys, rows) if r.is_event]


def align(keys_t, keys_s, strict=False):
    """(idx_t, idx_s): the rows both sides kept, in the student's order. Cross-tokenizer, the
    student decides at fewer characters than the teacher, so its plan is a subset; this is what
    lines the stored teacher rows up with the live student ones without either side's token
    indices entering into it.

    A repeated teacher key keeps its LAST row (the legacy behaviour every pre-DT-014 run trained with). `strict`
    refuses a repeated key on either side, so the alignment is one-to-one; the `nearmiss` key mode uses it."""
    if strict:
        for side, ks in (("teacher", keys_t), ("student", keys_s)):
            d = duplicate_keys(ks)
            if d:
                raise ValueError(f"{len(d)} repeated {side} keys under a strict alignment, e.g. {next(iter(d))}")
    pos = {k: i for i, k in enumerate(keys_t)}
    it, is_ = [], []
    for j, k in enumerate(keys_s):
        i = pos.get(k)
        if i is not None:
            it.append(i); is_.append(j)
    return it, is_


def restrict(pt, row_idx, ev_idx):
    """A PhaseTargets on a subset of its rows (row_idx into p, ev_idx into m / c)."""
    return PhaseTargets(p=pt.p[row_idx], m=pt.m[ev_idx], c=pt.c[ev_idx])


def row_keys(plan, phase, mode="legacy"):
    """A stable identity per row -- (kind, code, mention_index, anchor[, near-miss], w) -- so the student can
    line its rows up with the teacher's stored ones without relying on either model's token
    indices. `mode`: see KEY_MODES."""
    return [plan.key(r.ev, mode) + (r.w,) for r in plan.rows[phase]]


def match_own_event(e, candidates, mode="legacy", text=None):
    """For a cross-tokenizer student: the student's own event (from its own extraction) that is the same decision as
    the stored teacher event `e`, among `candidates` (own events with e's legacy key, in extraction order).

    `legacy` returns the last candidate -- what a dict keyed by the legacy key returned before DT-014, so every P2C
    event of a same-character group took the last sibling's competitor ids. `nearmiss` returns the candidate whose
    near-miss mentions cover the most of e's near-miss characters (whitespace excluded; the student's own spans are
    its own tokens, so they are compared by character, not by span), or None when no candidate shares a character;
    an event without a near-miss takes the single candidate."""
    if not candidates:
        return None
    if mode == "legacy":
        return candidates[-1]
    nt = e.spans.get("N") or []
    if not nt:
        return candidates[-1] if len(candidates) == 1 else None

    def cover(spans):
        out = set()
        for a, b in spans:
            out.update(i for i in range(int(a), int(b)) if text is None or not text[i].isspace())
        return out
    ct = cover(nt)
    best, score = None, 0
    for o in candidates:
        s = len(ct & cover(o.spans.get("N") or []))
        if s > score:
            best, score = o, s
    return best
