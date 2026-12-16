#!/usr/bin/env python3
"""DT-012 Part T (PLAN/DT-012-T.md): the target sets and the student pool that need no characterization.

Every set is built from the stored ranked set (`DT-001/targets_mech_dtk`, the MISTILL target) and is laid out exactly as
it is (same notes, same rows, same keys, same tensor shapes), so `train_student.py --arm mech --mech-targets <set>` reads
it unchanged. The sets are student-independent (canonical coordinates): one set serves SmolLM3-3B and Qwen3-4B.

Which variant needs what:

  T-even     CPU only. The stored ranked set + the teacher's tokenizer and the notes (for each row's bucket structure).
  T-shuffle  CPU only. Same inputs as T-even.
  T-const    CPU only. Same inputs as T-even (R3's teacher-free region-mass target with a constant interaction signal).
  T-equal    a teacher forward pass (scripts/dt012/t_teacher_pass.py pass --variant equal): p and c are pool-weighted
             sums over heads, and the stored set holds only the ranked pool's sum, so equal weights cannot be derived
             from it.
  T-attn     two teacher passes (t_teacher_pass.py rank, then pass --variant attn): a descriptive head ranking, then
             the targets through the chosen heads.
  RandHeads-L  no target set: a student pool file (`lm-pool` here; CPU, seconds), read by the trainer's --pool-file.

Subcommands (the CPU ones; run them on AICR inside `srun -p cpu`, never on a login node, since they read the notes):

  python scripts/dt012/build_t_targets.py even    --ranked $A/DT-001/targets_mech_dtk --data $D/data/mimic4/dtk \\
      --traces $A/TR-008 --tokenizer $D/models/Qwen3-14B --out $A/DT-012/targets_mech_dtk_teven [--shard i/n]
  python scripts/dt012/build_t_targets.py shuffle --ranked ... --out $A/DT-012/targets_mech_dtk_tshuf --seed 0
  python scripts/dt012/build_t_targets.py const   --ranked ... --out $A/DT-012/targets_mech_dtk_tconst
  python scripts/dt012/build_t_targets.py finish  --ranked $A/DT-001/targets_mech_dtk --out <set>   (after all shards)
  python scripts/dt012/build_t_targets.py lm-pool --head-sets $A/HD-S-<student>/head_sets_contrast.json \\
      [--locus-sets ...] --model-config $D/models/<student>/config.json --pool-seed 0 --out $A/DT-012/pools/<student>_lm0.json
  python scripts/dt012/build_t_targets.py guard   --ranked $A/DT-001/targets_mech_dtk --control <set> --variant even \\
      --out $A/DT-012/divergence_<variant>.json --require-notes 493

Nothing here prints note text, token strings or example ids: counts, shapes and statistics only.
"""
import argparse, glob, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mistill import mech as M  # noqa: E402

EVENT_KINDS = ("P1", "P2", "P2C")          # the event pools (precompute_targets.CONTROL_KINDS); "locus" = the P1 window rows
LOCUS = "locus"
KIND_OFFSET = {"P1": 1, "P2": 2, "P2C": 3, LOCUS: 4}     # mistill.mech.resample_pool's seeding offsets
STRUCT_P_OUTSIDE_TOL = 2e-3     # stored p mass outside a row's reachable buckets (fp16 storage; exact structure gives 0)
STRUCT_M_TOL = 5e-3             # |region mass of the stored p - stored m| at an event row (fp16 p vs the fp32 m it came from)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------ rows of a stored record
def event_row_index(rows):
    """[row index] of the event rows, in row order: m[j] and c[j] belong to the j-th of them (targets.bucket_targets /
    write_targets lay them out that way)."""
    return [i for i, r in enumerate(rows) if int(r[3]) == 0]


def check_layout(ph):
    """The invariants of one stored phase record the builders rely on; raises on a violation."""
    rows, p, m, c = ph["rows"], ph["p"], ph["m"], ph["c"]
    ev = event_row_index(rows)
    if p.shape[0] != len(rows) or len(ph["keys"]) != len(rows):
        raise ValueError(f"p rows {p.shape[0]} / keys {len(ph['keys'])} / rows {len(rows)} differ")
    if not (len(ev) == len(m) == len(c)):
        raise ValueError(f"{len(ev)} event rows but m {len(m)} / c {len(c)}")
    for i, r in enumerate(rows):
        if (r[1] == LOCUS) != (int(r[3]) != 0):
            raise ValueError(f"row {i}: pool {r[1]} with window offset {r[3]}")
    return ev


# ------------------------------------------------------------------ the bucket structure of each row
def event_maps(base_tb, offsets, events, n_base, evs):
    """{ev: (tb (K,) long, region [bucket id])} for the events `evs`: each event's own token->bucket map and region
    (mech.event_token_buckets; P1 events add no buckets and read the base map)."""
    starts = [a for a, _ in offsets]
    out = {}
    for ev in sorted(set(evs)):
        tb, _, region = M.event_token_buckets(base_tb, offsets, events[ev], n_base, starts)
        out[ev] = (torch.as_tensor(tb, dtype=torch.long), sorted(int(b) for b in region))
    return out


def row_structure(base_tb, offsets, events, phases_rows, n_base):
    """{phase: [(reach, region)]} per stored row: `reach` = the bucket ids holding at least one key the row's query can
    attend to (keys 0..pos under the causal mask; the event's own bucket map, mech.event_token_buckets), `region` = the
    event's region buckets (P1: the chapter's lines; P2 / P2C: self_line, S, prefix when present). A window row reads its
    P1 event's map and region. Pure: `base_tb` (K,) and `offsets` (K canonical char spans) are the teacher's."""
    maps = event_maps(base_tb, offsets, events, n_base, [int(r[2]) for rows in phases_rows.values() for r in rows])
    out = {}
    for phase, rows in phases_rows.items():
        lst = []
        for (pos, pool, ev, w) in rows:
            tb, region = maps[int(ev)]
            reach = sorted(int(b) for b in torch.unique(tb[: int(pos) + 1]).tolist())
            lst.append((reach, region))
        out[phase] = lst
    return out


def mech_events(rec):
    """The stored events as mech.MechEvents (train_student.MechArm.events_of's conversion)."""
    return [M.MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"], char_index=e["char_index"],
                        anchor=e["anchor"], target_id=e["target_id"], competitor_ids=list(e["competitor_ids"]),
                        spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()}, q=e.get("q", -1))
            for e in rec["events"]]


def note_inputs(rec, tok, prompt, trace, task, thinking=True):
    """(ids, canonical offsets, base token->bucket map) of one stored record's sequence, recomputed exactly as
    precompute_targets did (encode_sequence -> canonical_offsets -> build_buckets -> token_bucket). Raises when the
    sequence or the bucket axis differs from the record's (a different tokenizer, prompt or template)."""
    from precompute_targets import encode_sequence
    from mistill import targets as TG
    from mistill.buckets import token_bucket
    ids, n_prompt, off, text = encode_sequence(tok, prompt, trace, thinking)
    if len(ids) != rec["n_tokens"] or n_prompt != rec["n_prompt"]:
        raise ValueError(f"sequence differs from the record's: {len(ids)}/{n_prompt} tokens vs {rec['n_tokens']}/{rec['n_prompt']}")
    coff = TG.canonical_offsets(off, n_prompt, text, prompt)
    buckets = task.build_buckets(prompt, trace)
    if len(buckets) != rec["n_base"]:
        raise ValueError(f"bucket axis differs: {len(buckets)} vs {rec['n_base']}")
    return ids, coff, torch.tensor(token_bucket(coff, buckets))


def note_structure(rec, tok, prompt, trace, task, thinking=True):
    """row_structure for one stored record (note_inputs for the teacher's token map)."""
    _, coff, base_tb = note_inputs(rec, tok, prompt, trace, task, thinking)
    return row_structure(base_tb, coff, mech_events(rec), {ph: v["rows"] for ph, v in rec["phases"].items()}, rec["n_base"])


def structure_check(rec, struct):
    """Gate on the structure: the stored ranked p must put (almost) no mass outside each row's reachable buckets, and the
    region mass of the stored p must reproduce the stored m at every event row. Returns (n_rows_bad, worst outside mass,
    worst |dm|). Both tolerances are fp16-storage tolerances; a wrong structure misses by orders of magnitude."""
    bad, worst_out, worst_dm = 0, 0.0, 0.0
    for phase, ph in rec["phases"].items():
        p = ph["p"].float()
        ev = event_row_index(ph["rows"])
        evpos = {i: j for j, i in enumerate(ev)}
        for i, (reach, region) in enumerate(struct[phase]):
            out = float(p[i].sum() - p[i, reach].sum()) if reach else float(p[i].sum())
            worst_out = max(worst_out, out)
            ok = out <= STRUCT_P_OUTSIDE_TOL
            if i in evpos:
                dm = abs(float(p[i, region].sum()) - float(ph["m"][evpos[i]])) if region else abs(float(ph["m"][evpos[i]]))
                worst_dm = max(worst_dm, dm)
                ok = ok and dm <= STRUCT_M_TOL
            bad += 0 if ok else 1
    return bad, worst_out, worst_dm


# ------------------------------------------------------------------ T-even
def even_row(reach, region, mass, n_buckets):
    """(B,) fp32: `mass` evenly over the reachable region buckets, 1 - mass evenly over the other reachable buckets.
    With no reachable region bucket every reachable bucket gets an equal share; with no other bucket the region takes 1."""
    p = torch.zeros(n_buckets, dtype=torch.float32)
    R = [b for b in region if b in set(reach)]
    O = [b for b in reach if b not in set(R)]
    if R and O:
        p[R] = mass / len(R); p[O] = (1.0 - mass) / len(O)
    elif R:
        p[R] = 1.0 / len(R)
    elif O:
        p[O] = 1.0 / len(O)
    else:
        raise ValueError("a row with no reachable bucket")
    return p


def t_even_phase(ph, struct, mass_by_pool, window="even"):
    """One phase of T-even. Event rows: even_row at the pool's mass (window rows: the P1 mass and their event's region)
    unless window == "keep" (the window rows keep the ranked p). m = the new p's region mass (fp32, before the fp16
    store, as precompute_targets stores it); c = the ranked c (the interaction term's contribution signal is kept)."""
    ev = check_layout(ph)
    B = ph["p"].shape[1]
    rows = ph["rows"]
    p = torch.zeros(len(rows), B, dtype=torch.float32)
    for i, r in enumerate(rows):
        reach, region = struct[i]
        if r[1] == LOCUS and window == "keep":
            p[i] = ph["p"][i].float(); continue
        p[i] = even_row(reach, region, mass_by_pool["P1" if r[1] == LOCUS else r[1]], B)
    m = torch.stack([p[i, struct[i][1]].sum() if struct[i][1] else p.new_zeros(()) for i in ev]) if ev else torch.zeros(0)
    return {**ph, "p": p.half(), "m": m.float(), "c": ph["c"].float().clone()}


def ranked_mass_medians(files):
    """{P1, P2, P2C, all: median of the stored m over the event rows} of a ranked set (the T-even constants)."""
    acc = {k: [] for k in EVENT_KINDS}
    for f in files:
        r = torch.load(f, weights_only=False, map_location="cpu")
        for ph in r["phases"].values():
            ev = event_row_index(ph["rows"])
            for j, i in enumerate(ev):
                acc[ph["rows"][i][1]].append(float(ph["m"][j]))
    med = {k: float(torch.tensor(v, dtype=torch.float64).median()) for k, v in acc.items() if v}
    allv = [x for v in acc.values() for x in v]
    med["all"] = float(torch.tensor(allv, dtype=torch.float64).median()) if allv else float("nan")
    med["n_rows"] = {k: len(v) for k, v in acc.items()}
    return med


# ------------------------------------------------------------------ T-const (R3's teacher-free region mass, constant c)
def row_key_counts(base_tb, offsets, events, phases_rows, n_base, n_buckets):
    """{phase: (rows, B) float32} (n_buckets: one int, or {phase: its p width}): per stored row, the number of the teacher's keys in each bucket that the row's query can
    attend to (keys 0..pos, the event's own token->bucket map; a window row reads its P1 event's). Its support is exactly
    row_structure's `reach`."""
    maps = event_maps(base_tb, offsets, events, n_base, [int(r[2]) for rows in phases_rows.values() for r in rows])
    out = {}
    for phase, rows in phases_rows.items():
        nb = n_buckets[phase] if isinstance(n_buckets, dict) else n_buckets
        cnt = torch.zeros(len(rows), nb, dtype=torch.float32)
        for i, (pos, pool, ev, w) in enumerate(rows):
            tb, _ = maps[int(ev)]
            bc = torch.bincount(tb[: int(pos) + 1], minlength=nb)
            if bc.numel() > nb:
                raise ValueError(f"a key in bucket {bc.numel() - 1} beyond the record's {nb} buckets")
            cnt[i] = bc.float()
        out[phase] = cnt
    return out


def length_row(counts, region, mass):
    """(B,) fp32: `mass` over the reachable region buckets in proportion to their reachable key counts, 1 - mass over the
    other reachable buckets in proportion to theirs (uniform attention over the keys, with the region's share fixed).
    Edge rows as even_row: no reachable region bucket -> every reachable bucket by its count; no other bucket -> the
    region takes 1."""
    counts = counts.float()
    reach = counts > 0
    rmask = torch.zeros_like(reach)
    if region:
        rmask[list(region)] = True
    R = reach & rmask; O = reach & ~rmask
    p = torch.zeros_like(counts)
    if R.any() and O.any():
        p[R] = mass * counts[R] / counts[R].sum(); p[O] = (1.0 - mass) * counts[O] / counts[O].sum()
    elif R.any():
        p[R] = counts[R] / counts[R].sum()
    elif O.any():
        p[O] = counts[O] / counts[O].sum()
    else:
        raise ValueError("a row with no reachable bucket")
    return p


def t_const_phase(ph, struct, counts, mass_by_pool, c_by_pool):
    """One phase of T-const (R3's request, round 1: "a teacher-free region-mass target ... the rest of the mass in
    proportion to bucket length ... one constant c for every event (the ranked target's median)"). Every row, window rows
    included: length_row at the pool's region mass (window rows: P1's, their event's region). m = the new p's region
    mass; c = the pool's constant (the ranked set's median c over that pool's event rows), so the interaction target
    m * c is one number per pool: no event-level information from the teacher is left in the target."""
    ev = check_layout(ph)
    rows = ph["rows"]
    p = torch.zeros(len(rows), ph["p"].shape[1], dtype=torch.float32)
    for i, r in enumerate(rows):
        reach, region = struct[i]
        p[i] = length_row(counts[i], region, mass_by_pool["P1" if r[1] == LOCUS else r[1]])
    m = torch.stack([p[i, struct[i][1]].sum() if struct[i][1] else p.new_zeros(()) for i in ev]) if ev else torch.zeros(0)
    c = torch.tensor([float(c_by_pool[rows[i][1]]) for i in ev], dtype=torch.float32)
    return {**ph, "p": p.half(), "m": m.float(), "c": c}


def ranked_c_medians(files):
    """{P1, P2, P2C, all: median of the stored c over the event rows; abs_*: median |c|; n_rows} of a ranked set."""
    acc = {k: [] for k in EVENT_KINDS}
    for f in files:
        r = torch.load(f, weights_only=False, map_location="cpu")
        for ph in r["phases"].values():
            for j, i in enumerate(event_row_index(ph["rows"])):
                acc[ph["rows"][i][1]].append(float(ph["c"][j]))
    med = {}
    for k, v in acc.items():
        if v:
            t = torch.tensor(v, dtype=torch.float64)
            med[k] = float(t.median()); med[f"abs_{k}"] = float(t.abs().median())
    allv = torch.tensor([x for v in acc.values() for x in v], dtype=torch.float64)
    med["all"] = float(allv.median()) if len(allv) else float("nan")
    med["n_rows"] = {k: len(v) for k, v in acc.items()}
    return med


# ------------------------------------------------------------------ T-shuffle
def sattolo(n, rng):
    """A uniformly random cyclic permutation of range(n) (no fixed point for n >= 2): perm[receiver] = donor."""
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def carry_row(p_donor, reach_receiver):
    """The donor's bucket distribution on the receiving row: the per-event bucket columns are slot-relative (self_line,
    sibling_lines, S, N, prefix of WHICHEVER event reads the row), so carrying the vector re-labels them to the
    receiver's own spans; mass on buckets the receiver cannot attend to (keys after its position, empty slots) is dropped
    and the rest renormalised. Returns (p (B,) fp32, dropped mass); an all-dropped row becomes even over the reachable."""
    p = torch.zeros_like(p_donor, dtype=torch.float32)
    if reach_receiver:
        p[reach_receiver] = p_donor.float()[reach_receiver]
    tot = float(p.sum()); dropped = float(p_donor.float().sum()) - tot
    if tot <= 0:
        p[reach_receiver] = 1.0 / len(reach_receiver)
        return p, 1.0
    return p / tot, dropped


def donor_drop_matrix(p_donors, reaches, n_buckets):
    """(n, n) float: [a, b] = the mass of donor b's p that falls outside receiver a's reachable buckets (what carry_row
    drops when a takes b)."""
    R = torch.zeros(len(reaches), n_buckets, dtype=torch.float32)
    for a, reach in enumerate(reaches):
        if reach:
            R[a, reach] = 1.0
    P = p_donors.float()
    return P.sum(1)[None, :] - R @ P.T


def restricted_donors(drop, rng, max_drop):
    """perm[receiver] = donor under the restricted rule (PLAN/DT-012-T.md §1, item 2): each receiver draws its donor
    uniformly (with replacement) among the OTHER rows of its kind whose carried mass would lose at most `max_drop`
    (the admissible donors); a receiver with no admissible donor takes the other row that loses the least (ties: the
    lower index). Never the receiver itself. Returns (perm, n_fallback)."""
    n = drop.shape[0]; perm = []; n_fb = 0
    for a in range(n):
        adm = [b for b in range(n) if b != a and float(drop[a, b]) <= max_drop]
        if adm:
            perm.append(rng.choice(adm))
        else:
            n_fb += 1
            perm.append(min((b for b in range(n) if b != a), key=lambda b: (float(drop[a, b]), b)))
    return perm, n_fb


def t_shuffle_phase(ph, struct, rng_for, m_mode="permute", donors="restricted", max_drop=0.10):
    """One phase of T-shuffle: within each event kind (pool P1 / P2 / P2C), each event row takes (p, m, c) from another
    event row of the same kind (rng_for(kind) gives its random.Random); a kind with one event row keeps it.
    donors "all": a uniformly random cyclic permutation (Sattolo; the draft's rule, which can carry a donor whose
    attention sits mostly on buckets the receiver cannot see); "restricted" (default, the author's fix 2026-12-16):
    restricted_donors with `max_drop`. p is carried with carry_row onto the receiver's reachable buckets. m = the
    donor's (m_mode "permute", the plan's wording) or the carried p's mass on the receiver's region ("recompute").
    c = the donor's. Window rows keep the ranked p. Returns (record, stats)."""
    ev = check_layout(ph)
    rows = ph["rows"]
    p_old = ph["p"].float()
    p = p_old.clone(); m = ph["m"].float().clone(); c = ph["c"].float().clone()
    stats = {"moved": 0, "fixed_singletons": 0, "dropped_mass": [], "perm": {}, "fallback": 0}
    by_kind = {}
    for j, i in enumerate(ev):
        by_kind.setdefault(rows[i][1], []).append(j)
    for kind in sorted(by_kind):
        js = by_kind[kind]
        if len(js) < 2:
            stats["fixed_singletons"] += len(js); continue
        if donors == "all":
            perm = sattolo(len(js), rng_for(kind))
        elif donors == "restricted":
            drop = donor_drop_matrix(p_old[[ev[j] for j in js]], [struct[ev[j]][0] for j in js], p_old.shape[1])
            perm, n_fb = restricted_donors(drop, rng_for(kind), max_drop)
            stats["fallback"] += n_fb
        else:
            raise ValueError(f"donors {donors}")
        stats["perm"][kind] = perm
        for a, b in enumerate(perm):                 # receiver js[a] takes donor js[b]
            jr, jd = js[a], js[b]
            ir, id_ = ev[jr], ev[jd]
            p[ir], dropped = carry_row(p_old[id_], struct[ir][0])
            stats["dropped_mass"].append(dropped)
            c[jr] = ph["c"][jd].float()
            reg = struct[ir][1]
            m[jr] = ph["m"][jd].float() if m_mode == "permute" else (p[ir, reg].sum() if reg else p.new_zeros(()))
            stats["moved"] += 1
    return {**ph, "p": p.half(), "m": m, "c": c}, stats


# ------------------------------------------------------------------ teacher-side pools (T-equal, T-attn)
def t_equal_pools(raw, kinds=EVENT_KINDS):
    """The ranked event pools with equal weights (the same heads, 1 / n each); every other pool (the window's locus
    pool) kept, as DT-009's controls keep it."""
    out = dict(raw)
    for kind in kinds:
        if kind in raw:
            out[kind] = {h: 1.0 / len(raw[kind]) for h in raw[kind]}
    return out


def t_attn_pools(raw, ranking, kinds=EVENT_KINDS):
    """The event pools replaced by the top-n heads of a descriptive ranking ({kind: [head, ...] best first}), carrying
    the ranked pool's weight profile in rank order (the heaviest weight on the best head); n = the ranked pool's size;
    the locus pool kept."""
    out = dict(raw)
    for kind in kinds:
        if kind not in raw:
            continue
        n = len(raw[kind])
        heads = list(ranking[kind])[:n]
        if len(heads) < n or len(set(heads)) != n:
            raise ValueError(f"{kind}: the ranking holds {len(set(heads))} distinct heads, the pool needs {n}")
        out[kind] = dict(zip(heads, sorted(raw[kind].values(), reverse=True)))
    return out


def head_region_mass(rows, key_mask):
    """(H, Q): each head's attention mass on the region keys. rows (H, Q, K) causal attention, key_mask (Q, K) bool."""
    return torch.einsum("hqk,qk->hq", rows.float(), key_mask.to(rows.device, torch.float32))


def ranking_from_sums(sums, counts, n_layers, n_heads):
    """{kind: [head, ...]}: heads by descending mean region mass (sums[kind] (L, H) over counts[kind] event rows); ties
    by layer, then head (a total order, so the ranking is a function of the sums)."""
    out = {}
    for kind, S in sums.items():
        S = torch.as_tensor(S, dtype=torch.float64)
        if S.shape != (n_layers, n_heads):
            raise ValueError(f"{kind}: sums {tuple(S.shape)} for a {n_layers}x{n_heads} model")
        mean = S / max(int(counts[kind]), 1)
        cells = [(-float(mean[l, h]), l, h) for l in range(n_layers) for h in range(n_heads)]
        out[kind] = [f"L{l}H{h}" for _, l, h in sorted(cells)]
    return out


# ------------------------------------------------------------------ RandHeads-L (student side)
def layer_matched(w, n_heads, pool_seed, kind):
    """{head: weight} -> a random pool with the identical layer histogram and per-layer weight mass, no head shared with
    w: for each head of w in descending weight (ties by name), a head drawn uniformly from the SAME layer, excluding w's
    heads and the heads already drawn, with random.Random(pool_seed * 104729 + kind offset); it carries that head's weight
    (scripts/dt006/codiesp_lm_pool.py's rule, DT-006's layer-matched control)."""
    rng = random.Random(pool_seed * 104729 + KIND_OFFSET.get(kind, 0)); taken = set(w); out = {}
    for h, x in sorted(w.items(), key=lambda kv: (-kv[1], kv[0])):
        l, _ = M.parse_head(h)
        cands = [f"L{l}H{j}" for j in range(n_heads) if f"L{l}H{j}" not in taken]
        if not cands:
            raise ValueError(f"{kind}: layer {l} has no head left outside the ranked pool (use --lm-mode layers)")
        g = rng.choice(cands); taken.add(g); out[g] = x
    return out


def layers_pool(w, n_heads, pool_seed, kind):
    """{head: weight} -> the ranked pool's weight profile carried by len(w) heads drawn without replacement from the
    ranked pool's OWN layers, its heads excluded (DT-009's teacher-side random rule, precompute_targets.control_pools)."""
    rng = random.Random(pool_seed * 104729 + KIND_OFFSET.get(kind, 0))
    layers = sorted({M.parse_head(h)[0] for h in w})
    cand = [f"L{l}H{h}" for l in layers for h in range(n_heads) if f"L{l}H{h}" not in w]
    return dict(zip(rng.sample(cand, len(w)), sorted(w.values(), reverse=True)))


LM_MODES = ("layers_hist", "layers")


def resample_pool_t(w, sets, kind, mode, pool_seed, n_layers, n_heads, locus_kind=LOCUS):
    """mistill.mech.resample_pool with DT-012's two layer-restricted modes added. The old modes (random, bottom, uniform)
    are passed to resample_pool UNCHANGED, so every earlier pool reproduces bit for bit (mech.py is locked; the new
    modes live here and reach the trainer through --pool-file)."""
    if mode == "layers_hist":
        return layer_matched(w, n_heads, pool_seed, kind)
    if mode == "layers":
        return layers_pool(w, n_heads, pool_seed, kind)
    return M.resample_pool(w, sets, kind, mode, pool_seed, n_layers, n_heads, locus_kind=locus_kind)


def check_lm_pool(ranked, lm, n_layers, n_heads, mode):
    """The properties RandHeads-L must have, per kind; [] = pass."""
    bad = []
    if set(ranked) != set(lm):
        bad.append(f"kinds {sorted(lm)} vs {sorted(ranked)}")
    for kind, w in ranked.items():
        s = lm.get(kind, {})
        Lw = {M.parse_head(h)[0] for h in w}
        if len(s) != len(w): bad.append(f"{kind}: {len(s)} heads vs {len(w)}")
        if not {M.parse_head(h)[0] for h in s} <= Lw: bad.append(f"{kind}: a head outside the ranked pool's layers")
        if set(s) & set(w): bad.append(f"{kind}: {len(set(s) & set(w))} heads shared with the ranked pool")
        if sorted(s.values()) != sorted(w.values()): bad.append(f"{kind}: weight profile differs")
        if any(not (0 <= M.parse_head(h)[0] < n_layers and 0 <= M.parse_head(h)[1] < n_heads) for h in s):
            bad.append(f"{kind}: head outside {n_layers}x{n_heads}")
        if mode == "layers_hist":
            hist = lambda d: sorted(M.parse_head(h)[0] for h in d)
            if hist(s) != hist(w): bad.append(f"{kind}: layer histogram differs")
    return bad


# ------------------------------------------------------------------ set-level helpers
def note_files(ranked, shard=""):
    files = sorted(glob.glob(f"{ranked}/*.mech.pt"))
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        files = files[i::n]
    return files


def note_seed(seed, ex, phase, kind):
    """A process-independent random.Random per (seed, note, phase, kind) (a str seed is hashed by random's own sha512)."""
    return random.Random(f"dt012-tshuffle:{seed}:{ex}:{phase}:{kind}")


def write_config(ranked, out, extra):
    cfg = json.loads((Path(ranked) / "mech_config.json").read_text())
    cfg.update({"dt012_t": extra, "built_from": str(ranked), "built_from_mech_config_sha16": sha16(Path(ranked) / "mech_config.json")})
    (Path(out) / "mech_config.json").write_text(json.dumps(cfg, indent=1))
    ne = Path(ranked) / "no_events.json"
    if ne.exists():
        (Path(out) / "no_events.json").write_bytes(ne.read_bytes())


def build_cpu(a, variant):
    from transformers import AutoTokenizer
    from mistill.tasks import get_task
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.ranked) / "mech_config.json").read_text())
    task = get_task(cfg.get("task", "icd"))
    tok = AutoTokenizer.from_pretrained(a.tokenizer or cfg["model"])
    data, traces = Path(a.data), Path(a.traces)
    manifest = {json.loads(l)["example_id"]: json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()}
    params_f = out / "t_params.json"
    if variant == "even":
        if params_f.exists():
            params = json.loads(params_f.read_text())
        else:
            med = ranked_mass_medians(note_files(a.ranked))
            mass = ({k: med[k] for k in EVENT_KINDS} if a.even_mass == "per-pool"
                    else {k: (med["all"] if a.even_mass == "global" else float(a.even_mass)) for k in EVENT_KINDS})
            params = {"variant": "even", "even_mass": a.even_mass, "mass_by_pool": mass, "ranked_m_medians": med, "window": a.even_window}
            if not a.shard or a.shard.startswith("0/"):
                params_f.write_text(json.dumps(params, indent=1))
    elif variant == "const":
        if params_f.exists():
            params = json.loads(params_f.read_text())
        else:
            fs = note_files(a.ranked)
            medm, medc = ranked_mass_medians(fs), ranked_c_medians(fs)
            mass = {k: medm[k] for k in EVENT_KINDS}
            cc = {k: medc[k] for k in EVENT_KINDS}
            if any(not (v > 0) for v in cc.values()):
                print(f"FATAL: a pool's median c is not positive ({cc}): a constant c would not ask the heads to carry the margin"); return 1
            params = {"variant": "const", "mass_by_pool": mass, "c_by_pool": cc, "ranked_m_medians": medm, "ranked_c_medians": medc,
                      "window": "length", "spread": "in proportion to the reachable key count per bucket"}
            if not a.shard or a.shard.startswith("0/"):
                params_f.write_text(json.dumps(params, indent=1))
    else:
        params = {"variant": "shuffle", "seed": a.seed, "m_mode": a.shuffle_m, "window": "keep", "donors": a.donors, "max_drop": a.max_drop}
        if not params_f.exists():
            params_f.write_text(json.dumps(params, indent=1))
    log(f"T-{variant}: {json.dumps({k: v for k, v in params.items() if not k.startswith('ranked_')})}")
    files = note_files(a.ranked, a.shard)
    if a.limit:
        files = files[:a.limit]
    n_done = n_bad = 0; tot = {"moved": 0, "fixed_singletons": 0, "dropped": [], "fallback": 0}; worst = [0.0, 0.0]
    t0 = time.time()
    for f in files:
        name = os.path.basename(f); ex = name[: -len(".mech.pt")]
        if (out / name).exists():
            continue
        rec = torch.load(f, weights_only=False, map_location="cpu")
        m = manifest[ex]
        prompt = (data / ex / "prompt.txt").read_text()
        assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == m["prompt_sha256"][:16], "prompt hash differs from the manifest"
        trace = (traces / "examples" / ex / "trace.txt").read_text()
        _, coff, base_tb = note_inputs(rec, tok, prompt, trace, task, cfg.get("thinking", True))
        ev_list = mech_events(rec); prow = {ph: v["rows"] for ph, v in rec["phases"].items()}
        struct = row_structure(base_tb, coff, ev_list, prow, rec["n_base"])
        bad, wo, wd = structure_check(rec, struct)
        worst = [max(worst[0], wo), max(worst[1], wd)]
        if bad:
            n_bad += 1
            log(f"  STRUCTURE CHECK FAILED on a note ({bad} rows; worst outside {wo:.2e}, |dm| {wd:.2e}); not written")
            continue
        phases = {}
        counts = row_key_counts(base_tb, coff, ev_list, prow, rec["n_base"], {ph: v["p"].shape[1] for ph, v in rec["phases"].items()}) if variant == "const" else None
        for phase, ph in rec["phases"].items():
            if variant == "even":
                phases[phase] = t_even_phase(ph, struct[phase], params["mass_by_pool"], params["window"])
            elif variant == "const":
                phases[phase] = t_const_phase(ph, struct[phase], counts[phase], params["mass_by_pool"], params["c_by_pool"])
            else:
                phases[phase], st = t_shuffle_phase(ph, struct[phase], lambda kind, _p=phase: note_seed(a.seed, ex, _p, kind), a.shuffle_m,
                                                    params.get("donors", "all"), params.get("max_drop", 1.0))
                tot["moved"] += st["moved"]; tot["fixed_singletons"] += st["fixed_singletons"]; tot["dropped"] += st["dropped_mass"]
                tot["fallback"] += st["fallback"]
        new = {**rec, "phases": phases, "dt012_t": {"variant": variant, **{k: v for k, v in params.items() if not k.startswith("ranked_")}}}
        torch.save(new, out / f"{name}.tmp"); (out / f"{name}.tmp").rename(out / name)
        n_done += 1
        if n_done % 20 == 0:
            log(f"  {n_done}/{len(files)} ({time.time() - t0:.0f}s)")
    summ = {"written": n_done, "structure_failed": n_bad, "worst_outside_mass": worst[0], "worst_abs_dm": worst[1]}
    if variant == "shuffle":
        d = tot["dropped"]
        summ.update({"rows_moved": tot["moved"], "rows_fixed_singletons": tot["fixed_singletons"], "rows_fallback_donor": tot["fallback"],
                     "dropped_mass_median": float(torch.tensor(d).median()) if d else 0.0,
                     "dropped_mass_q90": float(torch.tensor(d).quantile(0.9)) if d else 0.0})
    log(f"T-{variant} shard {a.shard or 'all'}: {json.dumps(summ)}")
    (out / f"t_summary{('_' + a.shard.replace('/', 'of')) if a.shard else ''}.json").write_text(json.dumps(summ, indent=1))
    return 1 if n_bad else 0


def finish(a):
    """After every shard: the set must hold every note of the ranked set (no partial set trains a student, DT-009's
    splice rule), then mech_config.json (+ no_events.json) is written, which the launcher requires."""
    ids_r = {os.path.basename(f) for f in glob.glob(f"{a.ranked}/*.mech.pt")}
    ids_o = {os.path.basename(f) for f in glob.glob(f"{a.out}/*.mech.pt")}
    if ids_r != ids_o:
        print(f"FATAL: {len(ids_o)} of {len(ids_r)} notes ({len(ids_r - ids_o)} missing, {len(ids_o - ids_r)} extra)"); return 1
    params = json.loads((Path(a.out) / "t_params.json").read_text())
    write_config(a.ranked, a.out, params)
    print(f"finished: {len(ids_o)} notes, mech_config.json written ({params['variant']})"); return 0


def lm_pool(a):
    from train_student import student_pools
    out = Path(a.out)
    if out.exists():
        print(f"{out} exists -- a frozen pool is never redrawn"); return 2
    mc = json.loads(Path(a.model_config).read_text())
    nl, nh = int(mc["num_hidden_layers"]), int(mc["num_attention_heads"])
    ranked = student_pools(a.head_sets, a.locus_sets or "", a.k, a.tau_scale, "hd", a.pool_seed, nl, nh)
    sets = json.loads(Path(a.head_sets).read_text())
    lm = {kind: resample_pool_t(w, sets, kind, a.lm_mode, a.pool_seed, nl, nh) for kind, w in ranked.items()}
    bad = check_lm_pool(ranked, lm, nl, nh, a.lm_mode)
    if bad:
        print("self-check FAILED:", bad); return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"heads_mode": f"dt012_{a.lm_mode}", "pool_seed": a.pool_seed, "k": a.k, "tau_scale": a.tau_scale,
            "head_sets": str(a.head_sets), "head_sets_sha16": sha16(a.head_sets), "locus_sets": str(a.locus_sets or ""),
            "n_layers": nl, "n_heads": nh, "ranked_pools": ranked,
            "written_by": "scripts/dt012/build_t_targets.py lm-pool (before training)", "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out.write_text(json.dumps({"meta": meta, "pools": lm}, indent=1))
    for kind in lm:
        print(kind, len(lm[kind]), "heads in", len({M.parse_head(h)[0] for h in lm[kind]}), "layers (ranked:",
              len({M.parse_head(h)[0] for h in ranked[kind]}), "); overlap 0")
    print("self-check PASS ->", out); return 0


GUARDED = {"even": True, "shuffle": True, "const": True, "attn": True, "equal": False}


def guard(a):
    """DT-009's divergence guard (scripts/dt009/target_divergence.py, unchanged) against the ranked set, and its verdict
    under the Part T rule (guard_verdict). T-equal is not gated; its divergence is reported."""
    cmd = [sys.executable, str(ROOT / "scripts/dt009/target_divergence.py"), "--ranked", a.ranked, "--control", a.control,
           "--out", a.out, "--kl-floor", str(a.kl_floor)]
    if a.require_notes:
        cmd += ["--require-notes", str(a.require_notes)]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"GUARD NOT READ: target_divergence.py exited {rc}"); return 1
    res = json.loads(Path(a.out).read_text())
    verdict = guard_verdict(res, a.variant)
    res["dt012_t_guard"] = verdict
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"GUARD {verdict['verdict']} ({a.variant}): {verdict['why']}")
    return 0 if verdict["verdict"] in ("PASS", "REPORTED") else 1


def guard_verdict(res, variant):
    """PASS when the median KL(ranked || set) is at or above the floor at BOTH P2 and P2C. That is stricter than DT-009's
    reading, under which a set "barely differs" only when BOTH are below the floor (`barely_differs`, kept in the output):
    a set with one kind below the floor is near the ranked target there, so it does not pass here."""
    med = {k: res["pools"].get(k, {}).get("kl_q25_med_q75", [float("nan")] * 3)[1] for k in ("P2", "P2C")}
    floor = res.get("kl_floor", 0.05)
    if res.get("barely_differs") is None or any(v != v for v in med.values()):
        return {"verdict": "NOT READ", "why": f"no P2 / P2C rows: {med}", "median_kl": med}
    why = f"median KL P2 {med['P2']:.3f}, P2C {med['P2C']:.3f} vs floor {floor}; DT-009 barely_differs={res['barely_differs']}"
    if not GUARDED[variant]:
        return {"verdict": "REPORTED", "why": "T-equal is not gated; " + why, "median_kl": med}
    return {"verdict": "PASS" if all(v >= floor for v in med.values()) else "FAIL", "median_kl": med, "why": why}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("even", "shuffle", "const"):
        s = sub.add_parser(name)
        s.add_argument("--ranked", required=True); s.add_argument("--data", required=True); s.add_argument("--traces", required=True)
        s.add_argument("--tokenizer", default="", help="the teacher's tokenizer (default: the ranked set's mech_config model)")
        s.add_argument("--out", required=True); s.add_argument("--shard", default=""); s.add_argument("--limit", type=int, default=0)
        if name == "even":
            s.add_argument("--even-mass", default="per-pool", help="per-pool (the ranked set's median m per pool; default) | global (one median over every event row) | a number")
            s.add_argument("--even-window", choices=["even", "keep"], default="even", help="the P1 window rows: even (teacher-free) or the ranked p")
        elif name == "shuffle":
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--shuffle-m", choices=["permute", "recompute"], default="permute")
            s.add_argument("--donors", choices=["restricted", "all"], default="restricted",
                           help="restricted (default): donors whose carried mass loses at most --max-drop; all: the draft's cyclic permutation")
            s.add_argument("--max-drop", type=float, default=0.10)
    f = sub.add_parser("finish"); f.add_argument("--ranked", required=True); f.add_argument("--out", required=True)
    lp = sub.add_parser("lm-pool")
    lp.add_argument("--head-sets", required=True); lp.add_argument("--locus-sets", default="")
    lp.add_argument("--model-config", required=True, help="the student's config.json (layers, heads)")
    lp.add_argument("--k", type=int, default=40); lp.add_argument("--tau-scale", type=float, default=1.0)
    lp.add_argument("--pool-seed", type=int, default=0); lp.add_argument("--lm-mode", choices=LM_MODES, default="layers_hist")
    lp.add_argument("--out", required=True)
    g = sub.add_parser("guard")
    g.add_argument("--ranked", required=True); g.add_argument("--control", required=True)
    g.add_argument("--variant", choices=sorted(GUARDED), required=True); g.add_argument("--out", required=True)
    g.add_argument("--kl-floor", type=float, default=0.05); g.add_argument("--require-notes", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd in ("even", "shuffle", "const"):
        return build_cpu(a, a.cmd)
    return {"finish": finish, "lm-pool": lm_pool, "guard": guard}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
