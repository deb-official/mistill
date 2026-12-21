#!/usr/bin/env python3
"""DT-015 run C (PLAN/DT-015-PLACEBO-R6.md §2): the decision-token placebo target set.

The MISTILL target supervises the student's pooled attention at the teacher's DECISION positions (the token before each
code character, and the 8 prose tokens before each chapter letter). The placebo moves every one of those rows to a
NON-decision prose position of the same note and recomputes the teacher's pooled attention there, through the same head
pool, over the same bucket axis (the source event's own per-event buckets are carried), so that the only thing the
placebo removes is "at the decision tokens". It is trained with the attention term only (`--terms attn`), and its
matched reference is the attention-only arm at the decision positions (`SmolLM3-3B__mech_attn__s<seed>`).

Placement rule (fixed before any output; §2.1 of the plan):
  * a source event of kind K at teacher trace position q gets a placebo position q' (trace-relative token indices of
    the teacher) whose GROUP -- q' itself, the W = window tokens before it when K = P1 (the window rows), and q'+1 (the
    token whose output the row would predict) -- lies more than G tokens from every code-like token of the trace
    (CODE_RE matches, inventory or not);
  * q' must be a word start for the teacher AND for every student tokenizer listed (mech.decides_at at the placebo
    anchor, the anchor computed as mech.teacher_events computes one: the end of token q', whitespace skipped), so each
    student realizes the row at the same character;
  * among those, the eligible position NEAREST to q (ties: the earlier one) whose group shares no position with a group
    already placed in the note; events are placed in increasing q, P1 events first (their groups are the longest).
    When no free eligible position is left the nearest eligible one is reused (counted: `reused`).

Subcommands:
  stats  CPU. Availability of placebo positions per note for several G, from the stored ranked set + the notes (counts
         only), and the placement statistics at the chosen G (distance |q' − q|, reuse, student realization).
  pass   GPU (the teacher Qwen3-14B). Builds the placebo set: per note the placebo MechEvents, mistill.targets.build_plan,
         one teacher forward with AttentionCapture at the placebo rows, mistill.targets.phase_targets with
         terms ("attn",) through the ranked set's own pools (rebuilt from the head sets and checked equal to the ranked
         set's recorded pools). c is stored as zeros: the placebo is an attention-only target and the trainer wrapper
         (train_placebo.py) refuses any other terms.
  check  CPU. The finished set: 493 / 493 notes, rows per pool equal to the ranked set's, keys unique, every row's
         position a placebo position (not a ranked row position), the attention rows' divergence from the ranked rows
         (reported), mech_config.json flags.

Nothing here prints note text, token strings or example ids: counts, shapes and statistics only.

  python scripts/dt015/placebo.py stats --ranked $A/DT-001/targets_mech_dtk --data $D/data/mimic4/dtk --traces $A/TR-008 \\
      --tokenizer $D/models/Qwen3-14B --students $D/models/SmolLM3-3B --gaps 8,16,24,32 --out $A/DT-015/placebo_stats.json
  python scripts/dt015/placebo.py pass --ranked ... --data ... --traces ... --model $D/models/Qwen3-14B \\
      --students $D/models/SmolLM3-3B --gap 16 --out $A/DT-015/targets_mech_dtk_placebo [--shard i/n] [--limit n]
  python scripts/dt015/placebo.py check --ranked ... --placebo $A/DT-015/targets_mech_dtk_placebo --out $A/DT-015/placebo_check.json
"""
from __future__ import annotations

import argparse, bisect, glob, hashlib, json, os, sys, time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mistill import mech as M  # noqa: E402
from mistill.events import CODE_RE  # noqa: E402

PLACEBO_KEY = "dt015_placebo"
DEFAULT_GAP = 16
EVENT_KINDS = ("P1", "P2", "P2C")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------ pure placement logic (tested on CPU)
def code_tokens(trace, offsets):
    """Trace-relative indices of the tokens that overlap a CODE_RE match (any code-like string, inventory or not)."""
    spans = [(m.start(1), m.end(1)) for m in CODE_RE.finditer(trace)]
    out, j = set(), 0
    starts = [a for a, _ in offsets]
    for a, b in spans:
        i = max(bisect.bisect_right(starts, a) - 1, 0)
        while i < len(offsets) and offsets[i][0] < b:
            s, e = offsets[i]
            if e > a and s < b and e > s:
                out.add(i)
            i += 1
    return out


def anchor_after(trace, offsets, qr):
    """The canonical-style anchor of a row at trace token qr: where token qr ends, whitespace skipped (exactly
    mech.teacher_events' rule), as a trace-relative character offset; None past the end."""
    a = offsets[qr][1]
    while a < len(trace) and trace[a].isspace():
        a += 1
    return a if a < len(trace) else None


def realized(trace, offsets, anchor, min_q):
    """The token q of this tokenisation (trace-relative) that decides at `anchor` (mech.locate + mech.decides_at), or
    None when this tokenisation has no token boundary there; q must leave room for its window (q >= min_q)."""
    q = M.locate(offsets, anchor, 0)
    if q is None or q < min_q or not M.decides_at(offsets, q, anchor, trace):
        return None
    return q


def group_of(qr, kind, window):
    """The positions a placebo row group occupies: the event row, its window rows (P1) and the next token."""
    w = window if kind == "P1" else 0
    return list(range(qr - w, qr + 2))


def eligible_positions(trace, offsets, codes, kind, window, gap, students=()):
    """Sorted trace-relative positions qr that can carry a placebo group of `kind`: the group lies more than `gap`
    tokens from every code token, stays inside the trace, and the anchor after qr is a decision boundary for the
    teacher's tokenisation (qr itself) and for every student tokenisation in `students` [(offsets_s)] (with room for a
    window of `window` tokens on the student side for P1)."""
    n = len(offsets)
    w = window if kind == "P1" else 0
    code_sorted = sorted(codes)
    out = []
    for qr in range(w, n - 2):
        lo, hi = qr - w - gap, qr + 1 + gap
        i = bisect.bisect_left(code_sorted, lo)
        if i < len(code_sorted) and code_sorted[i] <= hi:
            continue
        a = anchor_after(trace, offsets, qr)
        if a is None or realized(trace, offsets, a, w) != qr:
            continue
        if any(realized(trace, so, a, w) is None for so in students):
            continue
        out.append(qr)
    return out


def place(sources, eligible, window):
    """Placebo positions for `sources` [(idx, kind, qr[, key])] (trace-relative teacher positions) from `eligible`
    {kind: sorted positions}. Returns ({idx: qr'}, stats). Rule (module docstring): P1 first, then increasing q; the
    nearest eligible position whose group is disjoint from the groups already placed (ties: the earlier position);
    when none is free, the nearest eligible one (reused) that holds no event with the same key -- (kind, code,
    mention_index), the row key without its anchor -- so that no two placebo rows share a target key (amendment
    2026-12-19, PLAN §7: the smoke found duplicate keys from reuse). A source without a key never conflicts."""
    used = set()
    held = {}                                     # placebo position -> keys of the events placed there
    out, dist, reused, missing, reused_ids = {}, [], 0, 0, []
    order = sorted(sources, key=lambda s: (0 if s[1] == "P1" else 1, s[2], s[0]))
    for src in order:
        idx, kind, qr = src[:3]
        key = src[3] if len(src) > 3 else None
        cand = eligible.get(kind, [])
        if not cand:
            missing += 1
            continue
        j = bisect.bisect_left(cand, qr)
        lo, hi = j - 1, j            # walk outwards: nearest first, the earlier position on a tie
        pick = None
        first = None
        while lo >= 0 or hi < len(cand):
            dl = qr - cand[lo] if lo >= 0 else None
            dh = cand[hi] - qr if hi < len(cand) else None
            if dh is None or (dl is not None and dl <= dh):
                c = cand[lo]; lo -= 1
            else:
                c = cand[hi]; hi += 1
            if first is None and (key is None or key not in held.get(c, ())):
                first = c
            if not (set(group_of(c, kind, window)) & used):
                pick = c
                break
        if pick is None:
            if first is None:
                missing += 1
                continue
            pick = first; reused += 1; reused_ids.append(idx)
        used.update(group_of(pick, kind, window))
        if key is not None:
            held.setdefault(pick, set()).add(key)
        out[idx] = pick
        dist.append(abs(pick - qr))
    return out, {"n": len(sources), "placed": len(out), "reused": reused, "missing": missing, "dist": dist,
                 "reused_ids": reused_ids}


def placebo_events(rec_events, positions, anchors, n_prompt):
    """The placebo events of one note: each placed source event (a stored ranked-set event dict) with its anchor moved
    to the placebo anchor (canonical coordinates) and its source anchor / position kept beside. kind, code,
    mention_index, char_index and the spans (so the per-event bucket axis) are the source event's."""
    out = []
    for i, e in enumerate(rec_events):
        if i not in positions:
            continue
        d = dict(e)
        d["source_anchor"], d["source_q"] = e["anchor"], e.get("q", -1)
        d["anchor"], d["q"] = int(anchors[i]), int(n_prompt + positions[i])
        out.append(d)
    return out


def as_mech_events(evs):
    return [M.MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"], char_index=e["char_index"],
                        anchor=e["anchor"], target_id=e["target_id"], competitor_ids=list(e["competitor_ids"]),
                        spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()}) for e in evs]


def group_sources(rec_events, n_prompt):
    """Amendment 3 (PLAN §7): the placement unit is a ROW-KEY GROUP -- the stored events sharing (kind, code,
    mention_index, anchor), whose rows share a target key and of which the trainer's align keeps the LAST row. A group
    moves as one to one placebo position, so the placebo set reproduces exactly the (student row, teacher row) pairs
    the attention-only arm trains on (the same multiplicity, the same last-row rule), at the placebo position.
    Returns (sources [(group id = first member, kind, qr, (kind, code, mention_index))], {group id: [member indices]})."""
    groups, order = {}, []
    for i, e in enumerate(rec_events):
        if e["kind"] not in EVENT_KINDS:
            continue
        k = (e["kind"], e["code"], e["mention_index"], e["anchor"])
        if k not in groups:
            groups[k] = []; order.append(k)
        groups[k].append(i)
    sources, members = [], {}
    for k in order:
        g = groups[k][0]
        q = {int(rec_events[i]["q"]) for i in groups[k]}
        assert len(q) == 1, "events with one key at different teacher positions"
        sources.append((g, k[0], q.pop() - n_prompt, k[:3]))
        members[g] = groups[k]
    return sources, members


def plan_note(trace, t_off, rec, students_off, window, gap):
    """Placement for one stored ranked record: (positions {event idx: qr'}, anchors {idx: trace-relative anchor},
    stats). t_off: the teacher's trace token offsets (trace-relative); students_off: [student trace offsets]."""
    codes = code_tokens(trace, t_off)
    elig = {k: eligible_positions(trace, t_off, codes, k, window, gap, students_off) for k in ("P1", "P2")}
    elig["P2C"] = elig["P2"]
    sources, members = group_sources(rec["events"], rec["n_prompt"])
    gpos, st = place(sources, elig, window)
    pos = {i: gpos[g] for g, ms in members.items() if g in gpos for i in ms}
    st.update({"groups": st["n"], "groups_placed": st["placed"], "groups_reused": st["reused"],
               "reused": sum(len(members[g]) for g in st.pop("reused_ids")),
               "missing": sum(len(m) for g, m in members.items() if g not in gpos),
               "n": sum(len(m) for m in members.values()),
               "placed": len(pos), "dist": [d for g, d in zip(gpos, st["dist"]) for _ in members[g]]})
    anchors = {i: anchor_after(trace, t_off, qr) for i, qr in pos.items()}
    st.update({"n_trace": len(t_off), "n_code_tokens": len(codes), "eligible_P1": len(elig["P1"]),
               "eligible_P2": len(elig["P2"])})
    return pos, anchors, st


# ------------------------------------------------------------------ inputs
def load_manifest(data):
    return {json.loads(l)["example_id"]: json.loads(l) for l in (Path(data) / "manifest.jsonl").read_text().splitlines()}


def note_text(ex, data, traces, manifest):
    m = manifest[ex]
    prompt = (Path(data) / ex / "prompt.txt").read_text()
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == m["prompt_sha256"][:16], "prompt hash differs from the manifest"
    return m, prompt, (Path(traces) / "examples" / ex / "trace.txt").read_text()


def trace_offsets(tok, trace):
    return [tuple(o) for o in tok(trace, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]


def ranked_files(ranked, shard="", limit=0):
    files = sorted(glob.glob(f"{ranked}/*.mech.pt"))
    if shard:
        i, n = (int(x) for x in shard.split("/")); files = files[i::n]
    return files[:limit] if limit else files


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return float(xs[min(int(q * (len(xs) - 1) + 0.5), len(xs) - 1)])


# ------------------------------------------------------------------ stats (CPU)
def cmd_stats(a):
    import torch
    from transformers import AutoTokenizer
    cfg = json.loads((Path(a.ranked) / "mech_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    stoks = [AutoTokenizer.from_pretrained(s) for s in a.students.split(",") if s]
    manifest = load_manifest(a.data)
    gaps = [int(x) for x in a.gaps.split(",")]
    agg = {g: {"notes": 0, "n": 0, "placed": 0, "reused": 0, "missing": 0, "dist": [], "elig_P1": [], "elig_P2": [],
               "events_per_note": []} for g in gaps}
    files = ranked_files(a.ranked, a.shard, a.limit)
    t0 = time.time()
    for n_done, f in enumerate(files, 1):
        rec = torch.load(f, weights_only=False, map_location="cpu")
        ex = os.path.basename(f)[: -len(".mech.pt")]
        _, prompt, trace = note_text(ex, a.data, a.traces, manifest)
        t_off = trace_offsets(tok, trace)
        n_tr = rec["n_tokens"] - rec["n_prompt"]
        if len(t_off) != n_tr:
            raise SystemExit(f"note {n_done}: trace token count {len(t_off)} differs from the record's {n_tr}")
        s_off = [trace_offsets(t, trace) for t in stoks]
        for g in gaps:
            _, _, st = plan_note(trace, t_off, rec, s_off, cfg["window"], g)
            A = agg[g]
            A["notes"] += 1; A["n"] += st["n"]; A["placed"] += st["placed"]; A["reused"] += st["reused"]
            A["missing"] += st["missing"]; A["dist"] += st["dist"]
            A["elig_P1"].append(st["eligible_P1"]); A["elig_P2"].append(st["eligible_P2"]); A["events_per_note"].append(st["n"])
        if n_done % 25 == 0 or n_done == len(files):
            log(f"  {n_done}/{len(files)} notes ({time.time() - t0:.0f}s)")
    res = {"window": cfg["window"], "students": [Path(s).name for s in a.students.split(",") if s], "by_gap": {}}
    for g, A in agg.items():
        res["by_gap"][str(g)] = {
            "notes": A["notes"], "events": A["n"], "placed": A["placed"], "missing": A["missing"],
            "reused_frac": A["reused"] / max(A["placed"], 1),
            "dist_median": pct(A["dist"], 0.5), "dist_p90": pct(A["dist"], 0.9),
            "eligible_P1_median": pct(A["elig_P1"], 0.5), "eligible_P2_median": pct(A["elig_P2"], 0.5),
            "events_per_note_median": pct(A["events_per_note"], 0.5),
            "notes_with_reuse": None}
        print(f"G={g:3d}: events {A['n']}, placed {A['placed']}, missing {A['missing']}, reused {A['reused']} "
              f"({A['reused'] / max(A['placed'], 1):.3f}); |q'-q| median {pct(A['dist'], 0.5)}, p90 {pct(A['dist'], 0.9)}; "
              f"eligible per note P1 {pct(A['elig_P1'], 0.5)}, P2 {pct(A['elig_P2'], 0.5)} (median)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


# ------------------------------------------------------------------ the teacher pass (GPU)
def cmd_pass(a):
    import torch
    from transformers import AutoTokenizer
    from attribute_heads import load_model
    from precompute_targets import build_pools, encode_sequence
    from mistill import targets as TG
    from mistill.attn_capture import AttentionCapture
    from mistill.buckets import token_bucket
    from mistill.tasks import get_task
    cfg = json.loads((Path(a.ranked) / "mech_config.json").read_text())
    task = get_task(cfg.get("task", "icd"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = ranked_files(a.ranked, a.shard)
    todo = [f for f in files if not (out / os.path.basename(f)).exists()]
    if a.limit:
        todo = todo[:a.limit]
    log(f"{len(files)} notes in the shard, {len(todo)} to do; gap {a.gap}, window {cfg['window']}")
    if not todo:
        return 0
    model, tok = load_model(a.model or cfg["model"], cfg["yarn_factor"])
    if TG.tokenizer_fingerprint(tok) != cfg["tok_fingerprint"]:
        print("FATAL: the teacher tokenizer differs from the ranked set's"); return 1
    stoks = [AutoTokenizer.from_pretrained(s) for s in a.students.split(",") if s]
    nl, nh = model.config.num_hidden_layers, model.config.num_attention_heads
    hs_path = a.head_sets or cfg["head_sets"]
    ls_path = a.locus_sets or cfg.get("locus_sets") or ""
    if sha16(hs_path) != cfg["head_sets_sha16"] or (ls_path and sha16(ls_path) != cfg.get("locus_sets_sha16")):
        print("FATAL: the teacher head sets differ from the ranked set's (sha16)"); return 1
    head_sets = json.loads(Path(hs_path).read_text())
    locus_sets = json.loads(Path(ls_path).read_text()) if ls_path else None
    pools, raw = build_pools(head_sets, locus_sets, cfg["k"], cfg["tau_scale"], nl, nh, device=model.device, task=task)
    if any(set(raw[k]) != set(cfg["pools"][k]) or any(abs(raw[k][h] - cfg["pools"][k][h]) > 1e-12 for h in raw[k]) for k in raw):
        print("FATAL: the pools rebuilt here differ from the ranked set's recorded pools"); return 1
    layers = sorted({l for p in pools.values() for l in p})
    meta = {**cfg, PLACEBO_KEY: {"gap": a.gap, "window": cfg["window"], "rule": "nearest free eligible position (PLAN/DT-015 §2.1)",
                                 "students": [Path(s).name for s in a.students.split(",") if s],
                                 "students_fingerprints": [TG.tokenizer_fingerprint(t) for t in stoks],
                                 "built_from": str(a.ranked), "terms_allowed": ["attn"], "c": "zeros (not a target)"}}
    (out / "mech_config.json").write_text(json.dumps(meta, indent=1))
    manifest = load_manifest(a.data)
    t0, n_bad = time.time(), 0
    for n_done, f in enumerate(todo, 1):
        name = os.path.basename(f); ex = name[: -len(".mech.pt")]
        rec = torch.load(f, weights_only=False, map_location="cpu")
        _, prompt, trace = note_text(ex, a.data, a.traces, manifest)
        ids, n_prompt, off, text = encode_sequence(tok, prompt, trace, cfg.get("thinking", True))
        if len(ids) != rec["n_tokens"] or n_prompt != rec["n_prompt"]:
            n_bad += 1; log("  sequence differs from the ranked record; note not written"); continue
        coff = TG.canonical_offsets(off, n_prompt, text, prompt)
        t_off = [(s - len(prompt), e - len(prompt)) for s, e in coff[n_prompt:]]
        s_off = [trace_offsets(t, trace) for t in stoks]
        pos, anc, st = plan_note(trace, t_off, rec, s_off, cfg["window"], a.gap)
        evs = placebo_events(rec["events"], pos, {i: len(prompt) + x for i, x in anc.items()}, n_prompt)
        buckets = task.build_buckets(prompt, trace)
        n_base = len(buckets)
        assert n_base == rec["n_base"], "bucket axis differs from the ranked record's"
        base_tb = torch.tensor(token_bucket(coff, buckets))
        plan = TG.build_plan(as_mech_events(evs), coff, text=prompt + trace, window=cfg["window"], lo=n_prompt,
                             phases=task.spec.loss_phases, phase_of=task.spec.phase_of, pool_of=task.spec.pool_of)
        if len(plan.events) != len(evs) or any(e.q != d["q"] for e, d in zip(plan.events, evs)):
            n_bad += 1; log("  a placebo event did not lay out at its placed position; note not written"); continue
        x = torch.tensor([ids], device=model.device)
        cap = AttentionCapture(model, layers=layers, query_positions=plan.all_positions())
        inner = getattr(model, "model", model)
        with cap.capturing(), torch.no_grad():
            inner(x)

        def att_fn(layer, positions):
            return cap.attention_rows(layer, positions)

        phases = {}
        for phase in task.spec.loss_phases:
            pt = TG.phase_targets(plan, phase, pools, att_fn, base_tb, coff, n_base, terms=("attn",))
            if pt is None:
                continue
            phases[phase] = {"p": pt.p.half().cpu(), "m": pt.m.float().cpu(), "c": torch.zeros_like(pt.m).float().cpu(),
                             "rows": [(r.pos, r.pool, r.ev, r.w) for r in plan.rows[phase]],
                             "keys": TG.row_keys(plan, phase)}
        cap.clear(); del cap, x
        r = {"phases": phases, "n_base": n_base, "n_buckets": n_base + len(M.EVENT_BUCKETS), "n_prompt": n_prompt,
             "n_tokens": len(ids), "events": evs, "example_id": ex,
             PLACEBO_KEY: {k: v for k, v in st.items() if k != "dist"} | {"dist_median": pct(st["dist"], 0.5)}}
        torch.save(r, out / f"{name}.tmp"); (out / f"{name}.tmp").rename(out / name)
        if n_done % 10 == 0 or n_done == len(todo):
            log(f"  {n_done}/{len(todo)} ({time.time() - t0:.0f}s); last note: {st['placed']}/{st['n']} placed, {st['reused']} reused")
    log(f"done; {n_bad} notes refused")
    return 1 if n_bad else 0


# ------------------------------------------------------------------ the finished set (CPU)
def kl_rows(p, q, eps=1e-8):
    return (p * ((p + eps).log() - (q + eps).log())).sum(-1)


def check_pair(rk, pl):
    """Per-note checks of a placebo record against its ranked record: (ok, stats)."""
    import torch
    st = {"rows": {}, "kl": [], "ok": True, "why": []}
    for ph, R in rk["phases"].items():
        P = pl["phases"].get(ph)
        if P is None:
            st["ok"] = False; st["why"].append(f"{ph} missing"); continue
        rp = [r[1] for r in R["rows"]]; pp = [r[1] for r in P["rows"]]
        for pool in sorted(set(rp) | set(pp)):
            st["rows"].setdefault(ph, {})[pool] = (rp.count(pool), pp.count(pool))
        ranked_pos = {int(r[0]) for r in R["rows"]}
        if any(int(r[0]) in ranked_pos for r in P["rows"]):
            st["ok"] = False; st["why"].append(f"{ph}: a placebo row sits on a ranked row position")
        # amendment 3: a row-key group moves whole, so the placebo repeats a key exactly as often as the ranked record
        # repeats its source key; a key shared by two groups (amendment 1 forbids it) would show as a larger count
        from collections import Counter
        if sorted(Counter(tuple(k) for k in P["keys"]).values()) != sorted(Counter(tuple(k) for k in R["keys"]).values()):
            st["ok"] = False; st["why"].append(f"{ph}: key multiplicities differ from the ranked record's")
        if float(P["c"].abs().sum()) != 0.0:
            st["ok"] = False; st["why"].append(f"{ph}: nonzero c")
        n = min(len(R["rows"]), len(P["rows"]))
        st["kl"] += kl_rows(R["p"][:n].float(), P["p"][:n].float()).tolist() if n else []
    return st


def cmd_check(a):
    import torch
    rk_files = {os.path.basename(f): f for f in glob.glob(f"{a.ranked}/*.mech.pt")}
    pl_files = {os.path.basename(f): f for f in glob.glob(f"{a.placebo}/*.mech.pt")}
    cfg = json.loads((Path(a.placebo) / "mech_config.json").read_text())
    res = {"notes_ranked": len(rk_files), "notes_placebo": len(pl_files), "config_flag": PLACEBO_KEY in cfg,
           "terms_allowed": cfg.get(PLACEBO_KEY, {}).get("terms_allowed"), "bad_notes": 0, "why": {}, "rows": {}, "kl": [],
           "reused": 0, "placed": 0}
    for name, f in sorted(pl_files.items()):
        if name not in rk_files:
            res["bad_notes"] += 1; continue
        rk = torch.load(rk_files[name], weights_only=False, map_location="cpu")
        pl = torch.load(f, weights_only=False, map_location="cpu")
        st = check_pair(rk, pl)
        res["bad_notes"] += 0 if st["ok"] else 1
        for w in st["why"]:
            res["why"][w.split(":")[0]] = res["why"].get(w.split(":")[0], 0) + 1
        for ph, d in st["rows"].items():
            for pool, (r, p) in d.items():
                acc = res["rows"].setdefault(f"{ph}/{pool}", [0, 0]); acc[0] += r; acc[1] += p
        res["kl"] += st["kl"]
        res["reused"] += pl.get(PLACEBO_KEY, {}).get("reused", 0); res["placed"] += pl.get(PLACEBO_KEY, {}).get("placed", 0)
    kl = res.pop("kl")
    res["kl_ranked_vs_placebo_median"] = pct(kl, 0.5)
    res["kl_ranked_vs_placebo_p10"] = pct(kl, 0.1)
    res["complete"] = res["notes_placebo"] == res["notes_ranked"] and res["bad_notes"] == 0
    res["rows_equal"] = all(r == p for r, p in res["rows"].values())
    res["verdict"] = "PASS" if res["complete"] and res["config_flag"] and res["terms_allowed"] == ["attn"] else "FAIL"
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0 if res["verdict"] == "PASS" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    for p in (s,):
        p.add_argument("--ranked", required=True); p.add_argument("--data", required=True); p.add_argument("--traces", required=True)
        p.add_argument("--tokenizer", required=True); p.add_argument("--students", default="")
        p.add_argument("--gaps", default="8,16,24,32"); p.add_argument("--shard", default=""); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--out", default="")
    g = sub.add_parser("pass")
    g.add_argument("--ranked", required=True); g.add_argument("--data", required=True); g.add_argument("--traces", required=True)
    g.add_argument("--model", default=""); g.add_argument("--students", default="")
    g.add_argument("--head-sets", default=""); g.add_argument("--locus-sets", default="")
    g.add_argument("--gap", type=int, default=DEFAULT_GAP); g.add_argument("--out", required=True)
    g.add_argument("--shard", default=""); g.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("check")
    c.add_argument("--ranked", required=True); c.add_argument("--placebo", required=True); c.add_argument("--out", default="")
    a = ap.parse_args(argv)
    return {"stats": cmd_stats, "pass": cmd_pass, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
