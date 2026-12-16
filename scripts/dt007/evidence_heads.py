#!/usr/bin/env python3
"""DT-007 Stage B (PLAN/DT-007-EXPLAIN.md §4, pre-registered 2026-11-01 before any output): do the supervised heads point at the
CodiEsp-X gold evidence? One model (an arm or the teacher) on one batch, TEACHER-FORCED on the teacher's traces, so every arm reads the
identical sequence. Numbers and code strings only; no text is printed or stored.

Events: the codiesp adapter's extractor (task.extract_events) on the teacher's trace, site `trace`, whose code is a gold code of the
document with >= 1 X span (DIAGNOSTICO rows with valid offsets -- evidence_follow.evidence_index's parsing, offsets kept). Query
positions: P1 -> the loss's window, mech.window_positions(q, 8, n_prompt), and the event q; P2C -> q; P2 -> q for a seeded subset of
<= --max-p2 per input (seed = the input id's last 4 bytes + 1, the read side's convention).
Pools, each applied as the loss applies it (sum_h w_h * attention row, weights summing to 1):
  sup      train_student.student_pools on HD-S-Qwen3-4B/head_sets_contrast.json (k 40, tau 1.0, heads hd; the window reads the
           LOCUS pool = the P1 pool, the trainer's fallback) -- the MIMIC MISTILL students' supervised pool, the same in every arm
  trained  the arm's own training pool, rebuilt from its config.json, when its heads are not `hd` (RandHeads)
  own      the arm's CodiEsp ranking (mech.head_pool, k 40, tau 1.0; the window reads its P1 pool)
  random   40 heads uniform over the model's heads (numpy default_rng(0)), uniform weights
  teacher  the targets' own pools (DT-001/targets_mech_dtk/mech_config.json: P1, P2, P2C, locus = the prose-time set)
Key categories (token sets; char overlap): the case text (doc), gold = tokens overlapping the event code's X spans, gwin = tokens of the
adapter's 32-word note buckets overlapping those spans (contains gold), other = tokens of the document's other evidenced codes' spans
(not this code's), line = the code's own candidate line, cand = every candidate line, instr, and the trace before the position.
Per event and pool the masses on each category (summed over the window's positions for role `window`) and the token counts are stored;
the reader (evidence_heads_read.py) forms the shares and lifts. Mapping check: the prompt's document must equal the raw document and
every mapped span's characters must match; a mismatch is counted and the input is skipped (the read refuses a batch with any).

  python scripts/dt007/evidence_heads.py --arm Qwen3-4B__mech__s0 --model $A/DT-001/runs/Qwen3-4B__mech__s0/final \
      --data $D/data/codiesp/screen/conf --run-dir $A/DT-005/codiesp/TR-conf --raw $D/data/codiesp/raw --split dev \
      --sup-sets $A/HD-S-Qwen3-4B/head_sets_contrast.json --own-sets $A/DT-006/codiesp/transfer/Qwen3-4B__mech__s0/HD-rank-b0/head_sets_contrast_trace.json \
      --run-config $A/DT-001/runs/Qwen3-4B__mech__s0/config.json --out $A/DT-007/B/Qwen3-4B__mech__s0/conf
"""
import argparse, json, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp")); sys.path.insert(0, str(HERE.parents[2] / "src"))
from codiesp_io import norm_code, read_text, read_X                     # noqa: E402

WINDOW = 8                      # the targets' window (DT-001/targets_mech_dtk/mech_config.json "window": 8)
K_POOL, TAU = 40, 1.0
N_RANDOM = 40
ROLE_KIND = {"window": "locus", "P1": "P1", "P2C": "P2C", "P2": "P2"}   # which pool kind each query role reads (targets.POOL_OF + LOCUS)
OWN_KIND = {"locus": "P1"}                                               # the own / random pools have no locus kind: the window reads P1
CATS = ("all", "doc", "gold", "gwin", "other", "line", "cand", "instr", "trace")


# ------------------------------------------------------------------ pure helpers (tested without a model)
def gold_spans(raw, split):
    """(doc, CODE) -> [(a, b)]: DIAGNOSTICO rows' offset spans, valid by evidence_follow.evidence_index's rule (0 <= a < b <= len)."""
    spans, texts = defaultdict(list), {}
    for doc, label, code, term, pos in read_X(raw, split):
        if label != "DIAGNOSTICO" or not pos.strip():
            continue
        if doc not in texts:
            texts[doc] = read_text(raw, split, doc)
        for sp in pos.split(";"):
            ab = sp.split()
            if len(ab) == 2 and ab[0].isdigit() and ab[1].isdigit():
                a, b = int(ab[0]), int(ab[1])
                if 0 <= a < b <= len(texts[doc]) and (a, b) not in spans[(doc, code)]:
                    spans[(doc, code)].append((a, b))
    return spans


def toks_in(S, E, a, b):
    """indices of tokens whose [S, E) overlaps [a, b)."""
    return np.nonzero((S < b) & (E > a))[0]


def union(*arrs):
    arrs = [a for a in arrs if len(a)]
    return np.unique(np.concatenate(arrs)) if arrs else np.zeros(0, dtype=np.int64)


def category_index(offs, p0, sp, note_buckets, code_spans):
    """Static and per-code token index arrays over the prompt tokens. offs: [(s, e)] in chat-text coordinates; p0: the prompt's offset
    in that text; sp: task.spans_from_prompt(prompt); note_buckets: [(start, end)] in prompt coordinates; code_spans: {CODE: [(a, b)]}
    in raw-document coordinates (the document starts at sp['doc'][0])."""
    S = np.array([o[0] for o in offs]); E = np.array([o[1] for o in offs])
    d0, d1 = sp["doc"]
    stat = {"doc": toks_in(S, E, p0 + d0, p0 + d1), "instr": toks_in(S, E, p0 + sp["instr"][0], p0 + sp["instr"][1]),
            "cand": union(*[toks_in(S, E, p0 + s, p0 + e) for s, e in sp["line"].values()])}
    gold = {c: union(*[toks_in(S, E, p0 + d0 + a, p0 + d0 + b) for a, b in v]) for c, v in code_spans.items()}
    gwin = {}
    for c, v in code_spans.items():
        ws = [(s, e) for s, e in note_buckets if any(d0 + a < e and d0 + b > s for a, b in v)]
        gwin[c] = union(*[toks_in(S, E, p0 + s, p0 + e) for s, e in ws])
    other = {c: np.setdiff1d(union(*[gold[o] for o in code_spans if o != c]), gold[c]) for c in code_spans}
    line = {c: (toks_in(S, E, p0 + sp["line"][c][0], p0 + sp["line"][c][1]) if c in sp["line"] else np.zeros(0, dtype=np.int64)) for c in code_spans}
    return stat, {"gold": gold, "gwin": gwin, "other": other, "line": line}


def select_events(events, evidenced, ex, max_p2):
    """Evidenced trace-site events: every P1 and P2C, a seeded subset of P2 (the read side's seeding)."""
    ev = [e for e in events if e.kind in ("P1", "P2", "P2C") and (getattr(e, "site", "") or "") == "trace" and e.code in evidenced]
    p2 = [e for e in ev if e.kind == "P2"]
    if len(p2) > max_p2:
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 1)
        keep = {id(p2[i]) for i in sorted(rng.choice(len(p2), size=max_p2, replace=False))}
        ev = [e for e in ev if e.kind != "P2" or id(e) in keep]
    return ev


def queries(sel, n_prompt, window_fn, w=WINDOW):
    """[(event index, role, [absolute positions])]: P1 -> ('window', the loss's positions) and ('P1', [q]); P2C / P2 -> (kind, [q])."""
    out = []
    for i, e in enumerate(sel):
        qa = n_prompt + e.q
        if e.kind == "P1":
            wp = window_fn(qa, w, n_prompt)
            if wp:
                out.append((i, "window", wp))
        out.append((i, e.kind, [qa]))
    return out


def head_label(i, H):
    return f"L{i // H}H{i % H}"


def random_pool(L, H, n=N_RANDOM, seed=0):
    idx = np.random.default_rng(seed).choice(L * H, size=n, replace=False)
    return {head_label(int(i), H): 1.0 / n for i in sorted(idx)}


def pool_matrix(pool, L, H):
    """{'L{l}H{h}': w} -> (L, H) float array (weights normalised to sum 1)."""
    W = np.zeros((L, H))
    for k, w in pool.items():
        l, h = k[1:].split("H"); W[int(l), int(h)] += float(w)
    s = W.sum()
    return W / s if s > 0 else W


def masses(row, stat, per, code, n_prompt, p):
    """Masses of one (pooled) attention row at absolute position p over the categories of one event's code."""
    def m(ix):
        return float(row[ix].sum()) if len(ix) else 0.0
    return {"all": float(row[: p + 1].sum()), "doc": m(stat["doc"]), "gold": m(per["gold"][code]), "gwin": m(per["gwin"][code]),
            "other": m(per["other"][code]), "line": m(per["line"][code]), "cand": m(stat["cand"]), "instr": m(stat["instr"]),
            "trace": float(row[n_prompt:p].sum()) if p > n_prompt else 0.0}


# ------------------------------------------------------------------ the pass
def build_pools(args, L, H):
    """{panel: {kind: {head: w}}} for this model."""
    import train_student                                                  # noqa: E402  (the trainer's own pool builder)
    from mistill import mech as M                                         # noqa: E402
    pools = {}
    if args.teacher_config:
        pools["teacher"] = json.loads(Path(args.teacher_config).read_text())["pools"]
    else:
        pools["sup"] = train_student.student_pools(args.sup_sets, None, K_POOL, TAU, "hd", None, L, H, log=lambda *a, **k: None)
        if args.run_config:
            cfg = json.loads(Path(args.run_config).read_text()); c = cfg.get("args", cfg)
            if c.get("arm") == "mech" and c.get("heads", "hd") != "hd" and "pool_seed" not in c and "pools" not in cfg:
                # Runs trained before the pool seed was recorded (Sep 2026): that trainer drew the random heads with Python's
                # salted hash(kind) and no PYTHONHASHSEED, and stored no pool, so the pool cannot be rebuilt. The trained-pool
                # panel is omitted for them (DT-011 amendment 2); every other panel is computed.
                print(f"[evidence_heads] trained pool not reconstructible for {args.run_config} (no pool_seed, no stored pools): panel omitted")
            elif c.get("arm") == "mech" and c.get("heads", "hd") != "hd":
                pools["trained"] = train_student.student_pools(args.sup_sets, None, int(c.get("k", K_POOL)), float(c.get("tau_scale", TAU)),
                                                               c["heads"], c.get("pool_seed"), L, H, log=lambda *a, **k: None)
        if args.own_sets and Path(args.own_sets).exists():
            sets = json.loads(Path(args.own_sets).read_text())
            pools["own"] = {kd: M.head_pool(sets, kd, k=K_POOL, tau_scale=TAU) for kd in ("P1", "P2", "P2C")}
    r = random_pool(L, H)
    pools["random"] = {kd: r for kd in ("P1", "P2", "P2C")}
    return pools


def kind_for(pools, panel, role):
    kd = ROLE_KIND[role]
    return kd if kd in pools[panel] else OWN_KIND.get(kd, kd)


def run(args):
    import torch
    from attribute_heads import build_sequence, load_model, log            # noqa: E402
    from mistill.attn_capture import AttentionCapture                       # noqa: E402
    from mistill.mech import window_positions                               # noqa: E402
    from mistill.tasks import get_task                                      # noqa: E402
    torch.backends.cuda.enable_cudnn_sdp(False)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    task = get_task("codiesp"); data, rund = Path(args.data), Path(args.run_dir)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if (rund / "examples" / m["example_id"] / "trace.txt").exists()]
    todo = [m for m in man if not (out / f"{m['example_id']}.json").exists()][: args.limit or None]
    log(f"evidence heads: {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")
    if not todo:
        return 0
    spans = gold_spans(args.raw, args.split)
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    pools = build_pools(args, L, H)
    W = {(pn, kd): torch.as_tensor(pool_matrix(pk[kd], L, H), dtype=torch.float32, device=model.device) for pn, pk in pools.items() for kd in pk}
    layers = sorted({l for (pn, kd), w in W.items() for l in range(L) if float(w[l].sum()) > 0})
    meta = {"arm": args.arm, "model": args.model, "batch": data.name, "run_dir": str(rund), "yarn_factor": args.yarn_factor, "window": WINDOW, "k": K_POOL,
            "tau": TAU, "pools": pools, "layers": layers, "n_layers": L, "n_heads": H, "rule": "PLAN/DT-007-EXPLAIN.md §4 (pre-registered 2026-11-01)",
            "commit": subprocess.run(["git", "-C", str(HERE.parents[2]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps(meta, indent=1))
    inv = task.load_inventory(data, tok)
    t_run = time.time()
    for m in todo:
        if args.stop_after and time.time() - t_run > args.stop_after:
            log("wall budget spent; rerun to resume"); return 0
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (rund / "examples" / ex / "trace.txt").read_text()
        doc = m.get("source_id") or ex.split("_", 1)[1]
        gold = {norm_code(c) for c in (m["gold"]["codes"] if isinstance(m["gold"], dict) else m["gold"])}
        code_spans = {c: spans[(doc, c)] for c in sorted(gold) if spans.get((doc, c))}
        sp = task.spans_from_prompt(prompt); d0, d1 = sp["doc"]; raw_doc = read_text(args.raw, args.split, doc)
        n_spans = sum(len(v) for v in code_spans.values())
        n_ok = sum(prompt[d0 + a:d0 + b] == raw_doc[a:b] for v in code_spans.values() for a, b in v)
        mapping = {"doc_equal": prompt[d0:d1] == raw_doc, "n_spans": n_spans, "n_ok": n_ok}
        rec = {"input": ex, "doc": doc, "mapping": mapping, "n_gold": len(gold), "n_evidenced_codes": len(code_spans)}
        if not mapping["doc_equal"] or n_ok != n_spans:
            rec["skipped"] = "mapping mismatch"; (out / f"{ex}.json").write_text(json.dumps(rec)); log(f"{ex}: MAPPING MISMATCH -- skipped"); continue
        ctx = task.example_context(inv, ex)
        events, _ = task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
        sel = select_events(events, set(code_spans), ex, args.max_p2)
        ids, n_prompt = build_sequence(tok, prompt, trace)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        p0 = text.index(prompt)
        notes = [(b.start, b.end) for b in task.build_buckets(prompt, trace) if b.kind == "note"]
        stat, per = category_index(enc["offset_mapping"], p0, sp, notes, code_spans)
        qs = queries(sel, n_prompt, window_positions)
        rec.update({"n_prompt": n_prompt, "T": int(ids.shape[1]), "n_events": {k: sum(e.kind == k for e in sel) for k in ("P1", "P2C", "P2")},
                    "n_doc_tokens": int(len(stat["doc"])), "events": []})
        if not qs:
            rec["seconds"] = round(time.time() - t0, 1); (out / f"{ex}.json").write_text(json.dumps(rec)); continue
        positions = sorted({p for _, _, ps in qs for p in ps}); pidx = {p: i for i, p in enumerate(positions)}
        need = defaultdict(set)                                            # (panel, kind) -> positions that read it
        for _, role, ps in qs:
            for pn in pools:
                need[(pn, kind_for(pools, pn, role))].update(ps)
        need = {k: sorted(v) for k, v in need.items()}
        pooled = {k: torch.zeros((len(v), ids.shape[1]), dtype=torch.float32, device=model.device) for k, v in need.items()}
        sel_idx = {k: torch.as_tensor([pidx[p] for p in v], device=model.device) for k, v in need.items()}
        cap = AttentionCapture(model, layers=layers, query_positions=positions)
        with torch.no_grad(), cap.capturing():
            model(input_ids=ids.to(model.device), logits_to_keep=1)
        for l in layers:
            rows = cap.attention_rows(l, positions, device=model.device)        # (H, Q, K) fp32
            for k, ix in sel_idx.items():
                w = W[k][l]
                if float(w.sum()) > 0:
                    pooled[k] += torch.einsum("h,hqk->qk", w, rows[:, ix, :])
            del rows
        cap.clear(); del cap
        prow = {k: {p: pooled[k][j] for j, p in enumerate(v)} for k, v in need.items()}
        to_t = lambda a: torch.as_tensor(a, device=model.device, dtype=torch.long)
        stat_t = {k: to_t(v) for k, v in stat.items()}; per_t = {g: {c: to_t(v) for c, v in d.items()} for g, d in per.items()}
        for i, role, ps in qs:
            e = sel[i]
            r = {"kind": e.kind, "role": role, "code": e.code, "q": int(e.q), "n_pos": len(ps),
                 "n": {"doc": int(len(stat["doc"])), "gold": int(len(per["gold"][e.code])), "gwin": int(len(per["gwin"][e.code])),
                       "other": int(len(per["other"][e.code])), "line": int(len(per["line"][e.code]))}, "mass": {}}
            for pn in pools:
                kd = kind_for(pools, pn, role); acc = defaultdict(float)
                for p in ps:
                    for c, v in masses(prow[(pn, kd)][p], stat_t, per_t, e.code, n_prompt, p).items():
                        acc[c] += v
                r["mass"][pn] = {c: round(acc[c], 7) for c in CATS}
            rec["events"].append(r)
        rec["seconds"] = round(time.time() - t0, 1)
        tmp = out / f"{ex}.json.tmp"; tmp.write_text(json.dumps(rec)); tmp.replace(out / f"{ex}.json")
        del pooled, prow
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"{ex}: {len(sel)} events ({rec['n_events']}), {len(positions)} positions, {len(layers)} layers, {rec['seconds']}s")
    n_done = sum(1 for m in man if (out / f"{m['example_id']}.json").exists())
    if n_done == len(man):
        (out / "DONE").write_text(f"{n_done}\n")
    log(f"done: {n_done} / {len(man)}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True, help="the TEACHER's packed traces for the batch"); ap.add_argument("--raw", required=True)
    ap.add_argument("--split", default="dev"); ap.add_argument("--out", required=True)
    ap.add_argument("--sup-sets", default="", help="HD-S-Qwen3-4B/head_sets_contrast.json (students)")
    ap.add_argument("--own-sets", default="", help="the arm's CodiEsp ranking (optional)"); ap.add_argument("--run-config", default="", help="the arm's training config.json")
    ap.add_argument("--teacher-config", default="", help="DT-001/targets_mech_dtk/mech_config.json -> the teacher's pools (teacher run)")
    ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--max-p2", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stop-after", type=float, default=0.0)
    a = ap.parse_args()
    assert a.teacher_config or a.sup_sets, "a student run needs --sup-sets; the teacher run needs --teacher-config"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
