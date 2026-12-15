#!/usr/bin/env python3
"""DT-011-USE Part A (PLAN/DT-011-USE.md §2): evidence localization by a model's own heads. One model on one corpus,
TEACHER-FORCED on the teacher's traces (every arm reads the identical sequence). Numbers and code strings only; no text is
printed or stored.

DT-007's Stage B / E instrument, with its helpers imported unchanged (EH.build_pools, kind_for, pool_matrix, category_index,
select_events, queries, WINDOW, K_POOL, TAU; for MDACE also mdace_io.regions / load_evidence / mapping / tag_sites and
mdace_evidence_heads.build_pools, which adds `own_cx`). What it adds:
  * per event and pool, the pooled attention mass on EVERY note window (the adapter's 32-word note buckets), summed over the
    role's positions, instead of category totals; plus the indices of the windows that are gold for the event's code (a window
    overlapping one of the code's gold spans: category_index's `gwin` rule, kept per window);
  * an `allheads` pool (every head of every layer, uniform) when --all-heads;
  * BM25 (k1 1.2, b 0.75) between the code's own candidate line and each window, once per (input, code), on the cluster;
  * --grad: gradient x input, |dm/dx . x| summed per window, m = the P1 margin of the event's chapter letter at the event
    position, on the FIRST P1 event of each evidenced code (the §2 item 5 baseline; amendment-free restriction stated in the plan).

  python scripts/dt011/use_localize.py --corpus mdace --arm Qwen3-4B__mech__s0 --model $A/DT-001/runs/Qwen3-4B__mech__s0/final \
      --data $D/data/mimic3/mdace/k --run-dir $A/DT-007/E/teacher/GEN-mdace --sup-sets $A/HD-S-Qwen3-4B/head_sets_contrast.json \
      --own-sets $A/HD-S-Qwen3-4B__mech__s0/head_sets_contrast.json --run-config $A/DT-001/runs/Qwen3-4B__mech__s0/config.json \
      --out $A/DT-011/USE/A/Qwen3-4B__mech__s0/mdace
"""
import argparse, json, math, re, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
for p in (HERE.parents[1] / "dt007", HERE.parents[1], HERE.parents[1] / "dt005" / "codiesp", HERE.parents[2] / "src"):
    sys.path.insert(0, str(p))
import evidence_heads as EH                                                # noqa: E402  (locked DT-007 helpers, unchanged)

RULE = "PLAN/DT-011-USE.md §2"
WORD = re.compile(r"[a-z0-9]{2,}")


# ------------------------------------------------------------------ pure helpers (tested without a model)
def window_token_ids(offs, p0, windows):
    """(n_tokens,) int array: the index of the note window each prompt token falls in (by its start), -1 elsewhere."""
    S = np.array([o[0] for o in offs]); E = np.array([o[1] for o in offs])
    wid = np.full(len(offs), -1, dtype=np.int64)
    for j, (s, e) in enumerate(windows):
        wid[(S >= p0 + s) & (S < p0 + e) & (E > S)] = j
    return wid


def gold_windows(windows, d0, spans):
    """Indices of the windows (prompt coordinates) that overlap a gold span (document coordinates): category_index's gwin rule."""
    return [j for j, (s, e) in enumerate(windows) if any(d0 + a < e and d0 + b > s for a, b in spans)]


def bm25(query, docs, k1=1.2, b=0.75):
    """BM25 of one query against each doc; document frequencies over `docs` themselves."""
    toks = [WORD.findall(d.lower()) for d in docs]
    q = WORD.findall(query.lower())
    N = len(toks); avg = (sum(map(len, toks)) / N) if N else 0.0
    df = Counter(t for d in toks for t in set(d))
    out = []
    for d in toks:
        tf = Counter(d); s = 0.0
        for t in set(q):
            if tf[t]:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / (avg or 1)))
        out.append(round(s, 6))
    return out


def average_precision(scores, gold):
    """AP of the gold indices in descending score order (ties: lower index first). None if no ranking can be scored."""
    n, g = len(scores), set(gold)
    if not g or len(g) >= n:
        return None
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    hits, s = 0, 0.0
    for r, i in enumerate(order, 1):
        if i in g:
            hits += 1; s += hits / r
    return s / len(g)


def recall_at(scores, gold, k=3):
    n, g = len(scores), set(gold)
    if not g or len(g) >= n:
        return None
    order = sorted(range(n), key=lambda i: (-scores[i], i))[:k]
    return len(g & set(order)) / min(k, len(g))


def random_ap(n, n_gold):
    """Expected AP of a uniformly random order: (1/G) sum_{i=1..G} E[i / rank_i] -- computed exactly by the hypergeometric sum."""
    if not n_gold or n_gold >= n:
        return None
    G = n_gold; tot = 0.0
    for r in range(1, n + 1):                      # P(position r is gold) * E[precision at r | gold at r]
        tot += (G / n) * (1 + (G - 1) * (r - 1) / (n - 1)) / r
    return tot / G


# ------------------------------------------------------------------ corpus adapters
class Corpus:
    def __init__(self, name, args):
        from mistill.tasks import get_task                                  # noqa: E402
        self.name = name
        if name == "mdace":
            import mdace_io as MI                                           # noqa: E402
            self.MI = MI; self.task = get_task("icd"); self.spans = MI.load_evidence(args.data)
        else:
            from codiesp_io import read_text                                # noqa: E402
            self.read_text = read_text; self.task = get_task("codiesp")
            self.spans = EH.gold_spans(args.raw, args.split); self.raw, self.split = args.raw, args.split

    def example(self, data, m, prompt):
        """-> (code_spans, regions, mapping, doc)"""
        ex = m["example_id"]; doc = m.get("source_id") or ex.split("_", 1)[1]
        if self.name == "mdace":
            note = (data / ex / "note.txt").read_text()
            code_spans = {c: self.spans[ex][c] for c in sorted(set(m["gold"])) if self.spans.get(ex, {}).get(c)}
            sp = self.MI.regions(prompt)
            return code_spans, sp, self.MI.mapping(prompt, note, code_spans, sp), doc
        from codiesp_io import norm_code                                    # noqa: E402
        gold = {norm_code(c) for c in (m["gold"]["codes"] if isinstance(m["gold"], dict) else m["gold"])}
        code_spans = {c: self.spans[(doc, c)] for c in sorted(gold) if self.spans.get((doc, c))}
        sp = self.task.spans_from_prompt(prompt); d0, d1 = sp["doc"]; raw_doc = self.read_text(self.raw, self.split, doc)
        n_spans = sum(len(v) for v in code_spans.values())
        n_ok = sum(prompt[d0 + a:d0 + b] == raw_doc[a:b] for v in code_spans.values() for a, b in v)
        return code_spans, sp, {"doc_equal": prompt[d0:d1] == raw_doc, "n_spans": n_spans, "n_ok": n_ok}, doc

    def events(self, trace, tok, ctx, m, ex):
        events, _ = self.task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
        if self.name == "mdace":
            self.MI.tag_sites(events, trace, tok)
        return events


def build_pools(args, L, H):
    if args.corpus == "mdace":
        import mdace_evidence_heads as ME                                   # noqa: E402
        pools = ME.build_pools(args, L, H)
    else:
        pools = EH.build_pools(args, L, H)
    if args.all_heads:
        u = {f"L{l}H{h}": 1.0 / (L * H) for l in range(L) for h in range(H)}
        pools["allheads"] = {kd: u for kd in ("P1", "P2", "P2C")}
    return pools


# ------------------------------------------------------------------ the pass
def grad_x_input(model, ids, qa, target, comps, wid_t, n_win):
    """|dm/dx . x| summed per window, m = logit(target) - logsumexp(logits[comps]) at absolute position qa."""
    import torch
    # Activations of a ~30k-token prompt over every layer do not fit without recomputation: HF checkpoints layers only in train
    # mode, and these models have no dropout (attention_dropout 0.0), so train mode changes nothing but the recomputation.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
    emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    try:
        with torch.enable_grad():
            h = model.model(inputs_embeds=emb[:, : qa + 1], use_cache=False).last_hidden_state[0, qa]
            lg = model.lm_head(h).float()
            m = lg[target] - torch.logsumexp(lg[torch.as_tensor(comps, device=lg.device)], 0)
            m.backward()
    finally:
        model.eval(); model.gradient_checkpointing_disable()
    g = (emb.grad[0, : qa + 1].float() * emb[0, : qa + 1].float()).sum(-1).abs()
    w = wid_t[: qa + 1]; keep = w >= 0
    out = torch.zeros(n_win, device=g.device).index_add_(0, w[keep], g[keep])
    return [round(float(x), 7) for x in out], float(m.detach())


def run(args):
    import torch
    from attribute_heads import build_sequence, load_model, log            # noqa: E402
    from mistill.attn_capture import AttentionCapture                       # noqa: E402
    from mistill.mech import window_positions                               # noqa: E402
    torch.backends.cuda.enable_cudnn_sdp(False)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data, rund = Path(args.data), Path(args.run_dir); C = Corpus(args.corpus, args)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if (rund / "examples" / m["example_id"] / "trace.txt").exists()]
    todo = [m for m in man if not (out / f"{m['example_id']}.json").exists()]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/")); pos = {m["example_id"]: j for j, m in enumerate(man)}
        todo = [m for m in todo if pos[m["example_id"]] % n == i]
    todo = todo[: args.limit or None]
    log(f"DT-011-USE A: {args.arm} on {args.corpus}/{data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    pools = build_pools(args, L, H)
    W = {(pn, kd): torch.as_tensor(EH.pool_matrix(pk[kd], L, H), dtype=torch.float32, device=model.device) for pn, pk in pools.items() for kd in pk}
    layers = sorted({l for (pn, kd), w in W.items() for l in range(L) if float(w[l].sum()) > 0})
    meta = {"arm": args.arm, "model": args.model, "corpus": args.corpus, "batch": data.name, "run_dir": str(rund), "yarn_factor": args.yarn_factor,
            "window": EH.WINDOW, "k": EH.K_POOL, "tau": EH.TAU, "pools": {k: v for k, v in pools.items() if k != "allheads"},
            "all_heads": bool(args.all_heads), "grad": bool(args.grad), "layers": layers, "n_layers": L, "n_heads": H, "rule": RULE,
            "commit": subprocess.run(["git", "-C", str(HERE.parents[2]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps(meta, indent=1))
    inv = C.task.load_inventory(data, tok)
    t_run = time.time()
    for m in todo:
        if args.stop_after and time.time() - t_run > args.stop_after:
            log("wall budget spent; rerun to resume"); return 0
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (rund / "examples" / ex / "trace.txt").read_text()
        code_spans, sp, mapping, doc = C.example(data, m, prompt)
        rec = {"input": ex, "doc": doc, "mapping": mapping, "n_evidenced_codes": len(code_spans)}
        if not mapping["doc_equal"] or mapping["n_ok"] != mapping["n_spans"]:
            rec["skipped"] = "mapping mismatch"; (out / f"{ex}.json").write_text(json.dumps(rec)); log(f"{ex}: MAPPING MISMATCH -- skipped"); continue
        ctx = C.task.example_context(inv, ex)
        sel = EH.select_events(C.events(trace, tok, ctx, m, ex), set(code_spans), ex, args.max_p2)
        ids, n_prompt = build_sequence(tok, prompt, trace)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        p0 = text.index(prompt); d0 = sp["doc"][0]
        windows = [(b.start, b.end) for b in C.task.build_buckets(prompt, trace) if b.kind == "note"]
        wid = window_token_ids(enc["offset_mapping"], p0, windows); n_win = len(windows)
        gw = {c: gold_windows(windows, d0, v) for c, v in code_spans.items()}
        bm = {c: (bm25(prompt[sp["line"][c][0]:sp["line"][c][1]], [prompt[s:e] for s, e in windows]) if c in sp["line"] else None) for c in code_spans}
        qs = EH.queries(sel, n_prompt, window_positions)
        rec.update({"n_prompt": n_prompt, "T": int(ids.shape[1]), "n_windows": n_win, "gold_windows": gw, "bm25": bm,
                    "n_events": {k: sum(e.kind == k for e in sel) for k in ("P1", "P2C", "P2")}, "events": []})
        if not qs or n_win < 2:
            rec["seconds"] = round(time.time() - t0, 1); (out / f"{ex}.json").write_text(json.dumps(rec)); continue
        positions = sorted({p for _, _, ps in qs for p in ps}); pidx = {p: i for i, p in enumerate(positions)}
        need = defaultdict(set)
        for _, role, ps in qs:
            for pn in pools:
                need[(pn, EH.kind_for(pools, pn, role))].update(ps)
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
        wid_t = torch.as_tensor(np.concatenate([wid, np.full(ids.shape[1] - len(wid), -1)]), device=model.device)
        keep = wid_t >= 0
        def per_window(row):
            return torch.zeros(n_win, device=row.device).index_add_(0, wid_t[keep], row[keep])
        pw = {k: {p: per_window(pooled[k][j]) for j, p in enumerate(v)} for k, v in need.items()}
        for i, role, ps in qs:
            e = sel[i]
            r = {"kind": e.kind, "role": role, "code": e.code, "q": int(e.q), "n_pos": len(ps), "win": {}}
            for pn in pools:
                kd = EH.kind_for(pools, pn, role)
                v = sum(pw[(pn, kd)][p] for p in ps)
                r["win"][pn] = [round(float(x), 7) for x in v]
            rec["events"].append(r)
        del pooled, pw
        if args.grad:
            seen = set(); ids_d = ids.to(model.device); rec["grad"] = []
            for e in sel:
                if e.kind != "P1" or e.code in seen:
                    continue
                seen.add(e.code)
                g, mg = grad_x_input(model, ids_d, n_prompt + e.q, e.target_id, e.competitor_ids, wid_t, n_win)
                rec["grad"].append({"code": e.code, "q": int(e.q), "win": g, "margin": round(mg, 5)})
                model.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        rec["seconds"] = round(time.time() - t0, 1)
        tmp = out / f"{ex}.json.tmp"; tmp.write_text(json.dumps(rec)); tmp.replace(out / f"{ex}.json")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"{ex}: {len(sel)} events, {n_win} windows, {len(positions)} positions, {rec['seconds']}s")
    n_done = sum(1 for m in man if (out / f"{m['example_id']}.json").exists())
    if n_done == len(man) and not args.limit and not args.shard:
        (out / "DONE").write_text(f"{n_done}\n")
    log(f"done: {n_done} / {len(man)}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=("mdace", "codiesp"), required=True)
    ap.add_argument("--arm", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True, help="the TEACHER's packed traces"); ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="", help="CodiEsp raw dir (codiesp)"); ap.add_argument("--split", default="test")
    ap.add_argument("--sup-sets", default=""); ap.add_argument("--own-sets", default=""); ap.add_argument("--own-sets-cx", default="")
    ap.add_argument("--run-config", default=""); ap.add_argument("--teacher-config", default="")
    ap.add_argument("--all-heads", action="store_true"); ap.add_argument("--grad", action="store_true")
    ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--max-p2", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default=""); ap.add_argument("--stop-after", type=float, default=0.0)
    a = ap.parse_args()
    assert a.teacher_config or (a.sup_sets and a.own_sets), "a student run needs --sup-sets and --own-sets; the teacher needs --teacher-config"
    assert a.corpus == "mdace" or a.raw, "codiesp needs --raw"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
