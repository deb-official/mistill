#!/usr/bin/env python3
"""DT-007 Stage B2, the per-head pass (PLAN/DT-007-EXPLAIN.md §4b item 7, pre-registered 2026-11-01 12:55 EST; descriptive). Same inputs,
events, query positions, pools and categories as scripts/dt007/evidence_heads.py (its helpers imported unchanged), but the masses are
kept PER HEAD instead of pooled: for every head of the sup ∪ own ∪ random pools (the teacher: its target pools ∪ random), at the window
(summed over its positions), P1 and P2C positions, the attention mass on the case text (doc), the gold note windows (gwin), the gold
spans (gold) and the other evidenced codes' spans (other), with the token counts. Numbers and code strings only.

Per input: <out>/<ex>.npz with heads (labels), ev_kind / ev_role / ev_code / ev_q / ev_npos (E,), counts (E, 4: n_doc, n_gwin, n_gold,
n_other), mass (E, n_heads, 4: doc, gwin, gold, other), float32; mapping-mismatched inputs get a .json with "skipped". DONE when every
input with a teacher trace is written. The arguments are evidence_heads.py's.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp"))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import evidence_heads as EH                                                # noqa: E402  (the locked Stage B helpers, unchanged)
from codiesp_io import norm_code, read_text                                # noqa: E402

ROLES = ("window", "P1", "P2C")
CATS4 = ("doc", "gwin", "gold", "other")


def head_union(pools):
    """Every head label of every pool, sorted by (layer, head)."""
    hs = {h for pk in pools.values() for kd in pk.values() for h in kd}
    return sorted(hs, key=lambda x: tuple(int(v) for v in x[1:].split("H")))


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
    done = lambda ex: (out / f"{ex}.npz").exists() or (out / f"{ex}.json").exists()
    todo = [m for m in man if not done(m["example_id"])][: args.limit or None]
    log(f"per-head: {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")
    if not todo:
        return 0
    spans = EH.gold_spans(args.raw, args.split)
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    pools = EH.build_pools(args, L, H); heads = head_union(pools)
    by_layer = {}
    for j, h in enumerate(heads):
        l, hh = (int(v) for v in h[1:].split("H")); by_layer.setdefault(l, []).append((j, hh))
    layers = sorted(by_layer)
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps({"arm": args.arm, "model": args.model, "batch": data.name, "run_dir": str(rund), "heads": heads,
                                                   "pools": pools, "roles": ROLES, "cats": CATS4, "rule": "PLAN/DT-007-EXPLAIN.md §4b item 7"}, indent=1))
    inv = task.load_inventory(data, tok)
    for m in todo:
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (rund / "examples" / ex / "trace.txt").read_text()
        doc = m.get("source_id") or ex.split("_", 1)[1]
        gold = {norm_code(c) for c in (m["gold"]["codes"] if isinstance(m["gold"], dict) else m["gold"])}
        code_spans = {c: spans[(doc, c)] for c in sorted(gold) if spans.get((doc, c))}
        sp = task.spans_from_prompt(prompt); d0, d1 = sp["doc"]; raw_doc = read_text(args.raw, args.split, doc)
        n_spans = sum(len(v) for v in code_spans.values()); n_ok = sum(prompt[d0 + a:d0 + b] == raw_doc[a:b] for v in code_spans.values() for a, b in v)
        if prompt[d0:d1] != raw_doc or n_ok != n_spans:
            (out / f"{ex}.json").write_text(json.dumps({"input": ex, "skipped": "mapping mismatch"})); log(f"{ex}: MAPPING MISMATCH (not measured)"); continue
        events, _ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
        sel = [e for e in EH.select_events(events, set(code_spans), ex, args.max_p2) if e.kind in ("P1", "P2C")]
        ids, n_prompt = build_sequence(tok, prompt, trace)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        notes = [(b.start, b.end) for b in task.build_buckets(prompt, trace) if b.kind == "note"]
        stat, per = EH.category_index(enc["offset_mapping"], text.index(prompt), sp, notes, code_spans)
        qs = [q for q in EH.queries(sel, n_prompt, window_positions) if q[1] in ROLES]
        T = int(ids.shape[1]); E = len(qs)
        mass = np.zeros((E, len(heads), 4), dtype=np.float32); counts = np.zeros((E, 4), dtype=np.int32)
        if E:
            positions = sorted({p for _, _, ps in qs for p in ps}); pidx = {p: i for i, p in enumerate(positions)}
            cm = torch.zeros((E, T, 4), dtype=torch.float32, device=model.device)       # per event: the 4 category masks over the sequence
            for k, (i, role, ps) in enumerate(qs):
                c = sel[i].code
                for j, ix in enumerate((stat["doc"], per["gwin"][c], per["gold"][c], per["other"][c])):
                    if len(ix):
                        cm[k, torch.as_tensor(ix, device=model.device), j] = 1.0
                counts[k] = [len(stat["doc"]), len(per["gwin"][c]), len(per["gold"][c]), len(per["other"][c])]
            pos_t = [torch.as_tensor([pidx[p] for p in ps], device=model.device) for _, _, ps in qs]
            cap = AttentionCapture(model, layers=layers, query_positions=positions)
            with torch.no_grad(), cap.capturing():
                model(input_ids=ids.to(model.device), logits_to_keep=1)
            for l in layers:
                rows = cap.attention_rows(l, positions, device=model.device)         # (H, Q, K)
                jj = [j for j, _ in by_layer[l]]; hh = torch.as_tensor([h for _, h in by_layer[l]], device=model.device)
                sub = rows[hh]                                                       # (n_l, Q, K)
                res = torch.stack([sub[:, pos_t[k], :].sum(1) @ cm[k] for k in range(E)])   # (E, n_l, 4)
                mass[:, jj, :] = res.cpu().numpy()
                del rows, sub, res
            cap.clear(); del cap, cm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        tmp = out / f"{ex}.tmp.npz"
        np.savez_compressed(tmp, heads=np.array(heads), ev_kind=np.array([sel[i].kind for i, _, _ in qs]), ev_role=np.array([r for _, r, _ in qs]),
                            ev_code=np.array([sel[i].code for i, _, _ in qs]), ev_q=np.array([sel[i].q for i, _, _ in qs]),
                            ev_npos=np.array([len(ps) for _, _, ps in qs]), counts=counts, mass=mass)
        tmp.replace(out / f"{ex}.npz")
        log(f"{ex}: {E} event roles x {len(heads)} heads, {round(time.time() - t0, 1)}s")
    if all(done(m["example_id"]) for m in man):
        (out / "DONE").write_text(f"{len(man)}\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--split", default="dev"); ap.add_argument("--out", required=True)
    ap.add_argument("--sup-sets", default=""); ap.add_argument("--own-sets", default=""); ap.add_argument("--run-config", default="")
    ap.add_argument("--teacher-config", default=""); ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--max-p2", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert a.teacher_config or a.sup_sets, "a student run needs --sup-sets; the teacher run needs --teacher-config"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
