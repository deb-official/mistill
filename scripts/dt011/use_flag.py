#!/usr/bin/env python3
"""DT-011-USE Part B (PLAN/DT-011-USE.md §3): features of a student's own heads at each code it emits, for flagging wrong codes.
One arm on the 150 test notes, TEACHER-FORCED on the arm's OWN generation (eval/<arm>/generations/<ex>.txt, the own-trace layout).
Numbers and code strings only; no text is printed or stored.

Unit: each distinct code of the arm's parsed answer (predictions.jsonl `pred`) that has a P1 event, i.e. its FIRST mention in the
generation (the extractor emits P1 / P2 only there; events.extract_events). y = the code is gold. Per unit:
  head features (the arm's own P1 pool, the DT-007 pool construction): at the window role (the 8 positions before the P1 event) and
  at the P1 position -- mass on the code's own candidate line, on every candidate line, on the note, on the trace before the
  position; the normalised entropy and the max share of the note-window distribution (32-word note buckets);
  confidence features: the P1 margin (logit of the letter - logsumexp of the competitors, as attribute_heads), the mean margin over the
  mention's P2 events, the mean token log-probability of the mention's decided characters (P1 + P2 targets).

  python scripts/dt011/use_flag.py --arm Qwen3-4B__mech__s0 --model $A/DT-001/runs/Qwen3-4B__mech__s0/final --data $D/data/mimic4/dtk \
      --eval-dir $A/DT-001/eval/Qwen3-4B__mech__s0 --own-sets $A/HD-S-Qwen3-4B__mech__s0/head_sets_contrast.json --out $A/DT-011/USE/B/<arm>
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
for p in (HERE.parent, HERE.parents[1] / "dt007", HERE.parents[1], HERE.parents[2] / "src"):
    sys.path.insert(0, str(p))
import evidence_heads as EH                                                # noqa: E402
import mdace_io as MI                                                      # noqa: E402  (regions(): the training prompt's layout)
from use_localize import window_token_ids                                  # noqa: E402

RULE = "PLAN/DT-011-USE.md §3"


def dist_stats(v):
    """(normalised entropy, max share) of a non-negative vector; (None, None) if it has no mass or < 2 entries."""
    v = np.asarray(v, dtype=float); s = v.sum()
    if len(v) < 2 or s <= 0:
        return None, None
    p = v / s; nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / math.log(len(v))), float(p.max())


def run(args):
    import torch
    from attribute_heads import build_sequence, load_model, log            # noqa: E402
    from mistill import mech as M                                           # noqa: E402
    from mistill.attn_capture import AttentionCapture                       # noqa: E402
    from mistill.mech import window_positions                               # noqa: E402
    from mistill.tasks import get_task                                      # noqa: E402
    torch.backends.cuda.enable_cudnn_sdp(False)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data, ev = Path(args.data), Path(args.eval_dir); task = get_task("icd")
    preds = {r["example_id"]: r for r in map(json.loads, (ev / "predictions.jsonl").read_text().splitlines()) if r}
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if m["example_id"] in preds and (ev / "generations" / f"{m['example_id']}.txt").exists()]
    todo = [m for m in man if not (out / f"{m['example_id']}.json").exists()][: args.limit or None]
    log(f"DT-011-USE B: {args.arm}: {len(man)} notes with a generation, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    sets = json.loads(Path(args.own_sets).read_text()); pool = M.head_pool(sets, "P1", k=EH.K_POOL, tau_scale=EH.TAU)
    Wt = torch.as_tensor(EH.pool_matrix(pool, L, H), dtype=torch.float32, device=model.device)
    layers = [l for l in range(L) if float(Wt[l].sum()) > 0]
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps({"arm": args.arm, "model": args.model, "eval_dir": str(ev), "own_sets": args.own_sets, "pool": pool,
            "yarn_factor": args.yarn_factor, "window": EH.WINDOW, "rule": RULE,
            "commit": subprocess.run(["git", "-C", str(HERE.parents[2]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}, indent=1))
    inv = task.load_inventory(data, tok)
    for m in todo:
        ex = m["example_id"]; t0 = time.time(); pr = preds[ex]
        rec = {"input": ex, "answer_valid": bool(pr.get("answer_valid")), "n_pred": len(set(pr.get("pred") or [])), "units": []}
        if not rec["answer_valid"] or not rec["n_pred"]:
            (out / f"{ex}.json").write_text(json.dumps(rec)); continue
        prompt = (data / ex / "prompt.txt").read_text(); gen = (ev / "generations" / f"{ex}.txt").read_text()
        gold = set(m["gold"]); pred = sorted(set(pr["pred"]))
        events, _ = task.extract_events(gen, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
        p1 = {e.code: e for e in events if e.kind == "P1"}
        p2 = {}
        for e in events:
            if e.kind == "P2":
                p2.setdefault(e.code, []).append(e)
        units = [c for c in pred if c in p1]; rec["n_no_event"] = len(pred) - len(units)
        if not units:
            (out / f"{ex}.json").write_text(json.dumps(rec)); continue
        ids, n_prompt = build_sequence(tok, prompt, gen)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        p0 = text.index(prompt); sp = MI.regions(prompt)
        S = np.array([o[0] for o in enc["offset_mapping"]]); E = np.array([o[1] for o in enc["offset_mapping"]])
        doc_ix = EH.toks_in(S, E, p0 + sp["doc"][0], p0 + sp["doc"][1])
        cand_ix = EH.union(*[EH.toks_in(S, E, p0 + s, p0 + e) for s, e in sp["line"].values()])
        line_ix = {c: (EH.toks_in(S, E, p0 + sp["line"][c][0], p0 + sp["line"][c][1]) if c in sp["line"] else np.zeros(0, dtype=np.int64)) for c in units}
        windows = [(b.start, b.end) for b in task.build_buckets(prompt, gen) if b.kind == "note"]
        wid = window_token_ids(enc["offset_mapping"], p0, windows)
        roles = {c: {"window": window_positions(n_prompt + p1[c].q, EH.WINDOW, n_prompt), "P1": [n_prompt + p1[c].q]} for c in units}
        positions = sorted({p for r in roles.values() for ps in r.values() for p in ps}); pidx = {p: i for i, p in enumerate(positions)}
        lpos = sorted({n_prompt + e.q for c in units for e in [p1[c]] + p2.get(c, [])})
        cap = AttentionCapture(model, layers=layers, query_positions=positions)
        with torch.no_grad(), cap.capturing():
            hs = model.model(input_ids=ids.to(model.device)).last_hidden_state[0]
        logp = torch.log_softmax(model.lm_head(hs[lpos]).float(), -1); lrow = {p: logp[i] for i, p in enumerate(lpos)}; del hs
        pooled = torch.zeros((len(positions), ids.shape[1]), dtype=torch.float32, device=model.device)
        for l in layers:
            rows = cap.attention_rows(l, positions, device=model.device)
            pooled += torch.einsum("h,hqk->qk", Wt[l], rows); del rows
        cap.clear(); del cap
        pooled = pooled.cpu().numpy()
        wfull = np.concatenate([wid, np.full(ids.shape[1] - len(wid), -1)])
        for c in units:
            u = {"code": c, "y": int(c in gold), "n_p2": len(p2.get(c, []))}
            for role, ps in roles[c].items():
                row = sum(pooled[pidx[p]] for p in ps) if ps else np.zeros(ids.shape[1])
                win = np.bincount(wfull[wfull >= 0], weights=row[wfull >= 0], minlength=len(windows)) if len(windows) else np.zeros(0)
                ent, mx = dist_stats(win)
                u[role] = {"line": float(row[line_ix[c]].sum()) if len(line_ix[c]) else 0.0, "cand": float(row[cand_ix].sum()),
                           "doc": float(row[doc_ix].sum()), "trace": float(sum(row[n_prompt:p].sum() for p in ps)),
                           "win_entropy": ent, "win_max": mx, "n_pos": len(ps)}
            def margin(e):
                lr = lrow[n_prompt + e.q]; return float(lr[e.target_id] - torch.logsumexp(lr[torch.as_tensor(e.competitor_ids, device=lr.device)], 0))
            ms = [margin(e) for e in p2.get(c, [])]
            u["conf"] = {"p1_margin": margin(p1[c]), "p2_margin_mean": (float(np.mean(ms)) if ms else None),
                         "logprob_mean": float(np.mean([float(lrow[n_prompt + e.q][e.target_id]) for e in [p1[c]] + p2.get(c, [])]))}
            rec["units"].append(u)
        rec["seconds"] = round(time.time() - t0, 1)
        tmp = out / f"{ex}.json.tmp"; tmp.write_text(json.dumps(rec)); tmp.replace(out / f"{ex}.json")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"{ex}: {len(units)} units ({rec['n_no_event']} without an event), {rec['seconds']}s")
    n_done = sum(1 for m in man if (out / f"{m['example_id']}.json").exists())
    if n_done == len(man) and not args.limit:
        (out / "DONE").write_text(f"{n_done}\n")
    log(f"done: {n_done} / {len(man)}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--eval-dir", required=True); ap.add_argument("--own-sets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--limit", type=int, default=0)
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
