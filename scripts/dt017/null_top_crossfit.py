#!/usr/bin/env python3
"""DT-017 fold-specific top-letter NULL calibration, with optional seeded exact-coverage heads.

The original DT-015 run-E measurement is preserved; --extra-random adds deterministic out-of-candidate heads.

The stored NULL events (mistill.events: 20 prose positions per note, at least 8 tokens from any code token) take a
RANDOM spaced letter as target (events.py:248-259), so their margins are strongly negative (median -4.95 nats) while a
decision's are positive, and a head that sharpens the letter distribution gets opposite-signed importances at the two
(R6 W1). This pass re-scores the SAME NULL positions with the letter the model itself ranks first among the spaced
letters at that position (target = argmax over the spaced-letter logits, competitors = the other spaced letters), so the
NULL margin has the sign a decision's has. Everything else is attribute_heads.py's full mode, unchanged: the same
whole-sequence mean (the stored reference), first-order attribution patching for every NULL event (one forward +
backward), exact single-head refinement on the first half of the NULL events in event order (the stored
--null-exact-frac 0.5) for the top-40 heads by |A| plus the 16 heads with the largest mean importance over the stored
P1 events of all notes (the stored pass used its running per-lane mean, which cannot be reconstructed; the candidates
only decide where exact values replace first-order ones).

Per note: null_top.npz (A, DLA, EX, q, target_id, random_target_id, margin, entropy, p_target), then null_top.done.
Resumable; --shard i/n. Prints counts and timings only. The re-ranking is rerank_null.py (CPU).

  python scripts/dt015/null_top.py --model $D/models/Qwen3-14B --data $D/data/mimic4/tr006 --run-dir $A/TR-006 \\
      --stored $A/HD-001 --out $A/DT-015/E_NULL/HD-001 [--shard i/n] [--limit n]
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from attribute_heads import Scorer, build_sequence, load_model, log  # noqa: E402
from mistill.intervene import HeadTap  # noqa: E402
from mistill.tasks import get_task  # noqa: E402
from candidates import with_extra  # noqa: E402


def top_letter(logits, letter_ids):
    """(target id, competitor ids): the spaced letter with the largest logit, and every other spaced letter."""
    ids = sorted(letter_ids)
    lg = logits[torch.as_tensor(ids, device=logits.device)]
    t = ids[int(torch.argmax(lg))]
    return t, [i for i in ids if i != t]


def exact_half(null_idx, frac=0.5):
    """The NULL events given exact refinement: the first round(n * frac) in event order (attribute_heads' rule)."""
    return set(null_idx[: int(round(len(null_idx) * frac))])


def p1_global(stored, H_total):
    """Mean over the stored notes of each note's mean importance -A over its P1 events (the exact-candidate globals)."""
    acc, n = np.zeros(H_total), 0
    for d in sorted(Path(stored).iterdir()):
        f = d / "attr.npz"
        if not f.exists():
            continue
        z = np.load(f); k = z["kind"].astype(str)
        if (k == "P1").any():
            acc += (-z["A"][k == "P1"]).mean(0); n += 1
    return acc / max(n, 1)


def run_note(args, model, tok, scorer, tap, inv, m, data, run, out, gl):
    ex = m["example_id"]; t0 = time.time()
    task = args.task_obj
    trace = (run / "examples" / ex / "trace.txt").read_text()
    events, _ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
    stored = [json.loads(l) for l in (Path(args.stored) / ex / "events.jsonl").read_text().splitlines()]
    if [(r["kind"], r["q"], r["target_id"]) for r in stored] != [(e.kind, e.q, e.target_id) for e in events]:
        raise RuntimeError("regenerated events differ from the stored pass's events.jsonl")
    null_idx = [i for i, e in enumerate(events) if e.kind == "NULL"]
    ex_set = exact_half(null_idx, args.null_exact_frac)
    ids, n_prompt = build_sequence(tok, (data / ex / "prompt.txt").read_text(), trace)
    ids = ids.to(model.device)
    H, L = tap.n_heads, len(tap.layers)
    cache = DynamicCache(config=model.config)
    with torch.no_grad(), tap.capturing_mean():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    letters = [i for (Lt, sp), i in inv.letter_ids.items() if sp]
    n = len(null_idx)
    A = np.zeros((n, L * H), np.float32); DLA = np.zeros_like(A); EX = np.full_like(A, np.nan)
    rec = {k: np.zeros(n, np.float32) for k in ("margin", "entropy", "p_target")}
    tid, rid, qs = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    n_exact = 0
    cand_g = list(np.argsort(-gl)[: args.exact_global])
    for r, i in enumerate(sorted(null_idx, key=lambda i: -events[i].q)):      # decreasing q: the cache is only cropped
        e = events[i]; qa = n_prompt + e.q
        r = null_idx.index(i)
        lg = scorer.step(cache, ids, qa)
        t, comps = top_letter(lg, letters)
        mg, A[r], DLA[r], logits = scorer.attribute(cache, ids, qa, t, comps)
        _, ent, pt = scorer.stats(logits, t, comps)
        rec["margin"][r], rec["entropy"][r], rec["p_target"][r] = mg, ent, pt
        tid[r], rid[r], qs[r] = t, e.target_id, e.q
        if i in ex_set:
            cand = list(np.argsort(-np.abs(A[r]))[: args.exact_topk]) + cand_g
            cand = with_extra(cand, L * H, args.extra_random, args.extra_seed + i)
            for j in dict.fromkeys(int(c) for c in cand):
                EX[r, j] = scorer.patched_margin(cache, ids, qa, t, comps, [(j // H, j % H)]) - mg
                n_exact += 1
    dd = out / ex; dd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dd / "null_top.tmp.npz", A=A, DLA=DLA, EX=EX, q=qs, target_id=tid, random_target_id=rid,
                        event_index=np.array(null_idx), **rec,
                        layer_head=np.array([(j // H, j % H) for j in range(L * H)], dtype=np.int16))
    (dd / "null_top.tmp.npz").replace(dd / "null_top.npz")
    (dd / "null_top.done").write_text(json.dumps({"n_null": n, "n_exact": n_exact, "extra_random": args.extra_random, "seconds": round(time.time() - t0, 1)}))
    del cache; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    log(f"    {n} NULL events ({n_exact} exact patches), margin median {float(np.median(rec['margin'])):+.2f}, {time.time() - t0:.0f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stored", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--exact-topk", type=int, default=40); ap.add_argument("--exact-global", type=int, default=16)
    ap.add_argument("--extra-random", type=int, default=0)
    ap.add_argument("--extra-seed", type=int, default=0)
    ap.add_argument("--null-exact-frac", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default=""); ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    args = ap.parse_args()
    args.task_obj = get_task("icd")
    data, run, out, st = Path(args.data), Path(args.run_dir), Path(args.out), Path(args.stored)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    order = [m for m in manifest if (st / m["example_id"] / "attr.npz").exists()]
    if args.limit:
        order = order[: args.limit]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "null_top.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/")); todo = [(j, m) for j, m in todo if j % k == i]
    log(f"NULL top-letter pass: {len(order)} notes, {len(todo)} to do" + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    scorer = Scorer(model, tap)
    inv = args.task_obj.load_inventory(data, tok, mode="char")
    gl = p1_global(st, len(tap.layers) * tap.n_heads)
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes; rerun to resume"); return 0
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
        run_note(args, model, tok, scorer, tap, inv, m, data, run, out, gl)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
