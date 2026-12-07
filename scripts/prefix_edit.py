#!/usr/bin/env python3
"""W3.2 (rebuttal Stage 3/5): near-miss intervention -- edit the earlier mention of the sibling in the trace prefix
and read the P2C margin at the ORIGINAL decision, teacher-forced, with and without the named heads.

For every selected P2C event with an earlier mention of its sibling (N positions), the most recent earlier mention
(its last contiguous token run before q) is replaced by
  identity      the same string (self-test: must reproduce the clean margin),
  neutral       a non-code filler of the same token length where one exists ("it", "this", "that one", ...),
  unrelated     a code string of the same shape from another chapter (string-copy control i),
  othercat      a code of the same chapter but another category (string-copy control ii),
and the edited sequence is run against the cached clean context: crop the KV cache to the edit start, feed the
edited segment up to the decision, step at the decision. Each variant reads the margin (target vs competitors) with
the clean heads and with --mediate heads mean-ablated (tap.spec_for, the baseline means of the clean prefill). The
identity edit goes through the same crop-and-refeed path and is the REFERENCE for every effect (the one-shot clean
margin differs from it by up to ~0.1 nats of bf16 re-feed noise on a 110k context; it is kept as the sanity check):
  effect = m_ident - m_edit;  effect_abl = m_ident_abl - m_edit_abl;  mediated = (effect - effect_abl) / effect.
Records per note: prefix_edit.jsonl (one line per event x variant), prefix_edit.done. Same model / tap / scorer
machinery as knockin_bins.py; resumable per note; --shard i/n.

  python scripts/prefix_edit.py --model models/Qwen3-14B --data data/mimic4/tr006 --run-dir artifacts/TR-006 \
      --out artifacts/REBUTTAL/W3.2/teacher --mediate L30H11,L38H39 --max-p2c 20 --limit 2
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attribute_heads import Scorer, atomic_write, build_sequence, load_model, log  # noqa: E402
from knockin_bins import prefill, restore  # noqa: E402
from mistill.events import Inventory, encode_with_offsets, extract_events  # noqa: E402
from mistill.intervene import HeadTap  # noqa: E402

FILLERS = ["it", "this", "that one", "the same", "the other", "another one", "that", "the one above", "the earlier one"]
CODE_SHAPE = re.compile(r"^[A-Z]\d{2}(\.[0-9A-Z]{1,4})?$")


def parse_head(s):
    m = re.fullmatch(r"L(\d+)H(\d+)", s.strip())
    return (int(m.group(1)), int(m.group(2)))


def shape(code):
    return (len(code), [c.isdigit() for c in code], code.count("."))


def mention_run(e, offsets, trace):
    """(a, b, text): token run [a, b] of the most recent earlier mention of the sibling, and its text in the trace."""
    npos = sorted(p for p in e.N_positions if p < e.q)
    if not npos:
        return None
    run = [npos[-1]]
    for p in reversed(npos[:-1]):
        if p == run[0] - 1:
            run.insert(0, p)
        else:
            break
    a, b = run[0], run[-1]
    return a, b, trace[offsets[a][0]:offsets[b][1]]


def replacements(text, sibling, codes, rng, tok, n_tok):
    """{variant: replacement string}; the mention text may carry a leading space, which is kept."""
    lead = text[: len(text) - len(text.lstrip())]
    core = text.strip()
    out = {"identity": text}
    for f in FILLERS:
        if len(tok(lead + f, add_special_tokens=False)["input_ids"]) == n_tok:
            out["neutral"] = lead + f; break
    out.setdefault("neutral", lead + FILLERS[0])
    sh = shape(core)
    same_shape = [c for c in codes if shape(c) == sh and c != core]
    other_chapter = [c for c in same_shape if c[0] != core[0]]
    other_cat = [c for c in same_shape if c[0] == core[0] and c[:3] != core[:3]]
    if other_chapter:
        out["unrelated"] = lead + other_chapter[rng.integers(len(other_chapter))]
    if other_cat:
        out["othercat"] = lead + other_cat[rng.integers(len(other_cat))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mediate", default="L30H11,L38H39", help="comma-separated heads mean-ablated in the mediation read")
    ap.add_argument("--max-p2c", type=int, default=20, help="P2C events with an earlier sibling mention per note (seeded subset; 0 = all)")
    ap.add_argument("--variants", default="identity,neutral,unrelated,othercat")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char")
    args = ap.parse_args()
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    if args.split:
        manifest = [m for m in manifest if m.get("split") == args.split]
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    order = [m for m in manifest if m["example_id"] in have]
    if args.limit:
        order = order[: args.limit]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "prefix_edit.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    log(f"prefix edit: {len(order)} notes, {len(order) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    scorer = Scorer(model, tap)
    inv_list = json.loads((data / "inventory.json").read_text())
    inv = Inventory([c for c, _ in inv_list], tok, mode=args.event_mode)
    codes = [c for c, _ in inv_list if CODE_SHAPE.match(c)]
    heads = [parse_head(h) for h in args.mediate.split(",") if h.strip()]
    variants = args.variants.split(",")
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes -- pausing; rerun to resume"); return 0
        ex = m["example_id"]; nd = out / ex; nd.mkdir(exist_ok=True)
        if (nd / "prefix_edit.done").exists():
            continue
        t0 = time.time()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        prompt = (data / ex / "prompt.txt").read_text()
        events, summ = extract_events(trace, tok, inv, m["gold"], seed=0)
        _, offsets = encode_with_offsets(tok, trace)
        cand = [i for i, e in enumerate(events) if e.kind == "P2C" and any(p < e.q for p in e.N_positions)]
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 7)
        if args.max_p2c and len(cand) > args.max_p2c:
            cand = sorted(rng.choice(cand, size=args.max_p2c, replace=False).tolist())
        ids_o, n_o = build_sequence(tok, prompt, trace)
        ids_o = ids_o.to(model.device); T_o = ids_o.shape[1]
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
        cache, snap = prefill(model, ids_o, tap)
        log(f"{ex}: {T_o:,} tokens; P2C with an earlier sibling mention {len(cand)} (of {summ['P2C']} P2C); prefill {time.time() - t0:.0f}s")
        recs = []
        for i in cand:
            e = events[i]
            qa = n_o + e.q; tgt, comps = e.target_id, e.competitor_ids
            mr = mention_run(e, offsets, trace)
            if mr is None:
                continue
            a, b, text = mr
            restore(cache, snap)
            m_clean = float(scorer.margin(scorer.step(cache, ids_o, qa), tgt, comps))
            m_clean_abl = scorer.patched_margin(cache, ids_o, qa, tgt, comps, heads)
            base = {"event": i, "code": e.code, "sibling": e.sibling, "q": e.q, "mention_tokens": [a, b], "mention_text": text,
                    "m_clean": m_clean, "m_clean_abl": m_clean_abl}
            reps = replacements(text, e.sibling, codes, rng, tok, b - a + 1)
            for v in (["identity"] + [x for x in variants if x != "identity"]):       # identity first: the reference
                if v not in reps:
                    recs.append({**base, "variant": v, "status": "no_replacement"}); continue
                tr_e = trace[: offsets[a][0]] + reps[v] + trace[offsets[b][1]:]
                ids_e, n_e = build_sequence(tok, prompt, tr_e)
                ids_e = ids_e.to(model.device)
                d = ids_e.shape[1] - T_o
                start = n_o + a
                tail_ok = (n_e == n_o and torch.equal(ids_e[0, :start], ids_o[0, :start])
                           and torch.equal(ids_e[0, n_o + b + 1 + d:], ids_o[0, n_o + b + 1:]))
                if not tail_ok:
                    recs.append({**base, "variant": v, "replacement": reps[v], "status": "retokenized"}); continue
                qe = qa + d
                restore(cache, snap)
                scorer.crop_to(cache, start)
                if qe > start:
                    model(input_ids=ids_e[:, start:qe], past_key_values=cache, use_cache=True, logits_to_keep=1)
                m_edit = float(scorer.margin(scorer.step(cache, ids_e, qe), tgt, comps))
                m_edit_abl = scorer.patched_margin(cache, ids_e, qe, tgt, comps, heads)
                if v == "identity":
                    base = {**base, "m_ident": m_edit, "m_ident_abl": m_edit_abl}
                recs.append({**base, "variant": v, "replacement": reps[v], "status": "ok", "d_tokens": d,
                             "m_edit": m_edit, "m_edit_abl": m_edit_abl})
            restore(cache, snap)
        ok = [r for r in recs if r.get("status") == "ok"]
        ident = [abs(r["m_edit"] - r["m_clean"]) for r in ok if r["variant"] == "identity"]
        okr = [r for r in ok if "m_ident" in r]
        log(f"    {len(cand)} events, {len(ok)} edits ok, {sum(1 for r in recs if r.get('status') == 'retokenized')} retokenized; "
            f"identity |m_edit - m_clean| max {max(ident) if ident else float('nan'):.4f} (re-feed noise); "
            + ", ".join(f"{v}: mean effect vs identity {np.mean([r['m_ident'] - r['m_edit'] for r in okr if r['variant'] == v]):+.3f}"
                        for v in variants if v != "identity" and any(r['variant'] == v for r in okr)) + f"; {time.time() - t0:.0f}s")
        atomic_write(nd / "prefix_edit.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
        (nd / "prefix_edit.done").write_text("ok")
        del cache, snap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
