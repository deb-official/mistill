"""HD-001 prose locus, pass B: the prose-time head set tested as a fixed global set, and read at
the locus.

Pass A (scripts/prose_locus.py) located each chapter mention's locus and ranked heads by their
first-order effect at window positions; scripts/read_locus.py turned that into a global
prose-time ranking (head_sets_locus.json). This pass gives that set the same standing the
emission sets have:

  1. NECESSITY of the global prose-time set at the locus: mean-ablate its top-k over the window
     positions only (the prose-time computation), the suffix positions only (transport), and
     both; against random-k and bottom-k (by the prose ranking) over the window positions.
     Same forcing-suffix margin, same window, same locus as pass A.
  2. READ SIDE at the locus, in the natural context (no suffix): the causal attention row of
     each panel head at the locus token and at the window positions where the prose-time set's
     importance was largest, decomposed over what the keys are (the emitted code's inventory
     line / category / chapter / other chapters, the note, earlier mentions, prose ...). Panel:
     prose-time top-k, emission-time top-k, bottom-k (prose ranking), random-k.

Per note: locus_sets.jsonl (bins per attributed mention), read_locus.npz (attention mass per
query position x panel head x category), locus_sets.done.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from attribute_heads import Scorer, atomic_write, build_sequence, load_model, log      # noqa: E402
from knockin_bins import global_rankings, head_index                                 # noqa: E402
from prose_locus import SUFFIXES, Cursor, letter_table                               # noqa: E402
from read_side import CATS, CAT, BLOCK_CATS, prompt_categories, trace_mentions       # noqa: E402
from mistill.attn_capture import AttentionCapture                                    # noqa: E402
from mistill.events import Inventory                                                 # noqa: E402
from mistill.intervene import HeadTap                                                # noqa: E402

BINS = (8, 16, 40)
N_TOPPOS = 3            # window positions (besides the locus) read per mention: largest prose-set importance


def build_panel(prose_sets, emis_sets, H, NH, k, n_random, seed=0):
    P = [head_index(x, H) for x in json.loads(Path(prose_sets).read_text())["P1_locus"]["ranking_contrast"]]
    E = [int(x) for x in global_rankings(emis_sets, H)["P1"]]
    k = min(k, NH)
    groups = {"prose_top": P[:k], "emission_top": E[:k], "prose_bottom": P[-k:]}
    used = {h for v in groups.values() for h in v}
    pool = [h for h in range(NH) if h not in used]
    rng = np.random.default_rng(seed)
    groups["random"] = sorted(int(x) for x in rng.choice(pool, size=min(n_random, len(pool)), replace=False)) if pool else []
    panel = sorted({h for v in groups.values() for h in v})
    return panel, groups, np.array(P), np.array(E)


def run_note(args, model, tok, tap, inv, panel, cap_layers, prose_rank, m, data, run, out):
    ex = m["example_id"]; t0 = time.time()
    nd = out / ex
    prompt = (data / ex / "prompt.txt").read_text()
    trace = (run / "examples" / ex / "trace.txt").read_text()
    meta = json.loads((nd / "locus_meta.json").read_text())
    rows = [json.loads(l) for l in (nd / "locus.jsonl").read_text().splitlines()]
    att = [r for r in rows if r["kind"] == "P1" and "row" in r]
    z = np.load(nd / "locus.npz")
    ids, n_prompt = build_sequence(tok, prompt, trace)
    assert n_prompt == meta["n_prompt"], (n_prompt, meta["n_prompt"])
    ids = ids.to(model.device)
    T = ids.shape[1]
    H, NH = tap.n_heads, len(tap.layers) * tap.n_heads
    suffix = meta["suffix"]
    suf = tok(SUFFIXES[suffix], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if not att:
        log(f"{ex}: no attributed mentions"); (nd / "locus_sets.done").write_text("empty"); return
    # query positions for the read side: the locus and the N_TOPPOS window positions where the
    # prose-time top-16 set's positive importance is largest (natural context, no suffix)
    top16 = prose_rank[:16]
    qsel = {}
    for r in att:
        A = z["A"][r["row"]].astype(np.float32); nw = r["n_win"]
        I = (-A[:nw][:, top16]).clip(min=0).sum(1)
        order = [int(i) for i in np.argsort(-I) if int(i) != nw - 1][:N_TOPPOS]
        qsel[r["row"]] = [r["locus"]] + [r["w0"] + i for i in order]
    qpos = sorted({p for v in qsel.values() for p in v})
    inv_codes = set(inv.codes)
    pcat, owner, n_prompt2 = prompt_categories(tok, prompt, inv_codes)
    assert n_prompt2 == n_prompt
    mentions, _ = trace_mentions(trace, tok, inv_codes)
    log(f"{ex}: {T:,} tokens, {len(att)} attributed mentions, {len(qpos)} read positions, suffix {suffix!r}")

    # ---- prefill with means + Q/K capture at the read positions
    cache = DynamicCache(config=model.config)
    cap = AttentionCapture(model, layers=cap_layers, query_positions=qpos)
    with torch.no_grad(), tap.capturing_mean(), cap.capturing():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cur = Cursor(model, cache, ids)
    log(f"    prefill + capture {time.time()-t0:.0f}s" + (f", GPU {torch.cuda.memory_allocated()/2**30:.1f} GiB" if torch.cuda.is_available() else ""))

    # ---- read side at the locus (natural context)
    dev = model.device
    C, P = len(CATS), len(panel)
    by_code = {}
    for x, code in owner.items():
        by_code.setdefault(code, []).append(x)
    mass, neff, counts, qmeta = [], [], [], []
    with torch.no_grad():
        for r in att:
            letter, category = r["code"][0], r["code"][:3]
            for rank, qa in enumerate(qsel[r["row"]]):
                cat = np.empty(qa + 1, dtype=np.int8)
                cat[:n_prompt] = pcat
                for code, xs in by_code.items():
                    cat[xs] = (CAT["blk_self_line"] if code == r["code"] else CAT["blk_same_category"] if code[:3] == category
                               else CAT["blk_same_chapter"] if code[0] == letter else CAT["blk_other_chapter"])
                tr = np.full(qa + 1 - n_prompt, CAT["trace_prose"], dtype=np.int8)
                for code, toks in mentions:
                    ta = [t for t in toks if n_prompt + t <= qa]
                    if ta:
                        tr[ta] = CAT["trace_self"] if code == r["code"] else CAT["trace_other_codes"]
                cat[n_prompt:] = tr
                cat_t = torch.as_tensor(cat, device=dev, dtype=torch.long)
                is_blk = torch.isin(cat_t, torch.as_tensor(BLOCK_CATS, device=dev))
                mrow = np.zeros((P, C), dtype=np.float32); nrow = np.zeros(P, dtype=np.float32)
                for pi, h in enumerate(panel):
                    row = cap.attention_row(h // H, h % H, qa, device=dev)
                    mrow[pi] = torch.bincount(cat_t, weights=row, minlength=C).cpu().numpy()
                    b = row[is_blk]; bs = float(b.sum())
                    nrow[pi] = float(1.0 / ((b / bs) ** 2).sum()) if bs > 0 else 0.0
                mass.append(mrow); neff.append(nrow); counts.append(np.bincount(cat, minlength=C))
                qmeta.append((r["row"], rank, qa, qa - r["locus"], r["code"], r["category"], r["d"]))
    cap.clear(); del cap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"    read side: {len(qmeta)} rows x {P} heads in {time.time()-t0:.0f}s")

    # ---- necessity of the global prose-time set at the locus
    def window_forward(w0, p_star, tgt, comps, spec=None):
        cur.set_len(w0)
        x = torch.cat([ids[:, w0:p_star + 1], suf], 1)
        with torch.no_grad():
            if spec is not None:
                with tap.patching(spec):
                    lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
            else:
                lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        cur.mark(w0)
        return float(Scorer.margin(lg, tgt, comps))

    rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 11)
    pool = np.arange(NH)
    recs = []
    for r in att:                                   # decreasing q, as stored
        tgt, comps = inv.letter_contrast(r["code"][0], True)
        w0, p_star, nw = r["w0"], r["locus"], r["n_win"]
        S = nw + suf.shape[1]
        pos_all, pos_win, pos_suf = list(range(S)), list(range(nw)), list(range(nw, S))
        bins = {"clean": window_forward(w0, p_star, tgt, comps)}
        for k in (b for b in BINS if b <= NH):
            top = [(int(j) // H, int(j) % H) for j in prose_rank[:k]]
            bot = [(int(j) // H, int(j) % H) for j in prose_rank[-k:]]
            rnd = [(int(j) // H, int(j) % H) for j in rng.choice(pool, size=k, replace=False)]
            bins[f"prose_top{k}"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(top, pos_all))
            bins[f"prose_top{k}_win"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(top, pos_win))
            bins[f"prose_top{k}_suf"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(top, pos_suf))
            bins[f"rand{k}_win"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(rnd, pos_win))
            bins[f"bot{k}_win"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(bot, pos_win))
        recs.append({"row": r["row"], "code": r["code"], "q": r["q"], "locus": p_star, "d": r["d"], "category": r["category"],
                     "is_gold": r["is_gold"], "clean_passA": r["clean"], "bins": {k: round(v, 4) for k, v in bins.items()}})
    log(f"    necessity: {len(recs)} mentions x {len(recs[0]['bins'])} configs in {time.time()-t0:.0f}s")

    np.savez_compressed(nd / "read_locus.tmp.npz", mass=np.stack(mass), neff=np.stack(neff), counts=np.stack(counts),
                        row=np.array([q[0] for q in qmeta]), rank=np.array([q[1] for q in qmeta]),
                        qa=np.array([q[2] for q in qmeta]), offset=np.array([q[3] for q in qmeta]),
                        code=np.array([q[4] for q in qmeta]), category=np.array([q[5] for q in qmeta]),
                        d=np.array([q[6] for q in qmeta]), panel=np.array(panel), cats=np.array(CATS))
    (nd / "read_locus.tmp.npz").replace(nd / "read_locus.npz")
    atomic_write(nd / "locus_sets.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
    (nd / "locus_sets.done").write_text("ok")
    del cache, cur
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"    {ex} done in {time.time()-t0:.0f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True, help="the HD-001 directory (pass-A locus artifacts)")
    ap.add_argument("--prose-sets", default="", help="head_sets_locus.json (default <out>/head_sets_locus.json)")
    ap.add_argument("--sets", default="", help="head_sets_contrast.json (default <out>/head_sets_contrast.json)")
    ap.add_argument("--panel-k", type=int, default=16)
    ap.add_argument("--n-random", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char", help="token: prefix trie over the model's own tokenisation (cross-family students)")
    args = ap.parse_args()
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    order = [m for m in manifest if m["example_id"] in have and (out / m["example_id"] / "locus.done").exists()
             and (out / m["example_id"] / "locus.jsonl").exists()]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "locus_sets.done").exists()]
    n_done = len(order) - len(todo)
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    if args.limit:
        todo = todo[: args.limit]
    log(f"locus sets: {len(order)} pass-A notes, {n_done} done, {len(todo)} to do" + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    H, L = tap.n_heads, len(tap.layers)
    panel, groups, prose_rank, _ = build_panel(args.prose_sets or out / "head_sets_locus.json",
                                               args.sets or out / "head_sets_contrast.json", H, L * H, args.panel_k, args.n_random)
    cap_layers = sorted({h // H for h in panel})
    inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok, mode=args.event_mode)
    (out / "read_locus_panel.json").write_text(json.dumps({"panel": panel, "groups": groups, "cats": CATS,
                                                           "labels": [f"L{h // H}H{h % H}" for h in panel]}, indent=1))
    log(f"panel {len(panel)} heads over {len(cap_layers)} layers; groups " + ", ".join(f"{g}:{len(v)}" for g, v in groups.items()))
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n-1} notes -- pausing; rerun to resume"); return 0
        if (out / m["example_id"] / "locus_sets.done").exists():
            continue
        run_note(args, model, tok, tap, inv, panel, cap_layers, prose_rank, m, data, run, out)
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
