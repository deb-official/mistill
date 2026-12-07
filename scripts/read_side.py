"""HD-001 read side: what the causal heads attend to at the decision token.

The attribution and faithfulness passes established, per phase, a global set of heads whose
outputs at the decision token carry the decision (necessary by ablation, sufficient by
knock-in). Those are write-side facts. This pass reads the QK side of the same heads at the
same events: the causal attention row of each panel head at q, decomposed over what the key
positions ARE -- the emitted code's own inventory line, its category siblings, the rest of its
chapter, other chapters, the note, the instruction, earlier trace mentions of the code / of the
named sibling / of other codes, the current mention's already-emitted characters, and prose.

Panel: global contrast top-K per kind (P1, P2, P2C), global bottom-K (P1, P2C) and K random
heads (fixed seed), so every read-side number has the same random and bottom controls as the
write-side ones. Events: every P1 event, every P2C event up to a cap, and the same seeded P2
subset as the faithfulness pass. Per note: read.npz (mass per event x panel head x category,
n_eff over the block, block token counts per category for priors, each head's importance at
the event from attr.npz) and read.done.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from attribute_heads import build_sequence, load_model, log                       # noqa: E402
from knockin_bins import global_rankings, head_index, select_events                # noqa: E402
from mistill.attn_capture import AttentionCapture                                  # noqa: E402
from mistill.events import CODE_RE, Inventory, _token_at_char, encode_with_offsets, extract_events  # noqa: E402
from mistill.prompts import HEADER, INSTRUCTION, NOTE_MARK, spans_from_prompt      # noqa: E402

CATS = ["sink", "template", "blk_self_line", "blk_same_category", "blk_same_chapter", "blk_other_chapter",
        "blk_sibling_line", "blk_gap", "note", "instr", "trace_self", "trace_sibling", "trace_other_codes",
        "trace_prefix", "trace_prose"]
CAT = {c: i for i, c in enumerate(CATS)}
BLOCK_CATS = [CAT[c] for c in ("blk_self_line", "blk_same_category", "blk_same_chapter", "blk_other_chapter",
                               "blk_sibling_line", "blk_gap")]
N_SINK = 8
KINDS = ("P1", "P2", "P2C")


def build_panel(sets_path, H, NH, k, n_random, seed=0):
    G = global_rankings(sets_path, H)
    k = min(k, NH)
    groups = {f"top_{kd}": [int(x) for x in G[kd][:k]] for kd in KINDS}
    groups["bottom_P1"] = [int(x) for x in G["P1"][-k:]]
    groups["bottom_P2C"] = [int(x) for x in G["P2C"][-k:]]
    used = {h for v in groups.values() for h in v}
    pool = [h for h in range(NH) if h not in used]
    rng = np.random.default_rng(seed)
    groups["random"] = sorted(int(x) for x in rng.choice(pool, size=min(n_random, len(pool)), replace=False)) if pool else []
    panel = sorted({h for v in groups.values() for h in v})
    return panel, groups


def prompt_categories(tok, prompt, inv_codes):
    """Static per-position category for the prompt part, plus block-token ownership
    (position -> code) and the chat-template geometry."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    base = text.index(prompt)
    enc = tok(text, return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    n_prompt = len(offsets)
    sp = spans_from_prompt(prompt)
    cat = np.full(n_prompt, CAT["template"], dtype=np.int8)
    owner = {}
    starts = [o[0] for o in offsets]
    import bisect
    for code, (c0, c1) in sp["line"].items():
        a0, b0 = c0 + base, c1 + base
        i = max(bisect.bisect_right(starts, a0) - 1, 0)
        j = bisect.bisect_left(starts, b0)
        for x in range(i, min(j + 1, n_prompt)):
            if offsets[x][1] > a0 and offsets[x][0] < b0:
                owner.setdefault(x, code)
    blk_lo, blk_hi = min(owner), max(owner)
    note_c0 = base + prompt.index(NOTE_MARK) + len(NOTE_MARK)
    instr_c0 = base + prompt.rindex(INSTRUCTION)
    for x in range(n_prompt):
        s, e = offsets[x]
        if x < N_SINK:
            cat[x] = CAT["sink"]
        elif blk_lo <= x <= blk_hi:
            cat[x] = CAT["blk_gap"]                              # refined per event for owned tokens
        elif e > note_c0 and s < instr_c0:
            cat[x] = CAT["note"]
        elif s >= instr_c0 and s < base + len(prompt):
            cat[x] = CAT["instr"]
    return cat, owner, n_prompt


def trace_mentions(trace, tok, inv_codes):
    """[(code, [token indices])] for every inventory-code occurrence in the trace."""
    ids, offsets = encode_with_offsets(tok, trace)
    out = []
    for mt in CODE_RE.finditer(trace):
        code = mt.group(1)
        if code not in inv_codes:
            continue
        toks, lo = [], 0
        for k in range(len(code)):
            ti = _token_at_char(offsets, mt.start() + k, lo)
            if ti is not None:
                toks.append(ti); lo = ti
        if toks:
            out.append((code, sorted(set(toks))))
    return out, len(ids)


def run_note(args, model, tok, cap_layers, panel, inv, m, data, run, out):
    ex = m["example_id"]
    nd = out / ex
    t0 = time.time()
    prompt = (data / ex / "prompt.txt").read_text()
    trace = (run / "examples" / ex / "trace.txt").read_text()
    nd.mkdir(parents=True, exist_ok=True)              # a note with no pass 1 has no directory yet
    events, summ = extract_events(trace, tok, inv, m["gold"], seed=0)
    # events.jsonl is pass 1's copy of the same extraction, kept as a drift guard: the events
    # used below are the ones re-extracted here, so where pass 1 ran we check the two agree, and
    # where it did not (--no-attr notes) there is simply nothing to compare against.
    # Pass 1 contributes exactly two things to this pass, and READ_READOUT (the only consumer of
    # read.npz) uses neither for the region lift or the category shares: events.jsonl, as a drift
    # guard plus each event's decision margin, and attr.npz, for the per-head importance behind
    # the (share, importance) column. Both are therefore optional under --no-attr, which is what
    # lets M2/M3 be read on all 150 test notes rather than only the 20 that carry a causal pass.
    ef = nd / "events.jsonl"
    stored = None
    if ef.exists():
        stored = [json.loads(l) for l in ef.read_text().splitlines()]
        if [(r["kind"], r["q"], r["target_id"]) for r in stored] != [(e.kind, e.q, e.target_id) for e in events]:
            raise RuntimeError(f"{ex}: regenerated events differ from pass-1 events.jsonl")
    elif not args.no_attr:
        raise FileNotFoundError(f"{ex}: no pass-1 events.jsonl (use --no-attr to read notes without a causal pass)")
    rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 1)   # same subset as pass 2
    sel = select_events(events, rng, args.max_p2, args.max_p2c)
    inv_codes = set(inv.codes)
    pcat, owner, n_prompt = prompt_categories(tok, prompt, inv_codes)
    mentions, n_trace = trace_mentions(trace, tok, inv_codes)
    ids, n_prompt2 = build_sequence(tok, prompt, trace)
    assert n_prompt2 == n_prompt, (n_prompt2, n_prompt)
    T = ids.shape[1]
    # attr.npz supplies ONE quantity here -- each panel head's importance at the event, used for
    # the (share, importance) correlation column in the readout. The region lift (M2) and the
    # near-miss shares (M3) come from attention alone, so a note without pass-1 attribution is
    # still fully measurable for those; the correlation is simply NaN for it. This is what lets
    # M2/M3 run on all 150 test notes instead of only the 20 that carry a causal pass.
    af = nd / "attr.npz"
    if af.exists():
        z = np.load(af)
        M = np.where(np.isfinite(z["EX"]), z["EX"], z["A"]) if "EX" in z.files else z["A"]
    else:
        M = None
    qpos = sorted({n_prompt + events[i].q for i in sel})
    log(f"{ex}: {T:,} tokens; {len(sel)} events (P1 {sum(events[i].kind=='P1' for i in sel)} "
        f"P2 {sum(events[i].kind=='P2' for i in sel)} P2C {sum(events[i].kind=='P2C' for i in sel)}); "
        f"{len(mentions)} code mentions in the trace; {len(owner):,} block tokens")

    cap = AttentionCapture(model, layers=cap_layers, query_positions=qpos)
    with torch.no_grad(), cap.capturing():
        model(input_ids=ids.to(model.device), logits_to_keep=1)
    log(f"    prefill + capture {time.time()-t0:.0f}s, GPU {torch.cuda.memory_allocated()/2**30:.1f} GiB"
        if torch.cuda.is_available() else f"    prefill + capture {time.time()-t0:.0f}s")

    H = model.config.num_attention_heads
    dev = model.device
    E, P, C = len(sel), len(panel), len(CATS)
    mass = np.zeros((E, P, C), dtype=np.float32)
    neff = np.zeros((E, P), dtype=np.float32)
    counts = np.zeros((E, C), dtype=np.int32)
    imp = np.zeros((E, P), dtype=np.float32)
    kinds, qs, codes, sibs, margins, eidx = [], [], [], [], [], []
    # per-code block token lists for fast per-event refinement
    by_code = {}
    for x, code in owner.items():
        by_code.setdefault(code, []).append(x)
    for j, i in enumerate(sel):
        e = events[i]
        qa = n_prompt + e.q
        cat = np.empty(qa + 1, dtype=np.int8)
        cat[:n_prompt] = pcat
        # block refinement: the emitted code's line, its category siblings, its chapter, others
        letter, category = e.code[0], e.code[:3]
        for code, xs in by_code.items():
            if code == e.code:
                c = CAT["blk_self_line"]
            elif e.kind == "P2C" and code == e.sibling:
                c = CAT["blk_sibling_line"]
            elif code[:3] == category:
                c = CAT["blk_same_category"]
            elif code[0] == letter:
                c = CAT["blk_same_chapter"]
            else:
                c = CAT["blk_other_chapter"]
            cat[xs] = c
        # trace part
        tr = np.full(qa + 1 - n_prompt, CAT["trace_prose"], dtype=np.int8)
        for code, toks in mentions:
            toks_abs = [n_prompt + t for t in toks if n_prompt + t <= qa]
            if not toks_abs:
                continue
            first, last = n_prompt + toks[0], n_prompt + toks[-1]
            if code == e.code:
                if first <= qa + 1 <= last:
                    c = CAT["trace_prefix"]                       # the mention being emitted (its characters so far)
                elif first > qa:
                    continue                                       # P1: the letter is the next token, not in context
                else:
                    c = CAT["trace_self"]                          # an earlier mention of the same code
            elif e.kind == "P2C" and code == e.sibling:
                c = CAT["trace_sibling"]
            else:
                c = CAT["trace_other_codes"]
            tr[[t - n_prompt for t in toks_abs]] = c
        cat[n_prompt:] = tr
        cat_t = torch.as_tensor(cat, device=dev, dtype=torch.long)
        counts[j] = np.bincount(cat, minlength=C)
        is_blk = torch.isin(cat_t, torch.as_tensor(BLOCK_CATS, device=dev))
        for pi, h in enumerate(panel):
            row = cap.attention_row(h // H, h % H, qa, device=dev)
            mass[j, pi] = torch.bincount(cat_t, weights=row, minlength=C).cpu().numpy()
            b = row[is_blk]
            bs = float(b.sum())
            neff[j, pi] = float(1.0 / ((b / bs) ** 2).sum()) if bs > 0 else 0.0
        imp[j] = -M[i, panel] if M is not None else np.nan
        kinds.append(e.kind); qs.append(e.q); codes.append(e.code); sibs.append(e.sibling or "")
        # pass 1 stores the clean margin per event; a --no-attr pass 2 writes events.jsonl with margins only for the
        # events it scored (its `clean` config), so a record without one reads as NaN, as a note with no record does
        margins.append(float(stored[i].get("margin", float("nan"))) if stored is not None else float("nan")); eidx.append(i)
    cap.clear(); del cap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    np.savez_compressed(nd / "read.tmp.npz", mass=mass, neff=neff, counts=counts, imp=imp,
                        kind=np.array(kinds), q=np.array(qs), code=np.array(codes), sibling=np.array(sibs),
                        margin=np.array(margins, dtype=np.float32), event=np.array(eidx),
                        panel=np.array(panel), cats=np.array(CATS))
    (nd / "read.tmp.npz").replace(nd / "read.npz")
    (nd / "read.done").write_text("ok")
    log(f"    {ex} done in {time.time()-t0:.0f}s ({E} events x {P} heads)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True, help="the HD-001 directory (pass-1 artifacts); read.npz is added per note")
    ap.add_argument("--sets", default="")
    ap.add_argument("--panel-k", type=int, default=16)
    ap.add_argument("--n-random", type=int, default=16)
    ap.add_argument("--max-p2", type=int, default=50)
    ap.add_argument("--max-p2c", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char", help="token: prefix trie over the model's own tokenisation (cross-family students)")
    ap.add_argument("--split", default="", help="restrict to one manifest split (e.g. test); default: all splits")
    ap.add_argument("--no-attr", action="store_true", help="read notes that have no pass-1 attr.npz; the (share, importance) correlation is then NaN, every other quantity is unaffected")
    args = ap.parse_args()
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    if args.split:                      # the dtk manifest interleaves train/test: never take the
        # a manifest without a split field is a single-split set (tr006k = the 100 val notes), as
        # eval_student.py already assumes; require the field only when it exists
        manifest = [m for m in manifest if m.get("split", args.split) == args.split]   # first N without it
        if not manifest:
            raise SystemExit(f"no manifest rows with split={args.split!r}")
    order = [m for m in manifest if m["example_id"] in have
             and (args.no_attr or (out / m["example_id"] / "attr.npz").exists())]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "read.done").exists()]
    n_done = len(order) - len(todo)
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    if args.limit:
        todo = todo[: args.limit]
    log(f"read side: {len(order)} pass-1 notes, {n_done} done, {len(todo)} to do" + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    panel, groups = build_panel(args.sets or out / "head_sets_contrast.json", H, L * H, args.panel_k, args.n_random)
    cap_layers = sorted({h // H for h in panel})
    inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok, mode=args.event_mode)
    (out / "read_panel.json").write_text(json.dumps({"panel": panel, "groups": groups, "cats": CATS,
                                                     "labels": [f"L{h // H}H{h % H}" for h in panel]}, indent=1))
    log(f"panel {len(panel)} heads over {len(cap_layers)} layers; groups " + ", ".join(f"{g}:{len(v)}" for g, v in groups.items()))
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n-1} notes -- pausing; rerun to resume"); return 0
        if (out / m["example_id"] / "read.done").exists():
            continue
        run_note(args, model, tok, cap_layers, panel, inv, m, data, run, out)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
