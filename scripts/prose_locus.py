"""HD-001 prose locus: where in the reasoning the chapter is decided, and which heads decide it.

Step 0 (walkthrough §5) found the chapter letter a foregone conclusion at the code token for
most mentions (median margin +6 nats): attribution at the code token measures the heads that
EXECUTE the region decision, not necessarily where the region was narrowed. This pass locates
the narrowing and attributes there. Per first mention of a code (every P1 event), every note:

  1. PROBE. Crop the KV cache to an earlier position p, append a short FORCING SUFFIX that
     makes the model emit a code ("\\nThe ICD-10-CM code for this is"), and read the
     chapter-letter margin at the suffix's last token: which region does the residual stream
     support at p? Walk back from the code token in steps of 8 until the margin first drops
     below theta (2 nats), a few steps further to record the shape, then refine the transition
     to the token. The LOCUS p* is the earliest position from which the forced margin stays
     >= theta up to the code token. Also probed: the end of the prompt (the note alone) and the
     candidate suffixes at the code token (the bake-off).
  2. ATTRIBUTE. Attribution patching over a WINDOW of W tokens ending at p*, plus the suffix:
     one forward with every head's output at every window / suffix position exposed as a grad
     leaf, one backward from the forced margin. A[p, h] is the first-order effect of
     mean-ablating head h at position p on the region decision made there. Heads at window
     positions are the prose-time computation; heads at suffix positions are its transport.
  3. VALIDATE. Exact mean-ablation over the same positions of the emission-time global chapter
     set (top-k of head_sets_contrast.json), the event's own top-k by window attribution,
     random-k and bottom-k; and the top-16 sets at window-only vs suffix-only positions.

A mention whose locus falls before the end of the previous mention's code is INHERITED (the
region was decided with an earlier code) and is counted, not attributed. NULL events (prose
positions, random letter) get the same probe and window attribution: the noise floor for the
locus ranking. No snapshot of the cache is kept: it is cropped down and regrown from the
token ids as needed (the forcing suffix leaves foreign tokens in it after every probe).
"""
from __future__ import annotations

import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from attribute_heads import Scorer, atomic_write, build_sequence, load_model, log      # noqa: E402
from knockin_bins import global_rankings                                             # noqa: E402
from read_side import trace_mentions                                                 # noqa: E402
from mistill.events import Inventory, encode_with_offsets, extract_events            # noqa: E402
from mistill.intervene import HeadTap                                                # noqa: E402
from mistill.prompts import spans_from_prompt                                        # noqa: E402

SUFFIXES = {
    "A": "\nThe ICD-10-CM code for this is",
    "B": "\nSo the code here is",
    "C": "\nICD-10-CM code:",
    "D": " The corresponding ICD-10-CM code is",
}
STEP, SPAN, EXTRA = 8, 512, 4        # grid step; furthest walk back; grid points recorded past the transition
THETA, WINDOW = 2.0, 64
BINS = (8, 16, 40)
CLASSES = ["prose", "code", "desc_self", "desc_chapter", "desc_other", "punct"]
CLS = {c: i for i, c in enumerate(CLASSES)}
STOPWORDS = {"unspecified", "other", "with", "without", "specified", "elsewhere", "classified", "type",
             "site", "and", "the", "not", "due", "for", "from", "into", "than", "that", "this", "only",
             "disease", "disorder", "disorders", "diseases", "conditions", "condition", "complicating",
             "involving", "following", "initial", "subsequent", "encounter", "sequela", "left", "right"}
WORD_RE = re.compile(r"[A-Za-z0-9]+")


# ----------------------------------------------------------------------------- token classes
def description_vocab(prompt, codes):
    """Per code: content words of its inventory description; per chapter letter: their union."""
    sp = spans_from_prompt(prompt)
    per_code, per_letter, every = {}, {}, set()
    for code in codes:
        if code not in sp["desc"]:
            continue
        a, b = sp["desc"][code]
        words = {w.lower() for w in WORD_RE.findall(prompt[a:b]) if len(w) >= 4 and w.lower() not in STOPWORDS}
        per_code[code] = words
        per_letter.setdefault(code[0], set()).update(words)
        every |= words
    return per_code, per_letter, every


def trace_words(trace, tok):
    """For every trace token, the lowercased alnum word it belongs to ('' for punctuation)."""
    ids, offsets = encode_with_offsets(tok, trace)
    words = [""] * len(ids)
    spans = [(m.start(), m.end(), m.group().lower()) for m in WORD_RE.finditer(trace)]
    j = 0
    for i, (s, e) in enumerate(offsets):
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        # a token belongs to a word if their spans overlap
        k = j
        while k < len(spans) and spans[k][0] < e:
            if spans[k][1] > s:
                words[i] = spans[k][2]
                break
            k += 1
    return words


def classify(positions, n_prompt, words, code_tokens, code, vocab):
    """Token class (CLASSES) of each absolute position, relative to the emitted code."""
    per_code, per_letter, every = vocab
    own = per_code.get(code, set())
    chap = per_letter.get(code[0], set())
    out = np.zeros(len(positions), dtype=np.int8)
    for i, p in enumerate(positions):
        t = p - n_prompt
        if t < 0:
            continue
        if t in code_tokens:
            out[i] = CLS["code"]
        else:
            w = words[t] if t < len(words) else ""
            if not w:
                out[i] = CLS["punct"]
            elif w in own:
                out[i] = CLS["desc_self"]
            elif w in chap:
                out[i] = CLS["desc_chapter"]
            elif w in every:
                out[i] = CLS["desc_other"]
            else:
                out[i] = CLS["prose"]
    return out


# ----------------------------------------------------------------------------- the cache cursor
class Cursor:
    """A KV cache whose first `valid` positions hold the real sequence. Probes and window
    forwards append foreign tokens (the suffix); `set_len` crops them away and regrows the
    real sequence from the token ids when a later operation needs more of it."""

    def __init__(self, model, cache, ids):
        self.model, self.cache, self.ids = model, cache, ids
        self.valid = cache.get_seq_length()
        self.regrown = 0

    def set_len(self, n):
        cur = self.cache.get_seq_length()
        if self.valid < n:
            if cur > self.valid:
                self.cache.crop(-(cur - self.valid))
            with torch.no_grad():
                self.model(input_ids=self.ids[:, self.valid:n], past_key_values=self.cache, use_cache=True,
                           logits_to_keep=1)
            self.regrown += n - self.valid
            self.valid = n
        elif cur > n:
            self.cache.crop(-(cur - n))
            self.valid = min(self.valid, n)

    def mark(self, valid):
        self.valid = min(self.valid, valid)


def letter_table(inv):
    letters = sorted(L for (L, sp) in inv.letter_ids if sp)
    return letters, [inv.letter_ids[(L, True)] for L in letters]


# ----------------------------------------------------------------------------- one note
def run_note(args, model, tok, tap, inv, emis_rank, m, data, run, out):
    ex = m["example_id"]; t0 = time.time()
    nd = out / ex; nd.mkdir(parents=True, exist_ok=True)
    prompt = (data / ex / "prompt.txt").read_text()
    trace = (run / "examples" / ex / "trace.txt").read_text()
    events, summ = extract_events(trace, tok, inv, m["gold"], seed=0)
    p1 = [e for e in events if e.kind == "P1"]
    nulls = [e for e in events if e.kind == "NULL"]
    if not p1:
        log(f"{ex}: no P1 events, skipping"); (nd / "locus.done").write_text("empty"); return
    ids, n_prompt = build_sequence(tok, prompt, trace)
    ids = ids.to(model.device)
    T = ids.shape[1]
    H, L = tap.n_heads, len(tap.layers)
    NH = L * H
    letters, letter_ids = letter_table(inv)
    lid_t = torch.as_tensor(letter_ids, device=model.device)
    suf = {k: tok(v, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
           for k, v in SUFFIXES.items()}
    primary = args.suffix
    n_suf = suf[primary].shape[1]
    bake = [k for k in args.bakeoff.split(",") if k and k in suf]
    mentions, _ = trace_mentions(trace, tok, set(inv.codes))
    code_tokens = {t for _, toks in mentions for t in toks}
    words = trace_words(trace, tok)
    vocab = description_vocab(prompt, inv.codes)
    # previous first mention for each P1 event: its code and the last token of that mention
    p1_asc = sorted(p1, key=lambda e: e.q)
    first_toks = {}
    for code, toks in mentions:
        first_toks.setdefault(code, toks)
    prev_of = {}
    for i, e in enumerate(p1_asc):
        if i == 0:
            prev_of[e.q] = None
        else:
            pe = p1_asc[i - 1]
            prev_of[e.q] = (pe.code, n_prompt + max(first_toks.get(pe.code, [pe.q + 1])))
    log(f"{ex}: {T:,} tokens, {len(p1)} chapter mentions, {len(nulls)} NULL; suffix {primary!r} ({n_suf} tok)"
        + (f"; bake-off {bake}" if bake else ""))

    # ---- prefill with per-head means
    cache = DynamicCache(config=model.config)
    with torch.no_grad(), tap.capturing_mean():
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cur = Cursor(model, cache, ids)
    log(f"    prefill {time.time()-t0:.0f}s" + (f", GPU {torch.cuda.memory_allocated()/2**30:.1f} GiB"
                                                 if torch.cuda.is_available() else ""))

    def probe(p, target, comps, which=primary):
        """Forced-emission margin with the cache holding tokens [0, p]."""
        cur.set_len(p + 1)
        with torch.no_grad():
            lg = model(input_ids=suf[which], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        cur.mark(p + 1)
        mg, _, pt = Scorer.stats(lg, target, comps)
        top = letters[int(torch.argmax(lg[lid_t]))]
        return [round(mg, 3), round(pt, 4), top]

    def window_forward(w0, p_star, target, comps, grad=False, spec=None):
        cur.set_len(w0)
        x = torch.cat([ids[:, w0:p_star + 1], suf[primary]], 1)
        if grad:
            with torch.enable_grad(), tap.leaf():
                out_ = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                lg = out_.logits[0, -1].float()
                mg = Scorer.margin(lg, target, comps)
                mg.backward()
        else:
            with torch.no_grad():
                if spec is not None:
                    with tap.patching(spec):
                        out_ = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                else:
                    out_ = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                lg = out_.logits[0, -1].float()
                mg = Scorer.margin(lg, target, comps)
        cur.mark(w0)
        return float(mg), x.shape[1]

    def attribution(S):
        A = np.zeros((S, NH), dtype=np.float32)
        for i, l in enumerate(tap.layers):
            g = tap.head_grads_all(l).float()                      # (S, H, d)
            z = tap.head_values_all(l).float()
            mu = tap.mu(l).view(1, H, tap.head_dim)
            A[:, i * H:(i + 1) * H] = ((mu - z) * g).sum(-1).cpu().numpy()
        tap.leaves = {}
        return A

    rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 7)
    S_max = args.window + n_suf
    rows_A, rows_meta, recs = [], [], []
    n_probe = 0
    # ---- events in decreasing q (P1 and NULL interleaved, as extracted)
    for e in events:
        if e.kind not in ("P1", "NULL"):
            continue
        qa = n_prompt + e.q
        if e.kind == "NULL":
            if args.bakeoff_only:
                continue
            tgt, comps = e.target_id, e.competitor_ids           # NULL targets are spaced letters already
            pr = probe(qa, tgt, comps); n_probe += 1
            w0 = max(n_prompt, qa - args.window + 1)
            mg, S = window_forward(w0, qa, tgt, comps, grad=True)
            A = attribution(S)
            rows_A.append(A); rows_meta.append(("NULL", qa, w0, S))
            recs.append({"kind": "NULL", "q": e.q, "qa": qa, "target": letters[letter_ids.index(tgt)] if tgt in letter_ids else "?",
                         "probe": pr, "w0": w0, "n_win": qa - w0 + 1, "n_suf": n_suf, "row": len(rows_A) - 1,
                         "classes": classify(range(w0, qa + 1), n_prompt, words, code_tokens, "?", vocab).tolist()})
            continue
        # ---------------- P1: probe grid
        tgt, comps = inv.letter_contrast(e.code[0], True)
        spaced = e.target_id == tgt
        prev = prev_of[e.q]
        rec = {"kind": "P1", "code": e.code, "q": e.q, "qa": qa, "is_gold": e.is_gold, "sib_prior": e.is_sibling_of_prior,
               "spaced": spaced, "mention_index": e.mention_index,
               "prev_code": prev[0] if prev else None, "prev_end": prev[1] if prev else None,
               "prev_same_chapter": (prev[0][0] == e.code[0]) if prev else None, "theta": args.theta}
        rec["bakeoff"] = {k: probe(qa, tgt, comps, which=k) for k in bake if k != primary}
        n_probe += len(rec["bakeoff"])
        if args.bakeoff_only:
            rec["bakeoff"][primary] = probe(qa, tgt, comps); n_probe += 1
            for off in (16, 48):
                if qa - off >= n_prompt:
                    rec[f"bakeoff_m{off}"] = {k: probe(qa - off, tgt, comps, which=k) for k in bake}
                    n_probe += len(bake)
            recs.append(rec); continue
        lo = max(n_prompt, qa - args.span)
        grid_pos = list(range(qa, lo - 1, -args.step))
        if grid_pos[-1] != lo:
            grid_pos.append(lo)
        grid, k_fail, extra = [], None, 0
        for p in grid_pos:
            r = probe(p, tgt, comps); n_probe += 1
            grid.append([p - qa] + r)
            if k_fail is None and r[0] < args.theta:
                k_fail = len(grid) - 1
            elif k_fail is not None:
                extra += 1
                if extra >= EXTRA:
                    break
        rec["grid"] = grid
        refine = []
        if k_fail == 0:
            cat, p_star = "probe_fail", None
        elif k_fail is None:
            cat, p_star = "censored", grid[-1][0] + qa
        else:
            p_a, p_b = grid[k_fail][0] + qa, grid[k_fail - 1][0] + qa
            for p in range(p_b - 1, p_a, -1):                  # descending: crop-only inside the interval
                r = probe(p, tgt, comps); n_probe += 1
                refine.append([p - qa] + r)
                if r[0] < args.theta:
                    break
                p_b = p
            p_star = p_b
            cat = "at_q" if p_star == qa else "window"
        rec["refine"] = refine
        if p_star is not None and prev is not None and p_star <= prev[1]:
            cat = "inherited"
        rec.update({"locus": p_star, "d": None if p_star is None else qa - p_star, "category": cat})
        if p_star is None or cat == "inherited":
            recs.append(rec); continue
        # ---------------- attribution over the window + suffix, then exact bins
        w0 = max(n_prompt, p_star - args.window + 1)
        clean, S = window_forward(w0, p_star, tgt, comps, grad=True)
        A = attribution(S)
        n_win = p_star - w0 + 1
        rows_A.append(A); rows_meta.append(("P1", p_star, w0, S))
        I_both = -A.sum(0)
        pos_all, pos_win, pos_suf = list(range(S)), list(range(n_win)), list(range(n_win, S))
        pool = np.arange(NH)
        bins = {"clean": window_forward(w0, p_star, tgt, comps)[0]}
        loc_order = np.argsort(-I_both)
        k_split = 16 if 16 <= NH else max(b for b in BINS if b <= NH)     # tiny test models
        for k in (b for b in BINS if b <= NH):
            sets = {f"emis_top{k}": emis_rank[:k], f"loc_top{k}": loc_order[:k],
                    f"rand{k}": rng.choice(pool, size=k, replace=False), f"bot{k}": emis_rank[-k:]}
            for name, hs in sets.items():
                hs = [(int(j) // H, int(j) % H) for j in hs]
                bins[name] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(hs, pos_all))[0]
                if k == k_split and name.startswith(("emis", "loc")):
                    if pos_win:
                        bins[name + "_win"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(hs, pos_win))[0]
                    bins[name + "_suf"] = window_forward(w0, p_star, tgt, comps, spec=tap.spec_for(hs, pos_suf))[0]
        cls = classify(range(w0, p_star + 1), n_prompt, words, code_tokens, e.code, vocab)
        rec.update({"w0": w0, "n_win": n_win, "n_suf": n_suf, "row": len(rows_A) - 1, "clean": clean,
                    "clean_check": bins["clean"], "bins": {k: round(v, 4) for k, v in bins.items()},
                    "classes": cls.tolist(), "locus_class": CLASSES[int(cls[-1])]})
        recs.append(rec)
    # ---- the note alone: forced margin at the end of the prompt, once per chapter letter
    if not args.bakeoff_only:
        note_only = {}
        for L in sorted({r["code"][0] for r in recs if r["kind"] == "P1"}):
            tgt, comps = inv.letter_contrast(L, True)
            note_only[L] = probe(n_prompt - 1, tgt, comps); n_probe += 1
        for r in recs:
            if r["kind"] == "P1":
                r["note_only"] = note_only[r["code"][0]]
    # ---- write (locus.done last)
    if args.bakeoff_only:
        atomic_write(nd / "bakeoff.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
        (nd / "bakeoff.done").write_text("ok")
    else:
        Apad = np.full((len(rows_A), S_max, NH), np.nan, dtype=np.float16)
        for i, A in enumerate(rows_A):
            Apad[i, :A.shape[0]] = A.astype(np.float16)
        np.savez_compressed(nd / "locus.tmp.npz", A=Apad,
                            kind=np.array([r[0] for r in rows_meta]), locus=np.array([r[1] for r in rows_meta]),
                            w0=np.array([r[2] for r in rows_meta]), n_pos=np.array([r[3] for r in rows_meta]),
                            n_suf=n_suf, n_prompt=n_prompt, classes=np.array(CLASSES),
                            layer_head=np.array([(i // H, i % H) for i in range(NH)], dtype=np.int16))
        (nd / "locus.tmp.npz").replace(nd / "locus.npz")
        atomic_write(nd / "locus.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
        (nd / "locus_meta.json").write_text(json.dumps({
            "example_id": ex, "n_prompt": n_prompt, "n_tokens": T, "suffix": primary, "suffix_text": SUFFIXES[primary],
            "theta": args.theta, "window": args.window, "step": args.step, "span": args.span, "extra": EXTRA,
            "bins": BINS, "n_probes": n_probe, "regrown_tokens": cur.regrown, "seconds": round(time.time() - t0, 1),
            "categories": {c: sum(r.get("category") == c for r in recs if r["kind"] == "P1") for c in
                           ("at_q", "window", "censored", "inherited", "probe_fail")}}, indent=2))
        (nd / "locus.done").write_text("ok")
    del cache, cur
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cats = {c: sum(r.get("category") == c for r in recs if r["kind"] == "P1") for c in ("at_q", "window", "censored", "inherited", "probe_fail")}
    log(f"    {ex} done in {time.time()-t0:.0f}s: {n_probe} probes, {len(rows_A)} attributed rows, categories {cats}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True, help="the HD-001 directory; locus.* is added per note")
    ap.add_argument("--sets", default="", help="head_sets_contrast.json (default: <out>/head_sets_contrast.json)")
    ap.add_argument("--suffix", default="A", choices=sorted(SUFFIXES))
    ap.add_argument("--bakeoff", default="A,B,C,D", help="suffixes probed at the code token on every mention")
    ap.add_argument("--bakeoff-only", action="store_true", help="only the suffix bake-off (at q, q-16, q-48)")
    ap.add_argument("--theta", type=float, default=THETA)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--span", type=int, default=SPAN)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char", help="token: prefix trie over the model's own tokenisation (cross-family students)")
    ap.add_argument("--split", default="", help="restrict to one manifest split (e.g. test); default: all splits")
    ap.add_argument("--no-attr", action="store_true", help="run notes that have no pass-1 attr.npz (this pass uses pass 1 only as its note list)")
    ap.add_argument("--gqa-attn", action="store_true", help="memory-light attention (mistill.gqa_attn): no repeat_kv copies "
                    "saved for the window attribution's backward -- needed for 64-layer GQA teachers at ~120k tokens (QwQ-32B)")
    args = ap.parse_args()
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    marker = "bakeoff.done" if args.bakeoff_only else "locus.done"
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    if args.split:
        manifest = [m for m in manifest if m.get("split") == args.split]
        if not manifest:
            raise SystemExit(f"no manifest rows with split={args.split!r}")
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    order = [m for m in manifest if m["example_id"] in have
             and (args.no_attr or (out / m["example_id"] / "attr.npz").exists())]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / marker).exists()]
    n_done = len(order) - len(todo)
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    if args.limit:
        todo = todo[: args.limit]
    log(f"prose locus ({'bake-off' if args.bakeoff_only else 'full'}): {len(order)} {'manifest' if args.no_attr else 'pass-1'} notes, {n_done} done, "
        f"{len(todo)} to do" + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    if args.gqa_attn:
        from mistill.gqa_attn import install
        install(model); log("attention: mistill.gqa_attn (enable_gqa + lower-right causal, no repeat_kv)")
    tap = HeadTap(model); tap.attach()
    H = tap.n_heads
    inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok, mode=args.event_mode)
    emis = global_rankings(args.sets or out / "head_sets_contrast.json", H)["P1"]
    log(f"inventory {len(inv.codes)} codes; {len(tap.layers)} x {H} heads; emission P1 ranking loaded ({len(emis)} heads)")
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n-1} notes -- pausing; rerun to resume"); return 0
        if (out / m["example_id"] / marker).exists():
            continue
        run_note(args, model, tok, tap, inv, emis, m, data, run, out)
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
