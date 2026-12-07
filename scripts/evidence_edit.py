#!/usr/bin/env python3
"""W3.2 evidence edit (rebuttal Stage 3/5): remove the note's evidence for the emitted code over its sibling and read
the contrastive (P2C) margin at the original decision, teacher-forced, with and without the named heads.

W3.2's first half edited the earlier mention of the sibling in the reasoning. This half edits the INPUT: for each
P2C event (emitted code c, sibling s) of W3.2's subset (same seed and cap), word occurrences in the discharge summary
are chosen by the inventory descriptions alone (model-independent; the notes are lowercased running text without
sentence punctuation, so the unit is the word):
  evidence   every occurrence of a CONTRASTIVE word of c -- a content word (>= 4 letters, not a stopword) of c's
             description that is not in s's, matched on a plural-folded stem; a pair with none in the note is skipped
  sibling    every occurrence of a contrastive word of s (the reverse direction)
  control    the same number of occurrences of clinical words that belong only to OTHER chapters' descriptions --
             evidence for some other decision in the note, not this one (seeded; W3.2's other-category logic); the
             symptom (R) and health-status (Z) chapters are excluded from it, since their words cut across systems
  control_nd the same number of occurrences of words that occur in NO inventory description (seeded; a second
             control -- no word list is perfectly neutral, and contamination only makes a control's effect larger)
Each chosen word is replaced by a '- - -' filler with the same token count (checked on the note in context; the
tokens outside the chosen words must be unchanged, else "retokenized"). The note precedes the reasoning, so the cache
is cropped to the earliest changed token of the pair and the rest (note tail + reasoning) is re-fed once per variant,
with logits kept at every event of that (c, s) pair; the identity re-feed from the same crop point is the reference:
  effect = m_ident - m_variant          (positive = removing the words lowered the contrastive margin)
--mediate heads are mean-ablated at the event positions in a second re-feed per variant (mediated share as W3.2).
Records per note: evidence_edit.jsonl (+ .done); resumable; --shard i/n.

  python scripts/evidence_edit.py --model models/Qwen3-14B --data data/mimic4/tr006 --run-dir artifacts/TR-006 \
      --out artifacts/REBUTTAL/W3.2/evidence_teacher --mediate L30H11,L38H39 --limit 2
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from attribute_heads import Scorer, atomic_write, build_sequence, load_model, log      # noqa: E402
from knockin_bins import prefill, restore                                            # noqa: E402
from prose_locus import STOPWORDS, WORD_RE                                           # noqa: E402
from mistill.events import Inventory, extract_events                                 # noqa: E402
from mistill.intervene import HeadTap                                                # noqa: E402
from mistill.prompts import INSTRUCTION, NOTE_MARK, spans_from_prompt                # noqa: E402

NOTE_WORD = re.compile(r"[A-Za-z]+")


def stem(w):
    """Plural folding only (seizures -> seizure, arteries -> artery), so a description word matches every form."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxz":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def words(text):
    return {stem(w.lower()) for w in WORD_RE.findall(text) if len(w) >= 4 and w.lower() not in STOPWORDS}


def parse_head(s):
    m = re.fullmatch(r"L(\d+)H(\d+)", s.strip())
    return (int(m.group(1)), int(m.group(2)))


def note_words(prompt):
    """[(c0, c1, stem)] char spans (prompt coordinates) of the note's alphabetic words, with their plural-folded stem."""
    n0 = prompt.index(NOTE_MARK) + len(NOTE_MARK)
    n1 = prompt.rindex(INSTRUCTION)
    return [(m.start(), m.end(), stem(m.group().lower())) for m in NOTE_WORD.finditer(prompt, n0, n1)]


def choose_words(nw, dw, c, s, rng, by_letter):
    """{variant: [indices into nw]}, info. by_letter: chapter letter -> stems of its codes' descriptions; the control
    draws clinical words that belong ONLY to other chapters (evidence for some other decision, not this one)."""
    wc, ws = dw.get(c, set()), dw.get(s, set())
    cc, cs = wc - ws, ws - wc
    ok = lambda w: len(w) >= 4 and w.isalpha() and w not in STOPWORDS
    ev = [i for i, (_, _, w) in enumerate(nw) if w in cc]
    info = {"contrast_c": len(cc), "contrast_s": len(cs), "n_evidence": len(ev)}
    if not ev:
        return None, info
    out = {"evidence": ev}
    sb = [i for i, (_, _, w) in enumerate(nw) if w in cs]
    if sb:
        out["sibling"] = sb; info["n_sibling"] = len(sb)
    own = by_letter.get(c[0], set()) | by_letter.get(s[0], set()) | wc | ws
    generic = by_letter.get("R", set()) | by_letter.get("Z", set())      # symptoms / health-status factors: every system
    other = set().union(*(v for L, v in by_letter.items() if L not in (c[0], s[0], "R", "Z"))) - own - generic
    pool = [i for i, (_, _, w) in enumerate(nw) if ok(w) and w in other]
    info["control_pool"] = len(pool)
    if len(pool) >= len(ev):
        out["control"] = sorted(rng.choice(pool, size=len(ev), replace=False).tolist())
    every = set().union(*by_letter.values())
    pool_nd = [i for i, (_, _, w) in enumerate(nw) if ok(w) and w not in every]
    info["control_nd_pool"] = len(pool_nd)
    if len(pool_nd) >= len(ev):
        out["control_nd"] = sorted(rng.choice(pool_nd, size=len(ev), replace=False).tolist())
    return out, info


def filler_edit(tok, prompt, trace, ids_o, n_o, offs, spans):
    """Replace every char span in `spans` by a '-'-filler with that word's token count in context.
    offs: char offsets of the original sequence's tokens (prompt part, prompt coordinates).
    Returns ((ids_e, first_changed, last_changed), "ok") or (None, reason)."""
    import bisect
    starts = [a for a, _ in offs]
    pieces, last, owned = [], 0, set()
    for c0, c1 in sorted(spans):
        t = max(bisect.bisect_right(starts, c0) - 1, 0)
        toks = []
        while t < len(offs) and offs[t][0] < c1:
            if offs[t][1] > c0:
                toks.append(t)
            t += 1
        k = max(1, len(toks))
        owned.update(toks)
        pieces.append(prompt[last:c0]); pieces.append("-" + " -" * (k - 1)); last = c1
    pieces.append(prompt[last:])
    ids_e, n_e = build_sequence(tok, "".join(pieces), trace)
    if ids_e.shape[1] != ids_o.shape[1] or n_e != n_o:
        return None, "retokenized"
    diff = (ids_e[0] != ids_o[0]).nonzero().flatten().tolist()
    if not diff:
        return None, "no_change"
    if any(d not in owned for d in diff):
        return None, "retokenized"
    return (ids_e, diff[0], diff[-1]), "ok"


def substitute_edit(text, edits):
    """DT-003 A1 (ef_build_cases.py): apply non-overlapping substitutions [(c0, c1, replacement)] in `text`'s own
    coordinates -- the evidence flip writes B's distinguishing words into every A-word slot, the irrelevant matched edit
    swaps control words -- and return (new_text, spans of the inserted strings in new_text coordinates, in the order of
    `edits` sorted by c0). Pure string surgery; no token-count constraint (the conditions are generated freely)."""
    order = sorted(edits, key=lambda e: e[0])
    pieces, new_spans, last, shift = [], [], 0, 0
    for c0, c1, rep in order:
        if c0 < last:
            raise ValueError(f"overlapping edits at {c0} < {last}")
        pieces.append(text[last:c0])
        start = c0 + shift
        pieces.append(rep)
        new_spans.append((start, start + len(rep)))
        shift += len(rep) - (c1 - c0)
        last = c1
    pieces.append(text[last:])
    return "".join(pieces), new_spans


def prompt_offsets(tok, prompt):
    """Char offsets (prompt coordinates) of the chat-templated prompt's tokens, as build_sequence tokenizes it."""
    try:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
    except TypeError:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    base = text.index(prompt)
    enc = tok(text, return_offsets_mapping=True)
    return [(a - base, b - base) for a, b in enc["offset_mapping"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mediate", default="L30H11,L38H39", help="heads mean-ablated at the event positions ('' = none)")
    ap.add_argument("--max-p2c", type=int, default=20, help="W3.2's P2C subset (same seed and cap)")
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
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "evidence_edit.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    log(f"evidence edit: {len(order)} notes, {len(order) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    scorer = Scorer(model, tap)
    inv_list = json.loads((data / "inventory.json").read_text())
    inv = Inventory([c for c, _ in inv_list], tok, mode=args.event_mode)
    heads = [parse_head(h) for h in args.mediate.split(",") if h.strip()]
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes -- pausing; rerun to resume"); return 0
        ex = m["example_id"]; nd = out / ex; nd.mkdir(exist_ok=True)
        t0 = time.time()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        prompt = (data / ex / "prompt.txt").read_text()
        events, summ = extract_events(trace, tok, inv, m["gold"], seed=0)
        cand = [i for i, e in enumerate(events) if e.kind == "P2C" and any(p < e.q for p in e.N_positions)]
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 7)
        if args.max_p2c and len(cand) > args.max_p2c:
            cand = sorted(rng.choice(cand, size=args.max_p2c, replace=False).tolist())
        sp = spans_from_prompt(prompt)
        dw = {c: words(prompt[a:b]) for c, (a, b) in sp["desc"].items()}
        by_letter = {}
        for code_, ws_ in dw.items():
            by_letter.setdefault(code_[0], set()).update(ws_)
        nw = note_words(prompt)
        ids_cpu, n_o = build_sequence(tok, prompt, trace)
        ids_o = ids_cpu.to(model.device)
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
        cache, snap = prefill(model, ids_o, tap)
        offs = prompt_offsets(tok, prompt)
        log(f"{ex}: {ids_o.shape[1]:,} tokens; {len(nw)} note words; P2C events {len(cand)}; prefill {time.time() - t0:.0f}s")
        pairs = {}
        for i in cand:
            pairs.setdefault((events[i].code, events[i].sibling), []).append(i)
        recs = []
        for (c, s), evs in pairs.items():
            r_pair = np.random.default_rng(int.from_bytes((ex + c + s).encode()[-6:], "little"))
            ch, info = choose_words(nw, dw, c, s, r_pair, by_letter)
            base = {"code": c, "sibling": s, **info}
            if ch is None:
                recs += [{**base, "event": i, "status": "no_contrastive_evidence"} for i in evs]; continue
            edits = {}
            for v, wi in ch.items():
                res, why = filler_edit(tok, prompt, trace, ids_cpu, n_o, offs, [(nw[j][0], nw[j][1]) for j in wi])
                text = " ".join(sorted({nw[j][2] for j in wi}))
                edits[v] = (res, why, text, len(wi))
            ok_v = {v: e for v, e in edits.items() if e[0] is not None}
            if "evidence" not in ok_v:
                recs += [{**base, "event": i, "status": f"evidence_{edits['evidence'][1]}"} for i in evs]; continue
            a0 = min(e[0][1] for e in ok_v.values())
            qas = [n_o + events[i].q for i in evs]
            keep = torch.as_tensor([qa - a0 for qa in qas], device=model.device)

            def read(ids_x, spec=None):
                restore(cache, snap)
                scorer.crop_to(cache, a0)
                x = ids_x[:, a0:max(qas) + 1]
                if spec is not None:
                    with tap.patching(spec):
                        lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0].float()
                else:
                    lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0].float()
                return [float(Scorer.margin(lg[j], events[i].target_id, events[i].competitor_ids)) for j, i in enumerate(evs)]

            spec = tap.spec_for(heads, [qa - a0 for qa in qas]) if heads else None
            m_id = read(ids_o)
            m_id_abl = read(ids_o, spec) if spec else [None] * len(evs)
            restore(cache, snap)
            m_clean = [float(scorer.margin(scorer.step(cache, ids_o, qa), events[i].target_id, events[i].competitor_ids))
                       for qa, i in zip(qas, evs)]
            out_v = {}
            for v, (res, why, text, nt) in edits.items():
                if res is None:
                    out_v[v] = {"status": why}; continue
                ids_e = res[0].to(model.device)
                out_v[v] = {"status": "ok", "m": read(ids_e), "m_abl": read(ids_e, spec) if spec else [None] * len(evs),
                            "span_tokens": [res[1], res[2]], "n_words": nt, "text": text[:300]}
            for j, i in enumerate(evs):
                rec = {**base, "event": i, "q": events[i].q, "status": "ok", "crop": a0, "m_clean": m_clean[j],
                       "m_ident": m_id[j], "m_ident_abl": m_id_abl[j]}
                for v, o in out_v.items():
                    if o["status"] != "ok":
                        rec[f"{v}_status"] = o["status"]; continue
                    rec[f"m_{v}"] = o["m"][j]; rec[f"m_{v}_abl"] = o["m_abl"][j]
                    rec[f"{v}_span"] = o["span_tokens"]; rec[f"{v}_nwords"] = o["n_words"]; rec[f"{v}_words"] = o["text"]
                recs.append(rec)
        restore(cache, snap)
        ok = [r for r in recs if r["status"] == "ok"]
        dev = [abs(r["m_ident"] - r["m_clean"]) for r in ok]
        eff = lambda v: np.median([r["m_ident"] - r[f"m_{v}"] for r in ok if f"m_{v}" in r]) if any(f"m_{v}" in r for r in ok) else float("nan")
        log(f"    {len(pairs)} code pairs, {len(ok)} events read ({len(recs) - len(ok)} skipped); |ident - clean| max "
            f"{max(dev) if dev else float('nan'):.3f}; median effect evidence {eff('evidence'):+.3f}, control {eff('control'):+.3f}, "
            f"sibling {eff('sibling'):+.3f}; {time.time() - t0:.0f}s")
        atomic_write(nd / "evidence_edit.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
        (nd / "evidence_edit.done").write_text("ok")
        del cache, snap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
