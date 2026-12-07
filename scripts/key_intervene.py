#!/usr/bin/env python3
"""S2-A (rebuttal Stage 3/5): key-side intervention on the named read-side heads, teacher-forced.

The paper names two read-side roles from attention (M2): a REGION READER at the chapter decision (P1; L26H36 on the
teacher) that attends to the emitted code's chapter block of the inventory, and a NEAR-MISS LOOP-BACK at the
contrastive decision (P2C; L30H11, L38H39) that attends back to the earlier trace mention of the sibling. This pass
asks whether those keys are what the head's causal effect runs through: at the decision position q, the named head
is made unable to attend to the named key positions (removed from its softmax, attention renormalized over the rest;
`mistill.keymask`), against matched random keys, and against mean-ablating the head's whole output (HeadTap).

Key sets (the read-side categories of read_side.py, so the names match M2):
  P1, region heads   region   = every inventory-block token owned by a code of the emitted code's chapter
                     rand     = the same number of block tokens from whole lines of OTHER chapters (seeded)
  P2C, near-miss     trace    = every earlier trace token of a mention of the sibling (trace_sibling)
                     rand_tr  = the same number of tokens from earlier mentions of OTHER codes, whole runs (seeded)
                     line     = the sibling's inventory line (blk_sibling_line)
                     rand_ln  = a same-chapter line of another code, matched length (seeded)
P2C events are the W3.2 subset (same seed and cap as prefix_edit.py), so the two instruments read the same events.
For P2C the head set is also intervened as a whole ("SET").

Per event and head: m_clean (unmasked), m_abl (head mean-ablated at q; its whole effect E = m_clean - m_abl),
m_ref (masked path with an EMPTY key set -- the same SDPA kernel as the masked reads; the reference for every
key-side effect), and m_<set> per key set: effect D_set = m_ref - m_<set>, share = D_set / E.
Records per note: key_intervene.jsonl, key_intervene.done; resumable; --shard i/n.

  python scripts/key_intervene.py --model models/Qwen3-14B --data data/mimic4/tr006 --run-dir artifacts/TR-006 \
      --out artifacts/REBUTTAL/S2-A/teacher --p1-heads L26H36 --p2c-heads L30H11,L38H39 --limit 2 --selftest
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
from read_side import prompt_categories, trace_mentions                              # noqa: E402
from mistill.events import Inventory, extract_events                                 # noqa: E402
from mistill.intervene import HeadTap                                                # noqa: E402
from mistill.keymask import KeyMask                                                  # noqa: E402


def parse_head(s):
    m = re.fullmatch(r"L(\d+)H(\d+)", s.strip())
    return (int(m.group(1)), int(m.group(2)))


def empty_spec(heads):
    """Mask spec that builds the mask for every head in `heads` but removes no key (the reference read)."""
    spec = {}
    for (l, h) in heads:
        spec.setdefault(l, []).append((h, []))
    return spec


def fill_matched(n, groups, rng):
    """Take whole groups (lists of positions) in a seeded random order until >= n positions, cut to n.
    Returns (positions, short) -- short is True when the groups hold fewer than n positions in all."""
    order = rng.permutation(len(groups)) if groups else []
    out = []
    for gi in order:
        out.extend(groups[gi])
        if len(out) >= n:
            break
    return sorted(out[:n]), len(out) < n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p1-heads", default="L26H36")
    ap.add_argument("--p2c-heads", default="L30H11,L38H39")
    ap.add_argument("--max-p1", type=int, default=0, help="P1 events per note (seeded subset; 0 = all)")
    ap.add_argument("--max-p2c", type=int, default=20, help="P2C events with an earlier sibling mention (W3.2's subset)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char")
    ap.add_argument("--selftest", action="store_true", help="on the first note: check the mask path, then continue")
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
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "key_intervene.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    log(f"key intervene: {len(order)} notes, {len(order) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    km = KeyMask(model); km.attach()
    scorer = Scorer(model, tap)
    inv_list = json.loads((data / "inventory.json").read_text())
    inv = Inventory([c for c, _ in inv_list], tok, mode=args.event_mode)
    inv_codes = set(inv.codes)
    p1_heads = [parse_head(h) for h in args.p1_heads.split(",") if h.strip()]
    p2c_heads = [parse_head(h) for h in args.p2c_heads.split(",") if h.strip()]
    lab = lambda lh: f"L{lh[0]}H{lh[1]}"
    selftest_pending = args.selftest
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes -- pausing; rerun to resume"); return 0
        ex = m["example_id"]; nd = out / ex; nd.mkdir(exist_ok=True)
        if (nd / "key_intervene.done").exists():
            continue
        t0 = time.time()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        prompt = (data / ex / "prompt.txt").read_text()
        events, summ = extract_events(trace, tok, inv, m["gold"], seed=0)
        pcat, owner, n_prompt = prompt_categories(tok, prompt, inv_codes)
        mentions, _ = trace_mentions(trace, tok, inv_codes)
        by_code = {}
        for x, code in owner.items():
            by_code.setdefault(code, []).append(x)
        lines = {c: sorted(v) for c, v in by_code.items()}
        # P2C: W3.2's subset (prefix_edit.py: same rng seed, same cap, same call)
        cand = [i for i, e in enumerate(events) if e.kind == "P2C" and any(p < e.q for p in e.N_positions)]
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 7)
        if args.max_p2c and len(cand) > args.max_p2c:
            cand = sorted(rng.choice(cand, size=args.max_p2c, replace=False).tolist())
        p1 = [i for i, e in enumerate(events) if e.kind == "P1"]
        rng1 = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 11)
        if args.max_p1 and len(p1) > args.max_p1:
            p1 = sorted(rng1.choice(p1, size=args.max_p1, replace=False).tolist())
        ids, n_p = build_sequence(tok, prompt, trace)
        assert n_p == n_prompt, (n_p, n_prompt)
        ids = ids.to(model.device)
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
        cache, snap = prefill(model, ids, tap)
        log(f"{ex}: {ids.shape[1]:,} tokens; P1 {len(p1)}, P2C with an earlier sibling mention {len(cand)}; "
            f"{len(owner):,} block tokens; prefill {time.time() - t0:.0f}s")

        def mstep(qa, tgt, comps, spec=None):
            restore(cache, snap)
            if spec is None:
                return float(scorer.margin(scorer.step(cache, ids, qa), tgt, comps))
            with km.masking(spec):
                return float(scorer.margin(scorer.step(cache, ids, qa), tgt, comps))

        def abl(qa, tgt, comps, heads):
            restore(cache, snap)
            return scorer.patched_margin(cache, ids, qa, tgt, comps, heads)

        if selftest_pending:
            selftest_pending = False
            e = events[(p1 + cand)[0]]
            qa = n_prompt + e.q; tgt, comps = e.target_id, e.competitor_ids
            (l, h) = (p1_heads + p2c_heads)[0]
            m0 = mstep(qa, tgt, comps)
            m_pass = mstep(qa, tgt, comps, {l + 1000: [(h, [])]})          # active context, layer not in spec
            m_empty = mstep(qa, tgt, comps, {l: [(h, [])]})               # mask built, nothing removed
            calls0 = km.calls
            pos = [x for x in range(8, qa - 1, 7)]                        # a spread of keys, sink excluded
            restore(cache, snap)
            with km.masking({l: [(h, [])]}), tap.capturing():
                scorer.step(cache, ids, qa)
            ref = tap.captured[l].view(tap.n_heads, tap.head_dim).float()
            restore(cache, snap)
            with km.masking({l: [(h, pos)]}), tap.capturing():
                scorer.step(cache, ids, qa)
            msk = tap.captured[l].view(tap.n_heads, tap.head_dim).float()
            other = [x for x in range(tap.n_heads) if x != h]
            d_other = float((ref[other] - msk[other]).abs().max())
            d_head = float((ref[h] - msk[h]).abs().max())
            ok = (abs(m_pass - m0) == 0.0 and abs(m_empty - m0) < 0.05 and d_other == 0.0 and d_head > 0 and km.calls > calls0)
            log(f"SELFTEST {'PASS' if ok else 'FAIL'}: pass-through |dm| {abs(m_pass - m0):.4f} (must be 0); empty mask |dm| "
                f"{abs(m_empty - m0):.4f} (kernel noise, < 0.05); other heads of L{l} max |d| {d_other:.3g} (must be 0); "
                f"masked head max |d| {d_head:.3g} (must be > 0); mask calls {km.calls}")
            atomic_write(out / "SELFTEST.json", json.dumps({"ok": ok, "m_clean": m0, "m_pass": m_pass, "m_empty": m_empty,
                         "d_other": d_other, "d_head": d_head, "note": ex, "head": lab((l, h))}).encode())
            if not ok:
                return 2

        recs = []
        # ---------------- P1: region heads
        for i in p1:
            e = events[i]; qa = n_prompt + e.q; tgt, comps = e.target_id, e.competitor_ids
            letter = e.code[0]
            region = sorted(x for c, xs in lines.items() if c[0] == letter for x in xs)
            others = [xs for c, xs in lines.items() if c[0] != letter]
            r = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") * 1000 + i)
            rand, short = fill_matched(len(region), others, r)
            m_clean = mstep(qa, tgt, comps)
            for (l, h) in p1_heads:
                rec = {"kind": "P1", "event": i, "code": e.code, "q": e.q, "head": lab((l, h)), "m_clean": m_clean,
                       "m_abl": abl(qa, tgt, comps, [(l, h)]), "m_ref": mstep(qa, tgt, comps, {l: [(h, [])]}),
                       "n_region": len(region), "n_rand": len(rand), "rand_short": short}
                rec["m_region"] = mstep(qa, tgt, comps, {l: [(h, region)]})
                rec["m_rand"] = mstep(qa, tgt, comps, {l: [(h, rand)]})
                recs.append(rec)
        # ---------------- P2C: near-miss heads, one at a time and as a set
        for i in cand:
            e = events[i]; qa = n_prompt + e.q; tgt, comps = e.target_id, e.competitor_ids
            trace_sib = sorted(n_prompt + t for c, toks in mentions if c == e.sibling for t in toks if n_prompt + t < qa)
            other_runs = [[n_prompt + t for t in toks if n_prompt + t < qa] for c, toks in mentions
                          if c not in (e.code, e.sibling)]
            other_runs = [g for g in other_runs if g]
            sib_line = lines.get(e.sibling, [])
            same_ch = [xs for c, xs in lines.items() if c[0] == e.code[0] and c not in (e.code, e.sibling)]
            r = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") * 1000 + i)
            rand_tr, short_tr = fill_matched(len(trace_sib), other_runs, r)
            rand_ln, short_ln = fill_matched(len(sib_line), same_ch, r)
            m_clean = mstep(qa, tgt, comps)
            sets = {"trace": trace_sib, "rand_tr": rand_tr, "line": sib_line, "rand_ln": rand_ln}
            groups = [((l, h),) for (l, h) in p2c_heads] + ([tuple(p2c_heads)] if len(p2c_heads) > 1 else [])
            for g in groups:
                heads = list(g)
                rec = {"kind": "P2C", "event": i, "code": e.code, "sibling": e.sibling, "q": e.q,
                       "head": "SET" if len(heads) > 1 else lab(heads[0]), "heads": [lab(x) for x in heads],
                       "m_clean": m_clean, "m_abl": abl(qa, tgt, comps, heads),
                       "m_ref": mstep(qa, tgt, comps, empty_spec(heads)),
                       **{f"n_{k}": len(v) for k, v in sets.items()}, "rand_tr_short": short_tr, "rand_ln_short": short_ln}
                for k, v in sets.items():
                    if not v:
                        rec[f"m_{k}"] = None; continue
                    spec = {}
                    for (l, h) in heads:
                        spec.setdefault(l, []).append((h, v))
                    rec[f"m_{k}"] = mstep(qa, tgt, comps, spec)
                recs.append(rec)
        restore(cache, snap)

        def eff(rs, key):
            v = [r["m_ref"] - r[key] for r in rs if r.get(key) is not None]
            return f"{np.median(v):+.3f}" if v else "n/a"
        p1r = [r for r in recs if r["kind"] == "P1"]
        p2r = [r for r in recs if r["kind"] == "P2C" and r["head"] != "SET"]
        log(f"    P1 {len(p1r)} reads: head effect median {np.median([r['m_clean'] - r['m_abl'] for r in p1r]) if p1r else float('nan'):+.3f}, "
            f"region {eff(p1r, 'm_region')}, rand {eff(p1r, 'm_rand')} | P2C {len(p2r)} reads: head effect median "
            f"{np.median([r['m_clean'] - r['m_abl'] for r in p2r]) if p2r else float('nan'):+.3f}, trace {eff(p2r, 'm_trace')}, "
            f"rand_tr {eff(p2r, 'm_rand_tr')}, line {eff(p2r, 'm_line')}, rand_ln {eff(p2r, 'm_rand_ln')}; {time.time() - t0:.0f}s")
        atomic_write(nd / "key_intervene.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
        (nd / "key_intervene.done").write_text("ok")
        del cache, snap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
