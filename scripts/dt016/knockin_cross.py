"""DT-016 fixed-ranking knock-in, copied from scripts/knockin_bins.py.

Default arguments preserve the source measurement and random draws. --global-ki-only, for the ranking-by-checkpoint crossing,
requires --no-attr and --bins 40 and records only clean, corr, all, and ki_global: necessity, random, bottom, local, and exact
passes are skipped. The source file and its earlier locks are untouched. See PLAN/DT-016-M4-VALIDATION.md §3.

Pass 1 (attribute_heads.py) ranked heads and, at P1 events only, mean-ablated each note's OWN
top-k (necessity) or everything but it (sufficiency by isolation, which fails: the sparse set
sits on a broad base). This pass runs, at P1, P2 and P2C events of every note:

  necessity   mean-ablate at the event (a) the GLOBAL contrast top-k of the event's kind --
              head_sets_contrast.json, the set distillation consumes -- (b) the note's own
              top-k, (c) count-matched random heads, (d) the global bottom-k. Margin destroyed.
  knock-in    sufficiency by denoising (Heimersheim & Nanda 2024): the corrupted run is a
              DIFFERENT note's context at a matched event whose decision is a different
              chapter letter (P1) or digit (P2/P2C) -- a resample corruption. The clean run's
              per-head outputs at q are written into that run for the top-k heads (global /
              own / random / bottom) and the CLEAN decision's margin is read off. Knocking in
              all 1,600 heads is the ceiling: it reproduces the clean residual stream at q
              (the MLPs then see clean inputs), so recovery is reported relative to it.
  exact       single-head exact mean-ablation for the P2C candidates (top-40 by |A| plus the
              global top-16), completing the contrastive importances the way P1's were done.

Per note: patch2.jsonl (every patched margin), exact2.npz (the refinements), meta2.json, and
pass2.done written last as the done-marker. Resumable; --shard i/n; --stop-after seconds.
Donor for note i is the next pass-1-complete note in manifest order (cyclic) -- fixed, so a
resumed run makes the same choice.

--no-attr (DT-001 §6): run on notes that carry no pass 1. Pass 1 feeds this pass exactly three
things -- the note list, an events drift guard, and the per-note attribution A behind the `local`
(note's own top-k) configs and the exact single-head refinement. The M4 table reads only the
`global` / `random` / `bottom` configs, so under --no-attr the `local` configs and the exact
refinement are skipped (no exact2.npz is written; events.jsonl is written here instead, as the
guard for later passes) and every reported number is the same measurement. The random draws are
unchanged: the rng is consumed in the same order. The note list is then every note of --split in
the manifest (cyclic donors over that list), so a 150-note run and a 20-note pass-1 run share
donors except at the wrap-around.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from attribute_heads import BINS, Scorer, atomic_write, build_sequence, load_model, log  # noqa: E402  (BINS may be narrowed by --bins)
from mistill.events import events_to_records                                         # noqa: E402
from mistill.tasks import TASK_NAMES, get_task                                         # noqa: E402
from mistill.intervene import HeadTap                                                  # noqa: E402
from cross_mode import check_cross_args, event_sets                                   # noqa: E402

KINDS = ("P1", "P2", "P2C")        # the ICD kinds; main() rebinds this module global to the task's event kinds
CONFIGS = ("global", "local", "random", "bottom")
COMPATIBLE = {"P1": ("P1",), "P2": ("P2", "P2C"), "P2C": ("P2", "P2C")}


def head_index(label, H):
    l, h = label[1:].split("H")
    return int(l) * H + int(h)


def global_rankings(path, H):
    sets = json.loads(Path(path).read_text())
    return {k: np.array([head_index(x, H) for x in sets[k]["ranking_contrast"]]) for k in KINDS if k in sets}


def select_events(events, rng, max_p2, max_p2c, allowed=None):
    """All P1 events (when the task has them); P2 and P2C capped per note by a seeded random subset.
    `allowed` (a set of event indices, --site): select only among those (indices stay the note's own)."""
    idx = {k: [i for i, e in enumerate(events) if e.kind == k and (allowed is None or i in allowed)] for k in KINDS}
    sel = list(idx.get("P1", []))
    for k, cap in (("P2", max_p2), ("P2C", max_p2c)):
        ids = idx.get(k, [])
        if cap and len(ids) > cap:
            ids = sorted(int(x) for x in rng.choice(ids, size=cap, replace=False))
        sel += ids
    return sorted(sel, key=lambda i: -events[i].q)


def choose_donor(e, tok_q, d_events, d_tokq, compatible=None):
    """A donor event of a compatible kind whose decision is different; prefer the same input
    token at q, then the same character depth; ties broken by the later position. `compatible`
    is the task's rule (tasks.icd reproduces COMPATIBLE + the P1 same-letter exclusion)."""
    best, best_key = None, None
    for j, d in enumerate(d_events):
        if compatible is not None:
            if not compatible(e, d):
                continue
        else:
            if d.kind not in COMPATIBLE[e.kind] or d.target_id == e.target_id:
                continue
            if e.kind == "P1" and d.code[:1] == e.code[:1]:
                continue
        key = (int(d_tokq[j] == tok_q), int(e.kind == "P1" or d.char_index == e.char_index), d.q)
        if best_key is None or key > best_key:
            best, best_key = j, key
    return best, best_key


def prefill(model, ids, tap=None):
    cache = DynamicCache(config=model.config)
    kw = dict(past_key_values=cache, use_cache=True, logits_to_keep=1)   # full-vocab logits at 110k
    with torch.no_grad():                                                # positions are ~33 GB: OOM on
        if tap is not None:                                              # a 95 GiB card with two caches
            with tap.capturing_mean():
                model(input_ids=ids, **kw)
        else:
            model(input_ids=ids, **kw)
    snap = [(lay.keys, lay.values) for lay in cache.layers]
    return cache, snap


def restore(cache, snap):
    for lay, (k, v) in zip(cache.layers, snap):
        lay.keys, lay.values = k, v


def run_note(args, model, tok, scorer, tap, inv, m, dm, data, run, out, G):
    ex, dex = m["example_id"], dm["example_id"]
    nd = out / ex
    t0 = time.time()
    write_events = False
    H, L = tap.n_heads, len(tap.layers)
    NH = L * H
    dev = model.device

    trace = (run / "examples" / ex / "trace.txt").read_text()
    task = args.task_obj
    events, summ = task.extract_events(trace, tok, task.example_context(inv, m["example_id"]), m["gold"], seed=0, example_id=m["example_id"])
    summ = {k: v for k, v in summ.items() if k != "surfaces"}
    nd.mkdir(parents=True, exist_ok=True)              # a --no-attr note has no directory yet
    ef = nd / "events.jsonl"
    if ef.exists():
        stored = [json.loads(l) for l in ef.read_text().splitlines()]
        if [(r["kind"], r["q"], r["target_id"]) for r in stored] != [(e.kind, e.q, e.target_id) for e in events]:
            raise RuntimeError(f"{ex}: regenerated events differ from pass-1 events.jsonl -- rankings would misalign")
    elif not args.no_attr:
        raise FileNotFoundError(f"{ex}: no pass-1 events.jsonl (use --no-attr to run notes without a causal pass)")
    else:                                              # the same record pass 1 writes, as the guard for later passes;
        write_events = True                            # rewritten at the end with the clean margins this pass measures
    d_trace = (run / "examples" / dex / "trace.txt").read_text()
    d_events, _ = task.extract_events(d_trace, tok, task.example_context(inv, dm["example_id"]), dm["gold"], seed=0, example_id=dm["example_id"])
    if args.site:                                      # --site: donors from the same site (DT-004 MuSiQue: the answer line)
        d_events = [d for d in d_events if (getattr(d, "site", "") or "") == args.site]

    has_attr = (nd / "attr.npz").exists()
    if has_attr:
        z = np.load(nd / "attr.npz")
        A = z["A"]
        M = np.where(np.isfinite(z["EX"]), z["EX"], A) if "EX" in z.files else A
        kinds = z["kind"].astype(str)
        local = {k: np.argsort(-(-M[kinds == k]).mean(0)) for k in KINDS if (kinds == k).any()}
    else:
        A, local = None, {}

    rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 1)
    allowed = {i for i, e in enumerate(events) if (getattr(e, "site", "") or "") == args.site} if args.site else None
    sel = select_events(events, rng, args.max_p2, args.max_p2c, allowed)
    n_sel = {k: sum(events[i].kind == k for i in sel) for k in KINDS}
    exact_kinds = set() if args.global_ki_only else ((set(args.exact_kinds.split(",")) if args.exact_kinds else set()) if has_attr else set())

    ids_o, n_o = build_sequence(tok, (data / ex / "prompt.txt").read_text(), trace)
    ids_d, n_d = build_sequence(tok, (data / dex / "prompt.txt").read_text(), d_trace)
    ids_o, ids_d = ids_o.to(dev), ids_d.to(dev)
    log(f"{ex}: {ids_o.shape[1]:,} tokens; selected " + " ".join(f"{k} {n_sel.get(k, 0)}/{summ.get(k, 0)}" for k in KINDS)
        + f"; NULL {summ.get('NULL', 0)}; donor {dm['example_id']}")

    # Memory (RTX Pro 6000, 95 GiB): weights 27.5 GiB, each 110k-token cache 17 GiB. A single-token
    # forward appends by concatenation, so old + new copies of that context coexist during the
    # step. Own events run in decreasing q, so the own cache is only cropped (no snapshot: 2 copies
    # at most). Donor positions are not monotone, so the donor keeps a snapshot and is restored
    # before every donor step (snapshot + new = 2 copies). Peak = weights + 3 caches = 78.5 GiB;
    # holding the donor's grown copy across steps made it 4 caches = 95.5 GiB and OOMed.
    cache_o, snap_o = prefill(model, ids_o, tap)          # own context, with the mean-ablation baseline
    del snap_o                                            # (binding it to `_` kept a 17 GB copy alive: OOM)
    cache_d, snap_d = prefill(model, ids_d)               # donor context (no mean: keep the baseline clean)
    log(f"    prefills {time.time()-t0:.0f}s" + (f", GPU allocated {torch.cuda.memory_allocated()/2**30:.1f} GiB"
                                                 if torch.cuda.is_available() else ""))
    d_tokq = [int(ids_d[0, n_d + d.q]) for d in d_events]

    recs = []
    EX2 = np.full((len(events), NH), np.nan, dtype=np.float32)
    n_patch = n_exact = n_nodonor = 0
    pairs = lambda hs: [(int(j) // H, int(j) % H) for j in hs]
    for i in sel:
        e = events[i]
        qa = n_o + e.q
        tok_q = int(ids_o[0, qa])
        tgt, comps = e.target_id, e.competitor_ids
        base = {"event": i, "kind": e.kind}

        # clean forward at q: margin + every head's output (the values to knock in)
        with tap.capturing():
            logits = scorer.step(cache_o, ids_o, qa)
        m_clean = float(scorer.margin(logits, tgt, comps))
        vals = dict(tap.captured)
        recs.append({**base, "config": "clean", "margin": m_clean})

        # the four count-matched sets per bin
        Gk = G[e.kind]
        # the rng draw comes first and unconditionally, so --no-attr keeps the same random sets
        sets_k = event_sets(Gk, BINS, NH, rng, args.global_ki_only, has_attr, local.get(e.kind))

        # necessity: mean-ablate the set in the note's own context
        if not args.global_ki_only:
            for k in sets_k:
                for name, hs in sets_k[k].items():
                    mg = scorer.patched_margin(cache_o, ids_o, qa, tgt, comps, pairs(hs))
                    recs.append({**base, "k": k, "config": f"nec_{name}", "margin": mg}); n_patch += 1

        # exact single-head refinement (completing the importances for these kinds)
        if e.kind in exact_kinds:
            cand = list(np.argsort(-np.abs(A[i]))[: args.exact_topk]) + list(Gk[: args.exact_global])
            for j in dict.fromkeys(int(c) for c in cand):
                EX2[i, j] = scorer.patched_margin(cache_o, ids_o, qa, tgt, comps, [(j // H, j % H)]) - m_clean
                n_exact += 1

        # knock-in: the clean heads' outputs written into the donor context at a matched event
        j, key = choose_donor(e, tok_q, d_events, d_tokq, compatible=task.donor_compatible)
        if j is None:
            recs.append({**base, "config": "no_donor"}); n_nodonor += 1
            continue
        d = d_events[j]
        qd = n_d + d.q
        ids_mix = ids_d.clone(); ids_mix[0, qd] = tok_q            # run the clean input token at the donor position

        def dstep(spec=None):
            restore(cache_d, snap_d)          # before EVERY donor step: the concatenation inside the forward
            return scorer.step(cache_d, ids_mix, qd, patch_spec=spec)   # needs old + new; never hold a third copy

        m_corr = float(scorer.margin(dstep(), tgt, comps))
        m_all = float(scorer.margin(dstep(tap.spec_all(0, vals)), tgt, comps))
        recs.append({**base, "config": "corr", "margin": m_corr, "donor": dex, "donor_event": j,
                     "donor_kind": d.kind, "donor_code": d.code, "token_match": bool(key[0]), "depth_match": bool(key[1])})
        recs.append({**base, "config": "all", "margin": m_all})
        for k in sets_k:
            for name, hs in sets_k[k].items():
                mg = float(scorer.margin(dstep(tap.spec_for(pairs(hs), 0, vals)), tgt, comps))
                recs.append({**base, "k": k, "config": f"ki_{name}", "margin": mg}); n_patch += 1
        restore(cache_d, snap_d)                                     # drop the grown donor copy
    log(f"    {len(sel)} events: {n_patch} set patches, {n_exact} exact single-head, {n_nodonor} without donor, "
        f"{time.time()-t0:.0f}s" + (f", GPU peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB"
                                    if torch.cuda.is_available() else ""))

    atomic_write(nd / "patch2.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
    if has_attr:                                       # the refinement merges into pass-1 A; meaningless without it
        np.savez_compressed(nd / "exact2.tmp.npz", EX=EX2, kind=np.array([e.kind for e in events]),
                            q=np.array([e.q for e in events]))
        (nd / "exact2.tmp.npz").replace(nd / "exact2.npz")
    (nd / "meta2.json").write_text(json.dumps({
        "example_id": ex, "donor": dex, "selected": n_sel, "bins": BINS,
        "configs": ("global",) if args.global_ki_only else CONFIGS, "global_ki_only": args.global_ki_only,
        "max_p2": args.max_p2, "max_p2c": args.max_p2c, "exact_kinds": sorted(exact_kinds),
        "exact_topk": args.exact_topk, "exact_global": args.exact_global, "n_exact": n_exact,
        "n_without_donor": n_nodonor, "no_attr": not has_attr, "site": args.site, "seconds": round(time.time() - t0, 1)}, indent=2))
    if write_events:                                   # pass 1's record plus this pass's clean margin where it has one
        clean = {r["event"]: r["margin"] for r in recs if r["config"] == "clean"}
        ev = events_to_records(events)
        for i, r in enumerate(ev):
            if i in clean:
                r["margin"] = clean[i]
        atomic_write(ef, "".join(json.dumps(r) + "\n" for r in ev).encode())
    (nd / "pass2.done").write_text("ok")
    del cache_o, cache_d, snap_d
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"    {ex} done in {time.time()-t0:.0f}s")


def main() -> int:
    global BINS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True, help="the pass-1 HD-001 directory; pass-2 files are added per note")
    ap.add_argument("--sets", default="", help="head_sets_contrast.json (default: <out>/head_sets_contrast.json)")
    ap.add_argument("--max-p2", type=int, default=50, help="P2 events per note (seeded random subset; 0 = all)")
    ap.add_argument("--max-p2c", type=int, default=40, help="P2C events per note (0 = all)")
    ap.add_argument("--exact-kinds", default="P2C", help="kinds given exact single-head refinement")
    ap.add_argument("--exact-topk", type=int, default=40)
    ap.add_argument("--exact-global", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="", help="restrict to one manifest split (e.g. test); default: all splits")
    ap.add_argument("--bins", default="", help="comma-separated k for the set bins (default: all of %s). The M4 table reads k = 8 and 40; the rng draw per bin means a different bin list gives different random sets, so use one list for every arm of a comparison" % ",".join(map(str, BINS)))
    ap.add_argument("--no-attr", action="store_true", help="run notes that have no pass-1 attr.npz: the local configs and the exact refinement are skipped, every reported (global / random / bottom) number is unchanged")
    ap.add_argument("--global-ki-only", action="store_true", help="DT-016: only global knock-in at k=40; requires --no-attr and --bins 40")
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--site", default="", help="DT-004 MuSiQue: measure only events (and donors) of this site, e.g. final; default every site")
    ap.add_argument("--shard", default="", help="i/n: process notes with index %% n == i")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char", help="token: prefix trie over the model's own tokenisation (cross-family students)")
    ap.add_argument("--task", choices=TASK_NAMES, default="icd", help="task registry entry (mistill.tasks); icd = the existing path")
    args = ap.parse_args()
    global KINDS
    args.task_obj = get_task(args.task); KINDS = tuple(args.task_obj.spec.event_kinds)
    if args.bins:
        BINS = tuple(int(x) for x in args.bins.split(","))
    check_cross_args(args, BINS)
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    if args.split:            # must match the pass-1 filter or the donor cycle changes
        manifest = [m for m in manifest if m.get("split") == args.split]
        if not manifest:
            raise SystemExit(f"no manifest rows with split={args.split!r}")
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    order = [m for m in manifest if m["example_id"] in have
             and (args.no_attr or (out / m["example_id"] / "attr.npz").exists())]
    if not order:
        raise SystemExit("no notes to run (no pass-1 attr.npz under --out; pass --no-attr to run without one)")
    donor = {m["example_id"]: order[(i + 1) % len(order)] for i, m in enumerate(order)}
    if args.limit:                     # same rule as pass 1: limit scopes the job, not the lane
        order = order[: args.limit]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "pass2.done").exists()]
    n_done = len(order) - len(todo)
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    log(f"pass 2: {len(order)} {'manifest' if args.no_attr else 'pass-1'} notes, {n_done} done, {len(todo)} to do"
        + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    scorer = Scorer(model, tap)
    inv = args.task_obj.load_inventory(data, tok, mode=args.event_mode)
    G = global_rankings(args.sets or out / "head_sets_contrast.json", tap.n_heads)
    if set(KINDS) - set(G):
        raise RuntimeError(f"head_sets_contrast.json lacks rankings for {set(KINDS) - set(G)}")
    log(f"task {args.task}: inventory {len(getattr(inv, 'codes', getattr(inv, 'examples', [])))} entries; global rankings for {sorted(G)}")
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n-1} notes -- pausing; rerun to resume"); return 0
        if (out / m["example_id"] / "pass2.done").exists():          # another lane got there first
            log(f"{m['example_id']}: done by another lane, skipping"); continue
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
        run_note(args, model, tok, scorer, tap, inv, m, donor[m["example_id"]], data, run, out, G)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
