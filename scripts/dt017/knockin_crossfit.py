#!/usr/bin/env python3
"""DT-017 patient-cross-fitted teacher map, adapted from DT-015's knockin_e.py.

Uses a frozen fold-local donor map: every donor belongs to a different patient in the target fold. --same-kind additionally
requires the donor event to have exactly the target kind. --kinds restricts measurement to one event kind for per-kind runs.

A copy of the measurement in scripts/knockin_bins.py (which earlier locks hash and which is not edited; playbook rule 74),
extended. On the same selected events (the same seeded subset), with fold-local donors and full-identifier random streams,
every event gets:

  necessity  the global top-k and bottom-k, two count-matched random sets and two layer-matched random sets per ranking,
             each ablated with three references:
               all     the mean over every position of the note's prompt + trace (the stored pass; intervene.py:71-76)
               trace   the mean over the note's TRACE positions only (R6 W2)
               res     resample ablation: the set's outputs replaced by the same heads' outputs at the matched donor
                       event of the next note (the knock-in donor, run on its own token)
  knock-in   the same sets (clean outputs written into the donor context).
  re-ranked  with --sets-tn (the top-letter-NULL re-ranking, rerank_null.py): its global and bottom sets plus its own
             two random and layer-matched controls, so no displayed ranking reuses another ranking's controls.

Each patched step also records whether the target is still the argmax among target + competitors (`am`), for the
flip counts. The reading is read_e.py's; the readings are fixed in the plan before any output.

Memory: one context resident at a time (≈ 2 caches at peak, ≈ 62 GiB on a 110k-token note; the stored pass held 3):
  D1 donor prefill   -> the donor events' natural head outputs (the resample values)
  O  own prefill     -> means (all + trace), clean margins and outputs, every necessity
  D2 donor prefill   -> corrupted, ceiling and knock-in margins
so the pass fits an 80 GB card. Per note: patch_e.jsonl, meta_e.json, then pass_e.done (the marker). Resumable;
--shard i/n; --stop-after seconds. Prints counts and timings only.

  python scripts/dt017/knockin_crossfit.py --model $D/models/Qwen3-14B --data $D/data/mimic4/tr006_foldA --run-dir $A/TR-006 \\
      --stored $A/HD-001 --donor-map $A/DT-017/internal/donor_primary.json --out $A/DT-017/E_foldA [--shard i/n]
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from attribute_heads import Scorer, atomic_write, build_sequence, load_model, log  # noqa: E402
from knockin_bins import choose_donor, global_rankings, prefill, restore, select_events  # noqa: E402
from mistill.intervene import HeadTap  # noqa: E402
from mistill.tasks import get_task  # noqa: E402
from controls import control_rng  # noqa: E402

STORED_BINS = (3, 8, 16, 40, 100)   # the stored pass's bin list: the random draws are consumed for every one of them
EVAL_BINS = (3, 8, 40, 100)          # the bins read here (Table 1's main-text rows)
SETS = ("global", "random", "lmrandom", "bottom")
SOURCES = ("all", "trace", "res")
LM_SALT = 0x5EED15


class ETap(HeadTap):
    """HeadTap that, in mean mode, also accumulates the mean over positions >= mean_lo (the trace), and whose mu()
    returns either reference (mu_source "all" = the stored pass's, or "trace"). Patch mode reads mu() through the
    override, so mean-ablation uses the chosen reference. The prefill must be ONE forward over the whole sequence
    (knockin_bins.prefill), so the trace slice is positions [mean_lo, T)."""

    def __init__(self, model, layers=None):
        super().__init__(model, layers)
        self.mean_lo = None
        self.mu_source = "all"
        self.tr_sum = {l: None for l in self.layers}
        self.tr_n = 0

    def reset_means(self):
        self.mean_sum = {l: None for l in self.layers}; self.mean_n = 0
        self.tr_sum = {l: None for l in self.layers}; self.tr_n = 0

    def _pre_hook(self, layer):
        base = super()._pre_hook(layer)

        def hook(module, args):
            if self.mode == "mean" and self.mean_lo is not None:
                x = args[0]
                s = x.detach().float()[:, self.mean_lo:].sum(dim=(0, 1))
                self.tr_sum[layer] = s if self.tr_sum[layer] is None else self.tr_sum[layer] + s
                if layer == self.layers[0]:
                    self.tr_n += x.shape[0] * max(x.shape[1] - self.mean_lo, 0)
            return base(module, args)
        return hook

    def mu(self, layer):
        if self.mu_source == "trace":
            if self.tr_sum[layer] is None or self.tr_n == 0:
                raise RuntimeError("no trace mean captured")
            return self.tr_sum[layer] / self.tr_n
        return super().mu(layer)


def lm_random(G, k, H, rng):
    """A layer-matched random set for the global top-k G[:k]: each head replaced by a uniformly drawn head of its own
    layer, the global top-k and earlier draws excluded. Returns head indices (layer * H + head)."""
    top = [int(j) for j in G[:k]]
    excl = set(top)
    out = []
    for j in top:
        l = j // H
        cand = [l * H + h for h in range(H) if (l * H + h) not in excl and (l * H + h) not in out]
        if not cand:
            raise ValueError(f"layer {l}: no head left for a layer-matched draw")
        out.append(int(cand[int(rng.integers(len(cand)))]))
    return np.array(out)


def step_rec(scorer, cache, ids, q, tgt, comps, spec=None):
    """(margin, target still argmax among target + competitors) of one patched (or clean) step."""
    lg = scorer.step(cache, ids, q, patch_spec=spec)
    m = float(scorer.margin(lg, tgt, comps))
    am = bool(lg[tgt] >= lg[torch.as_tensor(comps, device=lg.device)].max())
    return m, am


def run_note(args, model, tok, scorer, tap, inv, m, dm, data, run, out, G, Gtn):
    ex, dex = m["example_id"], dm["example_id"]
    nd = out / ex; nd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    H, L = tap.n_heads, len(tap.layers)
    NH = L * H
    dev = model.device
    task = args.task_obj
    trace = (run / "examples" / ex / "trace.txt").read_text()
    events, summ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
    sf = Path(args.stored) / ex / "events.jsonl"                      # the stored pass's events: the drift guard
    stored = [json.loads(l) for l in sf.read_text().splitlines()]
    if [(r["kind"], r["q"], r["target_id"]) for r in stored] != [(e.kind, e.q, e.target_id) for e in events]:
        raise RuntimeError("regenerated events differ from the stored pass's events.jsonl")
    d_trace = (run / "examples" / dex / "trace.txt").read_text()
    d_events, _ = task.extract_events(d_trace, tok, task.example_context(inv, dex), dm["gold"], seed=0, example_id=dex)

    rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little") + 1)   # event selection only; controls use full ids
    allowed = {i for i, e in enumerate(events) if e.kind in args.kinds} if args.kinds else None
    sel = select_events(events, rng, args.max_p2, args.max_p2c, allowed)
    ids_o, n_o = build_sequence(tok, (data / ex / "prompt.txt").read_text(), trace)
    ids_d, n_d = build_sequence(tok, (data / dex / "prompt.txt").read_text(), d_trace)
    ids_o, ids_d = ids_o.to(dev), ids_d.to(dev)
    d_tokq = [int(ids_d[0, n_d + d.q]) for d in d_events]
    pairs = lambda hs: [(int(j) // H, int(j) % H) for j in hs]

    # Two full-identifier random and layer-matched controls for every displayed ranking.
    sets, donor = {}, {}
    for i in sel:
        e = events[i]
        Gk = G[e.kind]
        s = {}
        for k in STORED_BINS:
            if k > NH:
                continue
            if k in EVAL_BINS:
                random0 = control_rng(ex, 0).choice(NH, size=k, replace=False)
                random1 = control_rng(ex, 1).choice(NH, size=k, replace=False)
                s[k] = {
                    "global": Gk[:k], "random_0": random0, "random_1": random1,
                    "lmrandom_0": lm_random(Gk, k, H, control_rng(ex, 2)),
                    "lmrandom_1": lm_random(Gk, k, H, control_rng(ex, 3)), "bottom": Gk[-k:],
                }
                if Gtn is not None:
                    s[k]["global_tn"] = Gtn[e.kind][:k]; s[k]["bottom_tn"] = Gtn[e.kind][-k:]
                    for j in (0, 1):
                        s[k][f"random_tn_{j}"] = control_rng(ex, 10 + j).choice(NH, size=k, replace=False)
                        s[k][f"lmrandom_tn_{j}"] = lm_random(Gtn[e.kind], k, H, control_rng(ex, 12 + j))
        sets[i] = s
        tok_q = int(ids_o[0, n_o + e.q])
        compatible = (lambda e, d: d.kind == e.kind and task.donor_compatible(e, d)) if args.same_kind else task.donor_compatible
        j, key = choose_donor(e, tok_q, d_events, d_tokq, compatible=compatible)
        donor[i] = (j, key, tok_q)
    recs = []

    # ---- D1: the donor events' natural head outputs (resample values)
    dvals = {}
    cache_d, snap_d = prefill(model, ids_d)
    for j in sorted({donor[i][0] for i in sel if donor[i][0] is not None}):
        restore(cache_d, snap_d)
        with tap.capturing():
            scorer.step(cache_d, ids_d, n_d + d_events[j].q)
        dvals[j] = dict(tap.captured)
    del cache_d, snap_d
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---- O: own context: means, clean, necessity under three references
    tap.reset_means(); tap.mean_lo = n_o
    cache_o, snap_o = prefill(model, ids_o, tap)
    del snap_o
    tap.mean_lo = None
    vals = {}
    n_patch = 0
    for i in sel:                                                     # decreasing q: the own cache is only cropped
        e = events[i]; qa = n_o + e.q; tgt, comps = e.target_id, e.competitor_ids
        base = {"event": i, "kind": e.kind}
        tap.mu_source = "all"
        with tap.capturing():
            mc, amc = step_rec(scorer, cache_o, ids_o, qa, tgt, comps)
        vals[i] = dict(tap.captured)
        recs.append({**base, "config": "clean", "margin": mc, "am": amc})
        j = donor[i][0]
        for k, s in sets[i].items():
            for name, hs in s.items():
                srcs = SOURCES if name in SETS else ("all",)
                for src in srcs:
                    if src == "res":
                        if j is None:
                            continue
                        spec = tap.spec_for(pairs(hs), 0, dvals[j])
                    else:
                        tap.mu_source = src
                        spec = tap.spec_for(pairs(hs), 0)
                    mg, am = step_rec(scorer, cache_o, ids_o, qa, tgt, comps, spec)
                    recs.append({**base, "k": k, "config": f"nec_{src}_{name}", "margin": mg, "am": am}); n_patch += 1
        tap.mu_source = "all"
    del cache_o
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---- D2: knock-in in the donor context
    n_nodonor = 0
    cache_d, snap_d = prefill(model, ids_d)
    for i in sel:
        e = events[i]; tgt, comps = e.target_id, e.competitor_ids
        base = {"event": i, "kind": e.kind}
        j, key, tok_q = donor[i]
        if j is None:
            recs.append({**base, "config": "no_donor"}); n_nodonor += 1; continue
        d = d_events[j]; qd = n_d + d.q
        ids_mix = ids_d.clone(); ids_mix[0, qd] = tok_q

        def dstep(spec=None):
            restore(cache_d, snap_d)
            return step_rec(scorer, cache_d, ids_mix, qd, tgt, comps, spec)

        m_corr, _ = dstep()
        m_all, _ = dstep(tap.spec_all(0, vals[i]))
        recs.append({**base, "config": "corr", "margin": m_corr, "donor": dex, "donor_event": j, "donor_kind": d.kind,
                     "token_match": bool(key[0]), "depth_match": bool(key[1])})
        recs.append({**base, "config": "all", "margin": m_all})
        for k, s in sets[i].items():
            for name, hs in s.items():
                mg, am = dstep(tap.spec_for(pairs(hs), 0, vals[i]))
                recs.append({**base, "k": k, "config": f"ki_{name}", "margin": mg, "am": am}); n_patch += 1
    restore(cache_d, snap_d)
    del cache_d, snap_d
    atomic_write(nd / "patch_e.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
    (nd / "meta_e.json").write_text(json.dumps({
        "example_id": ex, "donor": dex, "selected": {k: sum(events[i].kind == k for i in sel) for k in ("P1", "P2", "P2C")},
        "eval_bins": EVAL_BINS, "stored_bins": STORED_BINS, "sets": sorted({name for per_event in sets.values() for name in per_event}),
        "sources": SOURCES, "n_patch": n_patch, "n_without_donor": n_nodonor, "trace_positions": int(ids_o.shape[1] - n_o),
        "seconds": round(time.time() - t0, 1)}, indent=1))
    (nd / "pass_e.done").write_text("ok")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"    {len(sel)} events, {n_patch} patched steps, {n_nodonor} without donor, {time.time() - t0:.0f}s"
        + (f", GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stored", required=True, help="the stored pass-1/2 directory (HD-001): events.jsonl per note, head_sets_contrast.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="", help="global rankings (default: <stored>/head_sets_contrast.json)")
    ap.add_argument("--sets-tn", default="", help="the top-letter-NULL re-ranked head_sets_contrast (rerank_null.py)")
    ap.add_argument("--donor-map", required=True, help="fold-local primary map or per-kind map from folds.py")
    ap.add_argument("--same-kind", action="store_true", help="require the donor event to have exactly the target kind")
    ap.add_argument("--kinds", default="", help="comma subset of P1,P2,P2C; --same-kind requires exactly one")
    ap.add_argument("--max-p2", type=int, default=50); ap.add_argument("--max-p2c", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--shard", default=""); ap.add_argument("--yarn-factor", type=float, default=4.0)
    args = ap.parse_args()
    args.task_obj = get_task("icd")
    args.kinds = tuple(args.kinds.split(",")) if args.kinds else ()
    if args.same_kind and len(args.kinds) != 1:
        raise SystemExit("--same-kind requires --kinds P1, P2, or P2C")
    raw_donor = json.loads(Path(args.donor_map).read_text())
    donor_map = raw_donor[args.kinds[0]] if args.same_kind else raw_donor
    data, run, out, st = Path(args.data), Path(args.run_dir), Path(args.out), Path(args.stored)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    order = [m for m in manifest if m["example_id"] in have and (st / m["example_id"] / "attr.npz").exists()]   # the stored pass's rule
    donor = {m["example_id"]: next(x for x in order if x["example_id"] == donor_map[m["example_id"]]) for m in order}
    if args.limit:
        order = order[: args.limit]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "pass_e.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/")); todo = [(j, m) for j, m in todo if j % k == i]
    log(f"pass E: {len(order)} notes, {len(order) - len(todo)} done, {len(todo)} to do" + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = ETap(model); tap.attach()
    scorer = Scorer(model, tap)
    inv = args.task_obj.load_inventory(data, tok, mode="char")
    G = global_rankings(args.sets or st / "head_sets_contrast.json", tap.n_heads)
    Gtn = global_rankings(args.sets_tn, tap.n_heads) if args.sets_tn else None
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes; rerun to resume"); return 0
        if (out / m["example_id"] / "pass_e.done").exists():
            continue
        run_note(args, model, tok, scorer, tap, inv, m, donor[m["example_id"]], data, run, out, G, Gtn)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
