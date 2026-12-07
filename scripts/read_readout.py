"""Readout for the read side (read_side.py): what the panel heads attend to at the decision.

Per kind (P1 / P2 / P2C) and head group (global top-K per kind, bottom-K, random):
  shares     mean attention mass per category, per note (mean over the note's events and the
             group's heads), median over notes
  lift       mass on the emitted code's chapter (its line + category + chapter) as a share
             of block mass, divided by that chapter's share of block tokens -- 1 = reads the
             block indifferently, > 1 = reads the emitted region preferentially
  sign test  top-group lift > random-group lift, across notes
  per head   for the top-K of the kind: shares, lift, n_eff over the block, and the link to
             the write side: Pearson across events between the head's emitted-region share and
             its importance at the event
Writes readside.json.
"""
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_attribution import binom_ge  # noqa: E402

KINDS = ("P1", "P2", "P2C")
SHOW = ["sink", "blk_self_line", "blk_same_category", "blk_same_chapter", "blk_other_chapter", "blk_sibling_line",
        "note", "instr", "trace_self", "trace_sibling", "trace_other_codes", "trace_prefix", "trace_prose"]


def sign_p(w, n):
    return min(1.0, 2 * binom_ge(max(w, n - w), max(n, 1), 0.5)) if n else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--sets", default="", help="head_sets_contrast.json (default: <run-dir>/head_sets_contrast.json). "
                                               "DT-001 M2/M3 read read.npz from artifacts/M4-<arm>/ while the rankings "
                                               "live in artifacts/HD-S-<arm>/, so the two are separable")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run_dir)
    panel_info = json.loads((run / "read_panel.json").read_text())
    groups, labels, cats = panel_info["groups"], panel_info["labels"], panel_info["cats"]
    panel = panel_info["panel"]; pidx = {h: i for i, h in enumerate(panel)}
    C = {c: i for i, c in enumerate(cats)}
    region = [C["blk_self_line"], C["blk_same_category"], C["blk_same_chapter"], C["blk_sibling_line"]]
    block = region + [C["blk_other_chapter"], C["blk_gap"]]
    sets = json.loads(Path(args.sets or run / "head_sets_contrast.json").read_text())
    dirs = sorted(d for d in run.iterdir() if (d / "read.done").exists())
    if args.limit:
        dirs = dirs[: args.limit]
    print(f"read-side notes: {len(dirs)}; panel {len(panel)} heads")

    # per note x kind: per-head mean share vector, per-head lift, per-head n_eff; pooled event-level (share, imp) for the link
    note_share = defaultdict(list); note_lift = defaultdict(list); note_neff = defaultdict(list)
    link = defaultdict(lambda: ([], []))
    n_events = defaultdict(int)
    for d in dirs:
        z = np.load(d / "read.npz")
        for kd in KINDS:
            m = z["kind"] == kd
            if not m.any():
                continue
            n_events[kd] += int(m.sum())
            mass, counts, imp = z["mass"][m], z["counts"][m], z["imp"][m]
            tot = mass.sum(-1, keepdims=True); share = mass / np.maximum(tot, 1e-9)        # (E,P,C)
            bmass = mass[:, :, block].sum(-1); rmass = mass[:, :, region].sum(-1)           # (E,P)
            prior = counts[:, region].sum(-1) / np.maximum(counts[:, block].sum(-1), 1)     # (E,)
            rshare = rmass / np.maximum(bmass, 1e-9)
            lift = rshare / np.maximum(prior[:, None], 1e-9)
            note_share[kd].append(share.mean(0)); note_lift[kd].append(np.median(lift, 0)); note_neff[kd].append(np.median(z["neff"][m], 0))
            for pi in range(len(panel)):
                link[(kd, pi)][0].extend(rshare[:, pi].tolist()); link[(kd, pi)][1].extend(imp[:, pi].tolist())
    result = {}
    for kd in KINDS:
        if not note_share[kd]:
            continue
        S = np.stack(note_share[kd]); Lf = np.stack(note_lift[kd]); Ne = np.stack(note_neff[kd])    # (N,P,C), (N,P), (N,P)
        N = S.shape[0]
        print("\n" + "=" * 100 + f"\n{kd}: {n_events[kd]} events over {N} notes")
        gnames = [f"top_{kd}", "random"] + ([f"bottom_{kd}"] if f"bottom_{kd}" in groups else [])
        print(f"  {'group':12s} {'n':>3} " + " ".join(f"{c[:11]:>11s}" for c in SHOW) + f" {'region lift':>11} {'n_eff blk':>9}")
        gres = {}
        for g in gnames:
            ix = [pidx[h] for h in groups[g]]
            if not ix:
                continue
            sh = S[:, ix].mean(1)                                   # (N,C) per note, mean over the group's heads
            lf = Lf[:, ix].mean(1); ne = Ne[:, ix].mean(1)
            print(f"  {g:12s} {len(ix):3d} " + " ".join(f"{np.median(sh[:, C[c]]):11.3f}" for c in SHOW)
                  + f" {np.median(lf):11.2f} {np.median(ne):9.1f}")
            gres[g] = {"shares": {c: float(np.median(sh[:, C[c]])) for c in cats}, "lift_median": float(np.median(lf)),
                       "neff_median": float(np.median(ne)), "per_note_lift": lf.tolist()}
        if f"top_{kd}" in gres and "random" in gres:
            a, b = np.array(gres[f"top_{kd}"]["per_note_lift"]), np.array(gres["random"]["per_note_lift"])
            w = int((a > b).sum()); print(f"  region lift: top > random on {w}/{N} notes, sign-test p={sign_p(w, N):.3g}")
            gres["lift_top_gt_random"] = [w, N]
        # per-head table for the kind's top group
        ix = [pidx[h] for h in groups[f"top_{kd}"]]
        Ic = dict(zip(sets[kd]["ranking_contrast"], sorted(sets[kd]["I_contrast"], reverse=True)))
        print(f"\n  per head ({kd} global top-{len(ix)}):")
        print(f"  {'head':8s} {'I_c':>7} {'sink':>6} {'self':>6} {'categ':>6} {'chap':>6} {'other':>6} {'sib':>6} {'note':>6} {'tr_self':>7} {'tr_sib':>6} {'prefix':>6} {'prose':>6} {'lift':>6} {'n_eff':>7} {'r(share,imp)':>12}")
        heads = {}
        for pi in ix:
            lab = labels[pi]
            sh = np.median(S[:, pi], 0); lf = float(np.median(Lf[:, pi])); ne = float(np.median(Ne[:, pi]))
            x, y = np.array(link[(kd, pi)][0]), np.array(link[(kd, pi)][1])
            r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 3 and x.std() > 0 and y.std() > 0 else float("nan")
            vals = [sh[C[c]] for c in ("sink", "blk_self_line", "blk_same_category", "blk_same_chapter", "blk_other_chapter",
                                       "blk_sibling_line", "note", "trace_self", "trace_sibling", "trace_prefix", "trace_prose")]
            print(f"  {lab:8s} {Ic.get(lab, float('nan')):7.3f} " + " ".join(f"{v:6.3f}" if w < 7 else f"{v:7.3f}" for w, v in zip((6,6,6,6,6,6,6,7,6,6,6), vals)) + f" {lf:6.2f} {ne:7.1f} {r:12.3f}")
            heads[lab] = {"I_c": Ic.get(lab), "shares": {c: float(sh[C[c]]) for c in cats}, "lift": lf, "neff": ne, "r_share_imp": r}
        # across heads: does lift track importance?
        lifts = np.array([heads[l]["lift"] for l in heads]); ics = np.array([heads[l]["I_c"] or 0 for l in heads])
        if len(lifts) > 3:
            rk = lambda a: np.argsort(np.argsort(a))
            print(f"  across the top group: Spearman(lift, I_c) = {np.corrcoef(rk(lifts), rk(ics))[0,1]:.2f}")
        result[kd] = {"n_events": n_events[kd], "n_notes": N, "groups": gres, "heads": heads}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
