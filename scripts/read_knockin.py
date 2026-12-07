"""Readout for HD-001 pass 2 (knockin_bins.py): global-set necessity, knock-in sufficiency,
and the completed P2C importances.

  necessity   destroyed = (clean - ablated) / |clean|, per event; mean per note; median across
              notes. 1 = margin gone, > 1 = decision flipped, 0 = no effect.
  knock-in    recovery = (knocked - corrupted) / (all_knocked - corrupted), per event, on events
              whose ceiling range (all - corrupted) exceeds --min-range nats; mean per note;
              median across notes. 0 = still the donor's decision, 1 = the clean decision fully
              restored by the set alone.
  sign test   per k, the number of notes on which the global set beats count-matched random
              heads; a coin-flip null gives the p-value.
  ceiling     all-heads knock-in vs the clean margin (should agree to the noise floor), the
              donor context's margin for the clean target (should be negative: a different
              decision), and how often the donor event shared the input token / depth.

Writes faithfulness2.json next to the notes.
"""
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_attribution import binom_ge, bootstrap_ci, bh_reject  # noqa: E402

BINS = (3, 8, 16, 40, 100)
KINDS = ("P1", "P2", "P2C")
CONFIGS = ("global", "local", "random", "bottom")


def sign_p(w, n):
    return min(1.0, 2 * binom_ge(max(w, n - w), max(n, 1), 0.5)) if n else float("nan")


def fmt(v):
    return f"{median(v):+.2f}" if v else "    -"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-range", type=float, default=1.0, help="knock-in events need all-corr above this (nats)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--site", default="", help="DT-004 MuSiQue: read only events of this site (joined from each note's events.jsonl)")
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = sorted(d for d in run.iterdir() if (d / "pass2.done").exists())
    if args.limit:
        dirs = dirs[: args.limit]
    print(f"pass-2 notes: {len(dirs)}" + (f"; events of site {args.site} only" if args.site else ""))
    result = {}

    # ------------------------------------------------------------------ per note aggregation
    nec = {k: defaultdict(list) for k in KINDS}        # kind -> (k, cfg) -> per-note means
    ki = {k: defaultdict(list) for k in KINDS}
    wins_nec = {k: defaultdict(lambda: [0, 0]) for k in KINDS}
    wins_ki = {k: defaultdict(lambda: [0, 0]) for k in KINDS}
    wins_gl = {k: defaultdict(lambda: [0, 0]) for k in KINDS}    # global >= local (necessity)
    ceil = {k: defaultdict(list) for k in KINDS}
    n_events = {k: 0 for k in KINDS}
    for d in dirs:
        recs = [json.loads(l) for l in (d / "patch2.jsonl").read_text().splitlines()]
        if args.site:
            sites = [json.loads(l).get("site") or "" for l in (d / "events.jsonl").read_text().splitlines()]
            recs = [r for r in recs if sites[r["event"]] == args.site]
        ev = defaultdict(dict)                                       # event -> config -> margin (no k)
        byk = defaultdict(dict)                                      # (event, k) -> config -> margin
        kind_of = {}
        for r in recs:
            kind_of[r["event"]] = r["kind"]
            if "k" in r:
                byk[(r["event"], r["k"])][r["config"]] = r["margin"]
            else:
                ev[r["event"]][r["config"]] = r
        per_nec = defaultdict(list); per_ki = defaultdict(list)
        for i, cfgs in ev.items():
            kd = kind_of[i]
            n_events[kd] += 1
            clean = cfgs["clean"]["margin"]
            has_donor = "corr" in cfgs
            if has_donor:
                corr, allm = cfgs["corr"]["margin"], cfgs["all"]["margin"]
                ceil[kd]["all_minus_clean"].append(allm - clean)
                ceil[kd]["corr"].append(corr)
                ceil[kd]["range"].append(allm - corr)
                ceil[kd]["token_match"].append(cfgs["corr"]["token_match"])
                ceil[kd]["depth_match"].append(cfgs["corr"]["depth_match"])
                usable = (allm - corr) > args.min_range
                ceil[kd]["usable"].append(usable)
            for k in BINS:
                c = byk.get((i, k), {})
                if abs(clean) > 1e-6:
                    for name in CONFIGS:
                        if f"nec_{name}" in c:
                            per_nec[(kd, k, name)].append((clean - c[f"nec_{name}"]) / abs(clean))
                if has_donor and usable:
                    for name in CONFIGS:
                        if f"ki_{name}" in c:
                            per_ki[(kd, k, name)].append((c[f"ki_{name}"] - corr) / (allm - corr))
        for (kd, k, name), v in per_nec.items():
            nec[kd][(k, name)].append(float(np.mean(v)))
        for (kd, k, name), v in per_ki.items():
            ki[kd][(k, name)].append(float(np.mean(v)))
        for kd in KINDS:
            for k in BINS:
                g, r = per_nec.get((kd, k, "global")), per_nec.get((kd, k, "random"))
                l = per_nec.get((kd, k, "local"))
                if g and r:
                    wins_nec[kd][k][0] += int(np.mean(g) > np.mean(r)); wins_nec[kd][k][1] += 1
                if g and l:
                    wins_gl[kd][k][0] += int(np.mean(g) >= np.mean(l)); wins_gl[kd][k][1] += 1
                g, r = per_ki.get((kd, k, "global")), per_ki.get((kd, k, "random"))
                if g and r:
                    wins_ki[kd][k][0] += int(np.mean(g) > np.mean(r)); wins_ki[kd][k][1] += 1

    # ------------------------------------------------------------------ tables
    for kd in KINDS:
        if not n_events[kd]:
            continue
        c = ceil[kd]
        print("\n" + "=" * 78 + f"\n{kd}: {n_events[kd]} events over {len(dirs)} notes")
        if c["range"]:
            print(f"  donor: input token matched {np.mean(c['token_match'])*100:.0f}%, depth matched "
                  f"{np.mean(c['depth_match'])*100:.0f}%; corrupted margin for the clean target median "
                  f"{median(c['corr']):+.2f} (negative on {np.mean(np.array(c['corr'])<0)*100:.0f}% of events)")
            print(f"  ceiling: all-heads knock-in minus clean margin median {median(c['all_minus_clean']):+.3f} "
                  f"[p10 {np.percentile(c['all_minus_clean'],10):+.2f}, p90 {np.percentile(c['all_minus_clean'],90):+.2f}]; "
                  f"range (all - corrupted) median {median(c['range']):+.2f}; "
                  f"{np.mean(c['usable'])*100:.0f}% of events above the {args.min_range:.1f}-nat range gate")
        print(f"\n  NECESSITY -- margin destroyed by mean-ablating the set (median over notes of per-note means)")
        print(f"    {'k':>4} {'global':>8} {'local':>8} {'random':>8} {'bottom':>8} | global>random   global>=local")
        for k in BINS:
            w, wl = wins_nec[kd][k], wins_gl[kd][k]
            print(f"    {k:4d} {fmt(nec[kd][(k,'global')]):>8} {fmt(nec[kd][(k,'local')]):>8} "
                  f"{fmt(nec[kd][(k,'random')]):>8} {fmt(nec[kd][(k,'bottom')]):>8} | "
                  f"{w[0]:3d}/{w[1]:<3d} p={sign_p(w[0], w[1]):.3f}   {wl[0]:3d}/{wl[1]:<3d}")
        print(f"\n  KNOCK-IN -- clean decision recovered in the donor context by writing in the set's clean outputs")
        print(f"    {'k':>4} {'global':>8} {'local':>8} {'random':>8} {'bottom':>8} | global>random")
        for k in BINS:
            w = wins_ki[kd][k]
            print(f"    {k:4d} {fmt(ki[kd][(k,'global')]):>8} {fmt(ki[kd][(k,'local')]):>8} "
                  f"{fmt(ki[kd][(k,'random')]):>8} {fmt(ki[kd][(k,'bottom')]):>8} | "
                  f"{w[0]:3d}/{w[1]:<3d} p={sign_p(w[0], w[1]):.3f}")
        result[kd] = {
            "n_events": n_events[kd], "n_notes": len(dirs),
            "necessity": {str(k): {name: (float(median(nec[kd][(k, name)])) if nec[kd][(k, name)] else None)
                                   for name in CONFIGS} for k in BINS},
            "knockin": {str(k): {name: (float(median(ki[kd][(k, name)])) if ki[kd][(k, name)] else None)
                                 for name in CONFIGS} for k in BINS},
            "wins_nec_global_vs_random": {str(k): list(wins_nec[kd][k]) for k in BINS},
            "wins_ki_global_vs_random": {str(k): list(wins_ki[kd][k]) for k in BINS},
            "wins_nec_global_ge_local": {str(k): list(wins_gl[kd][k]) for k in BINS},
            "donor": ({"token_match": float(np.mean(c["token_match"])), "depth_match": float(np.mean(c["depth_match"])),
                       "corr_median": float(median(c["corr"])), "corr_negative_frac": float(np.mean(np.array(c["corr"]) < 0)),
                       "all_minus_clean_median": float(median(c["all_minus_clean"])),
                       "range_median": float(median(c["range"])), "usable_frac": float(np.mean(c["usable"]))}
                      if c["range"] else None)}

    # ------------------------------------------------------------------ exact refinement (P2C)
    per_note, per_note_A, rs = [], [], []
    labels = None
    for d in dirs:
        if not (d / "exact2.npz").exists():
            continue
        z2 = np.load(d / "exact2.npz"); z1 = np.load(d / "attr.npz")
        if labels is None:
            labels = [f"L{l}H{h}" for l, h in z1["layer_head"]]
        kind = z2["kind"].astype(str); EX = z2["EX"]; A = z1["A"]
        m = (kind == "P2C") & np.isfinite(EX).any(1)
        if not m.any():
            continue
        merged = np.where(np.isfinite(EX), EX, A)
        per_note.append((-merged[m]).mean(0)); per_note_A.append((-A[m]).mean(0))
        for i in np.nonzero(m)[0]:
            f = np.isfinite(EX[i])
            if f.sum() > 3 and np.std(A[i][f]) > 0 and np.std(EX[i][f]) > 0:
                rs.append(float(np.corrcoef(A[i][f], EX[i][f])[0, 1]))
    if per_note:
        P = np.stack(per_note); PA = np.stack(per_note_A)
        mu, lo, hi, p = bootstrap_ci(P)
        muA = PA.mean(0)
        sets = json.loads((run / "head_sets_contrast.json").read_text()) if (run / "head_sets_contrast.json").exists() else None
        rank1 = {lab: r for r, lab in enumerate(sets["P2C"]["ranking_contrast"], 1)} if sets else {}
        order = np.argsort(-mu); orderA = np.argsort(-muA)
        print("\n" + "=" * 78 + f"\nP2C IMPORTANCE COMPLETED WITH EXACT PATCHING ({len(per_note)} notes; "
              f"first-order vs exact on the refined heads: Pearson median {median(rs):.2f})")
        print(f"    {'rank':>4} {'head':8s} {'I exact-merged':>14} {'95% CI':>19} {'p(t)':>7} {'I first-order':>14} {'pass-1 contrast rank':>21}")
        for r, j in enumerate(order[:16], 1):
            print(f"    {r:4d} {labels[j]:8s} {mu[j]:+14.4f} [{lo[j]:+8.4f},{hi[j]:+8.4f}] {p[j]:7.3f} {muA[j]:+14.4f} {rank1.get(labels[j], '-'):>21}")
        top40 = set(order[:40]); top40A = set(orderA[:40])
        print(f"  top-40 overlap exact-merged vs first-order: {len(top40 & top40A)}/40; "
              f"BH (q=0.05) positive discoveries: {int(bh_reject(p, 0.05).sum())}")
        result["P2C_exact"] = {"ranking_exact_merged": [labels[j] for j in order], "I": mu.tolist(),
                               "ci_lo": lo.tolist(), "ci_hi": hi.tolist(), "pearson_A_vs_exact_median": float(median(rs)),
                               "top40_overlap_with_first_order": len(top40 & top40A)}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
