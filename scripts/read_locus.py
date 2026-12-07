"""Readout of the prose-locus pass (scripts/prose_locus.py): where the chapter is decided, which
heads decide it there, and whether the emission-time chapter set is the same machinery.

Reports
  1. suffix bake-off: agreement of each forcing suffix with the emitted letter at the code token
  2. locus categories: at the code token / in the window (by distance) / censored / inherited /
     probe failure; split by gold vs wrong, sibling-of-prior, same chapter as the previous
     code, first mention of the note; theta sensitivity from the coarse grid; the note alone
  3. the locus token: its class (prose / code / description word of the emitted code, of its
     chapter, of another chapter / punctuation) against the class base rate over window tokens
  4. attribution by position: importance mass at the locus token, the tokens before it and the
     suffix (transport); by token class
  5. head rankings: window-only importance (prose-time) and suffix-only importance (transport),
     NULL-calibrated (I_c = I - I_NULL, bootstrap CI over notes), layer table, overlap and
     rank correlation with the emission-time chapter ranking; window ranking for d > 0 alone
  6. exact faithfulness at the locus: margin destroyed by the emission set, the event's own
     top-k, random and bottom controls; window-only vs suffix-only ablation of the top-16
Writes head_sets_locus.json (rankings, importances, top-k sets) and locus.json (all tables).
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from read_knockin import sign_p                                 # noqa: E402
from knockin_bins import head_index                             # noqa: E402


def spearman(a, b):
    rk = lambda x: np.argsort(np.argsort(x))
    return float(np.corrcoef(rk(np.asarray(a)), rk(np.asarray(b)))[0, 1])

BINS = (8, 16, 40)
DBINS = [(1, 8), (9, 16), (17, 64), (65, 512)]
OFFBINS = [("locus", 0, 0), ("-1..-3", -3, -1), ("-4..-15", -15, -4), ("-16..-63", -63, -16)]


def lab(i, H):
    return f"L{i // H}H{i % H}"


def pct(a):
    return f"{100 * float(np.mean(a)):.0f}%" if len(a) else "-"


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def boot_ci(per_note, n=1000, seed=0):
    """per_note: (N, K) per-note means. Returns (lo, hi) of the mean over notes, 95%."""
    rng = np.random.default_rng(seed)
    N = per_note.shape[0]
    bs = np.stack([per_note[rng.integers(0, N, N)].mean(0) for _ in range(n)])
    return np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sets", default="", help="head_sets_contrast.json (default <run-dir>/head_sets_contrast.json)")
    ap.add_argument("--out", default="", help="write locus.json here")
    ap.add_argument("--sets-out", default="", help="write head_sets_locus.json here")
    ap.add_argument("--topk", type=int, default=40)
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = sorted(d for d in run.iterdir() if (d / "locus.done").exists() and (d / "locus.jsonl").exists())
    bake_dirs = sorted(d for d in run.iterdir() if (d / "bakeoff.jsonl").exists())
    out = {"n_notes": len(dirs)}
    print(f"prose locus: {len(dirs)} notes with locus.jsonl, {len(bake_dirs)} with bakeoff.jsonl")

    # ------------------------------------------------------------------ 1. bake-off
    bake_rows = [json.loads(l) for d in bake_dirs for l in (d / "bakeoff.jsonl").read_text().splitlines()]
    full_rows = []
    for d in dirs:
        used = json.loads((d / "locus_meta.json").read_text())["suffix"]
        for l in (d / "locus.jsonl").read_text().splitlines():
            r = json.loads(l); r["_suffix"] = used; r["_note"] = d.name
            full_rows.append(r)
    p1 = [r for r in full_rows if r["kind"] == "P1"]
    nulls = [r for r in full_rows if r["kind"] == "NULL"]
    theta = p1[0]["theta"] if p1 else 2.0
    bo = {}
    for name in ("A", "B", "C", "D"):
        at_q = [r["bakeoff"][name][0] for r in bake_rows if name in r.get("bakeoff", {})]
        at_q += [r["grid"][0][1] for r in p1 if name == r["_suffix"] and r.get("grid")]
        at_q += [r["bakeoff"][name][0] for r in p1 if name in r.get("bakeoff", {})]
        m16 = [r["bakeoff_m16"][name][0] for r in bake_rows if name in r.get("bakeoff_m16", {})]
        m48 = [r["bakeoff_m48"][name][0] for r in bake_rows if name in r.get("bakeoff_m48", {})]
        if at_q:
            bo[name] = {"n": len(at_q), "decisive_at_q": float(np.mean(np.array(at_q) >= theta)),
                        "median_at_q": float(np.median(at_q)),
                        "decisive_m16": float(np.mean(np.array(m16) >= theta)) if m16 else None,
                        "decisive_m48": float(np.mean(np.array(m48) >= theta)) if m48 else None}
    if bo:
        print(f"\n== suffix bake-off (forced letter margin, theta {theta}) ==")
        print(f"{'suffix':8s} {'n':>6s} {'>=theta at q':>13s} {'median at q':>12s} {'>=theta q-16':>13s} {'>=theta q-48':>13s}")
        for k, v in bo.items():
            f16 = "-" if v["decisive_m16"] is None else f"{100*v['decisive_m16']:.0f}%"
            f48 = "-" if v["decisive_m48"] is None else f"{100*v['decisive_m48']:.0f}%"
            print(f"{k:8s} {v['n']:6d} {100*v['decisive_at_q']:12.0f}% {v['median_at_q']:+12.2f} {f16:>13s} {f48:>13s}")
    out["bakeoff"] = bo
    if not p1:
        print("no full locus rows yet"); return 0

    # ------------------------------------------------------------------ 2. locus categories
    cats = ("at_q", "window", "censored", "inherited", "probe_fail")
    def cat_table(rows, label):
        n = len(rows)
        c = {k: sum(r["category"] == k for r in rows) for k in cats}
        d = [r["d"] for r in rows if r["category"] == "window"]
        db = {f"{a}-{b}": sum(a <= x <= b for x in d) for a, b in DBINS}
        line = f"{label:34s} n={n:5d} | " + " ".join(f"{k} {100*c[k]/max(n,1):3.0f}%" for k in cats) + \
               " | window d: " + " ".join(f"{k} {v}" for k, v in db.items()) + \
               (f" | median d {median(d):.0f}" if d else "")
        print(line)
        return {"n": n, **{k: c[k] / max(n, 1) for k in cats}, "d_bins": db, "d_median": median(d) if d else None,
                "d_p10_p90": [q(d, 10), q(d, 90)] if d else None}
    print(f"\n== where the chapter is decided (locus: earliest position from which the forced margin stays >= {theta}) ==")
    out["categories"] = {"all": cat_table(p1, "all chapter mentions")}
    out["categories"]["gold"] = cat_table([r for r in p1 if r["is_gold"]], "  gold codes")
    out["categories"]["wrong"] = cat_table([r for r in p1 if not r["is_gold"]], "  wrong codes")
    out["categories"]["sib_prior"] = cat_table([r for r in p1 if r["sib_prior"]], "  sibling named earlier")
    out["categories"]["prev_same_chapter"] = cat_table([r for r in p1 if r["prev_same_chapter"]], "  previous code same chapter")
    out["categories"]["prev_other_chapter"] = cat_table([r for r in p1 if r["prev_same_chapter"] is False], "  previous code other chapter")
    out["categories"]["first_of_note"] = cat_table([r for r in p1 if r["prev_code"] is None], "  first code of the note")
    by_note = {}
    for r in p1:
        by_note.setdefault(r["_note"], []).append(r)
    by_note = {n: {k: np.mean([r["category"] == k for r in rows]) for k in cats} for n, rows in by_note.items()}
    print("per-note share (median, p10-p90): " + "; ".join(
        f"{k} {100*np.median([v[k] for v in by_note.values()]):.0f}% ({100*q([v[k] for v in by_note.values()],10):.0f}-{100*q([v[k] for v in by_note.values()],90):.0f})"
        for k in cats))
    out["categories"]["per_note_median"] = {k: float(np.median([v[k] for v in by_note.values()])) for k in cats}
    # the note alone
    no = np.array([r["note_only"][0] for r in p1 if "note_only" in r])
    no_first = np.array([r["note_only"][0] for r in p1 if "note_only" in r and r["prev_code"] is None])
    no_gold_first = np.array([r["note_only"][0] for r in p1 if "note_only" in r and r["prev_code"] is None and r["is_gold"]])
    print(f"the note alone (forced margin at the end of the prompt): decisive for {pct(no >= theta)} of mentions, "
          f"{pct(no_first >= theta)} of first codes, {pct(no_gold_first >= theta)} of gold first codes; median {np.median(no):+.2f}")
    out["note_only"] = {"decisive_all": float(np.mean(no >= theta)), "decisive_first": float(np.mean(no_first >= theta)) if len(no_first) else None,
                        "decisive_gold_first": float(np.mean(no_gold_first >= theta)) if len(no_gold_first) else None, "median": float(np.median(no))}
    # theta sensitivity on the coarse grid: how many are decisive at q / censored at other thresholds
    sens = {}
    for th in (1.0, 2.0, 3.0):
        at_q = np.mean([r["grid"][0][1] >= th for r in p1 if r.get("grid")])
        sens[th] = {"decisive_at_q": float(at_q)}
    print("theta sensitivity, share decisive at the code token: " + ", ".join(f"theta {th}: {100*v['decisive_at_q']:.0f}%" for th, v in sens.items()))
    out["theta_sensitivity"] = {str(k): v for k, v in sens.items()}
    # margin jump across the transition, flicker beyond it
    jumps, flick = [], []
    for r in p1:
        if r["category"] in ("window", "at_q") and r.get("grid"):
            g = r["grid"]
            k = next((i for i, x in enumerate(g) if x[1] < theta), None)
            if k:
                jumps.append(g[k - 1][1] - g[k][1])
                flick.append(any(x[1] >= theta for x in g[k + 1:]))
    if jumps:
        print(f"margin jump across the transition step: median {np.median(jumps):+.2f} nats; "
              f"forced margin back above theta at some earlier grid point (non-monotone): {pct(flick)}")
    out["transition"] = {"jump_median": float(np.median(jumps)) if jumps else None, "flicker": float(np.mean(flick)) if flick else None}
    # spaced
    print(f"mentions whose letter token in the trace was unspaced (probe uses the spaced letter): {pct([not r['spaced'] for r in p1])}")

    # ------------------------------------------------------------------ 3. the locus token
    att = [r for r in p1 if "row" in r]
    win = [r for r in att if r["category"] == "window"]
    classes = ["prose", "code", "desc_self", "desc_chapter", "desc_other", "punct"]
    base = np.zeros(len(classes)); loc = np.zeros(len(classes)); loc_w = np.zeros(len(classes))
    for r in att:
        base += np.bincount(r["classes"], minlength=len(classes))
        loc[classes.index(r["locus_class"])] += 1
        if r["category"] == "window":
            loc_w[classes.index(r["locus_class"])] += 1
    base /= max(base.sum(), 1); loc /= max(loc.sum(), 1); loc_w /= max(loc_w.sum(), 1)
    print(f"\n== the locus token ({len(att)} attributed mentions; {len(win)} with d > 0) ==")
    print(f"{'class':14s} {'window base rate':>17s} {'locus token':>12s} {'locus, d>0':>11s} {'lift d>0':>9s}")
    for i, c in enumerate(classes):
        print(f"{c:14s} {100*base[i]:16.1f}% {100*loc[i]:11.1f}% {100*loc_w[i]:10.1f}% {loc_w[i]/base[i] if base[i] else float('nan'):9.2f}")
    out["locus_token"] = {"classes": classes, "base": base.tolist(), "locus": loc.tolist(), "locus_window": loc_w.tolist()}

    # ------------------------------------------------------------------ load attribution maps
    H = None
    maps = []                                   # (note, row rec, A (S, NH)) for attributed P1 and NULL
    for d in dirs:
        z = np.load(d / "locus.npz")
        if H is None:
            lh = z["layer_head"]; H = int(lh[:, 1].max()) + 1; NH = len(lh); n_suf = int(z["n_suf"])
        rows = [json.loads(l) for l in (d / "locus.jsonl").read_text().splitlines()]
        for r in rows:
            if "row" not in r:
                continue
            r["_note"] = d.name
            A = z["A"][r["row"]].astype(np.float32)
            A = A[: r["n_win"] + r["n_suf"]]
            maps.append((d.name, r, A))
    NH = len(lh); L = NH // H

    # ------------------------------------------------------------------ 4. position profile
    def profile(sel, label):
        tot = np.zeros(len(OFFBINS) + 1); totabs = np.zeros(len(OFFBINS) + 1); n = 0
        bycls = np.zeros(len(classes)); bycls_abs = np.zeros(len(classes))
        for note, r, A in sel:
            I = -A                                   # importance per (position, head)
            nw = r["n_win"]
            pos_imp = I[:nw].clip(min=0).sum(1)      # positive importance per window position
            pos_abs = np.abs(I[:nw]).sum(1)
            suf_imp = I[nw:].clip(min=0).sum(); suf_abs = np.abs(I[nw:]).sum()
            offs = np.arange(nw) - (nw - 1)          # 0 at the locus, negative before
            s = pos_imp.sum() + suf_imp; sa = pos_abs.sum() + suf_abs
            if s <= 0:
                continue
            for b, (name, lo, hi) in enumerate(OFFBINS):
                m = (offs >= lo) & (offs <= hi)
                tot[b] += pos_imp[m].sum() / s; totabs[b] += pos_abs[m].sum() / sa
            tot[-1] += suf_imp / s; totabs[-1] += suf_abs / sa
            cl = np.array(r["classes"][:nw])
            for ci in range(len(classes)):
                bycls[ci] += pos_imp[cl == ci].sum() / s; bycls_abs[ci] += pos_abs[cl == ci].sum() / sa
            n += 1
        tot /= max(n, 1); totabs /= max(n, 1); bycls /= max(n, 1); bycls_abs /= max(n, 1)
        print(f"{label:28s} n={n:5d} | share of positive importance: " +
              " ".join(f"{name} {100*v:.0f}%" for (name, _, _), v in zip(OFFBINS, tot)) + f" suffix {100*tot[-1]:.0f}%"
              + " | by class: " + " ".join(f"{c} {100*v:.0f}%" for c, v in zip(classes, bycls)))
        return {"n": n, "offset_bins": [b[0] for b in OFFBINS] + ["suffix"], "share_pos": tot.tolist(), "share_abs": totabs.tolist(),
                "class_share_pos": bycls.tolist(), "class_share_abs": bycls_abs.tolist()}
    print("\n== where the importance sits (per event, positive importance normalised to 1 over window + suffix) ==")
    out["profile"] = {"window": profile([m for m in maps if m[1]["kind"] == "P1" and m[1]["category"] == "window"], "chapter, decided in window"),
                      "at_q": profile([m for m in maps if m[1]["kind"] == "P1" and m[1]["category"] == "at_q"], "chapter, decided at the code token"),
                      "censored": profile([m for m in maps if m[1]["kind"] == "P1" and m[1]["category"] == "censored"], "chapter, censored"),
                      "null": profile([m for m in maps if m[1]["kind"] == "NULL"], "NULL (random letter)")}

    # ------------------------------------------------------------------ 5. rankings
    sets = json.loads(Path(args.sets or run / "head_sets_contrast.json").read_text())["P1"]
    emis_rank = np.array([head_index(x, H) for x in sets["ranking_contrast"]])
    emis_I = np.array(sets["I_contrast"], dtype=np.float64)
    emis_pos = np.empty(NH, dtype=int); emis_pos[emis_rank] = np.arange(NH)

    def per_note_means(sel, part):
        notes = {}
        for note, r, A in sel:
            nw = r["n_win"]
            I = -A[:nw].sum(0) if part == "win" else (-A[nw:].sum(0) if part == "suf" else -A.sum(0))
            notes.setdefault(note, []).append(I)
        return np.stack([np.mean(v, 0) for v in notes.values()]) if notes else np.zeros((0, NH))

    def ranking(sel_p1, sel_null, part, label, topk):
        P = per_note_means(sel_p1, part); Nn = per_note_means(sel_null, part)
        if not len(P):
            print(f"\n== {label}: no attributed events =="); return None
        I = P.mean(0); In = Nn.mean(0) if len(Nn) else np.zeros(NH)
        Ic = I - In
        # contrast per note where both exist
        common = [n for n in {m[0] for m in sel_p1} if n in {m[0] for m in sel_null}]
        Pn = {n: [] for n in common}; Nnn = {n: [] for n in common}
        for note, r, A in sel_p1:
            if note in Pn:
                nw = r["n_win"]; Pn[note].append(-A[:nw].sum(0) if part == "win" else (-A[nw:].sum(0) if part == "suf" else -A.sum(0)))
        for note, r, A in sel_null:
            if note in Nnn:
                nw = r["n_win"]; Nnn[note].append(-A[:nw].sum(0) if part == "win" else (-A[nw:].sum(0) if part == "suf" else -A.sum(0)))
        C = np.stack([np.mean(Pn[n], 0) - np.mean(Nnn[n], 0) for n in common]) if common else P
        lo, hi = boot_ci(C) if len(C) > 1 else (Ic, Ic)
        order = np.argsort(-Ic)
        top = order[:topk]
        print(f"\n== {label}: top-{topk} by NULL-calibrated importance (nats; sum over {part} positions) ==")
        print(f"{'head':8s} {'I':>8s} {'I_null':>8s} {'I_c':>8s} {'95% CI':>17s} {'emission rank':>13s} {'emission I_c':>12s}")
        for j in top:
            print(f"{lab(j, H):8s} {I[j]:8.3f} {In[j]:8.3f} {Ic[j]:8.3f} [{lo[j]:7.3f},{hi[j]:7.3f}] {emis_pos[j]:13d} {emis_I[j]:12.3f}")
        # layers
        layers = [(j // H) for j in top]
        lt = {f"{a}-{b}": sum(a <= l <= b for l in layers) for a, b in ((0, 11), (12, 23), (24, 31), (32, 39))}
        share = {f"{a}-{b}": float(Ic[top][[a <= l <= b for l in layers]].sum() / max(Ic[top].sum(), 1e-9)) for a, b in ((0, 11), (12, 23), (24, 31), (32, 39))}
        print("layers of the top-40: " + ", ".join(f"L{k}: {v} heads ({100*share[k]:.0f}% of importance)" for k, v in lt.items()))
        ov = {k: len(set(order[:k]) & set(emis_rank[:k])) for k in (8, 16, 40)}
        rho = spearman(Ic, emis_I)
        rho_top = spearman(Ic[emis_rank[:100]], emis_I[emis_rank[:100]])
        print(f"overlap with the emission chapter set: top-8 {ov[8]}/8, top-16 {ov[16]}/16, top-40 {ov[40]}/40; "
              f"Spearman with emission I_c over all heads {rho:+.2f}, over the emission top-100 {rho_top:+.2f}")
        return {"ranking": [lab(j, H) for j in order], "I": I.tolist(), "I_null": In.tolist(), "I_contrast": Ic.tolist(),
                "ci_lo": lo.tolist(), "ci_hi": hi.tolist(), "n_notes": int(len(P)), "n_null_notes": int(len(Nn)),
                "layers_top": lt, "layer_share_top": share, "overlap_emission": ov, "spearman_emission": float(rho),
                "spearman_emission_top100": float(rho_top)}
    P1m = [m for m in maps if m[1]["kind"] == "P1"]
    NUm = [m for m in maps if m[1]["kind"] == "NULL"]
    R = {"win_all": ranking(P1m, NUm, "win", "prose-time heads, all attributed chapter mentions (window positions)", args.topk),
         "win_d": ranking([m for m in P1m if m[1]["category"] == "window"], NUm, "win", "prose-time heads, mentions decided in the window (d > 0)", args.topk),
         "suf_all": ranking(P1m, NUm, "suf", "transport heads (suffix positions)", 16)}
    R = {k: v for k, v in R.items() if v is not None}
    out["rankings"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("I", "I_null", "I_contrast", "ci_lo", "ci_hi", "ranking")} for k, v in R.items()}
    if "win_all" not in R:
        print("no attributed chapter mentions: nothing more to report")
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return 0
    # top-by-position: where in the window do the top prose-time heads act?
    top_win = [head_index(x, H) for x in R["win_all"]["ranking"][:8]]
    print("\nposition of the top-8 prose-time heads' importance (share at the locus token / -1..-3 / earlier / suffix):")
    prof = {}
    for j in top_win:
        acc = np.zeros(4); n = 0
        for note, r, A in P1m:
            nw = r["n_win"]; I = -A[:, j]
            s = I.clip(min=0).sum()
            if s <= 0: continue
            acc += [max(I[nw - 1], 0), I[max(0, nw - 4):nw - 1].clip(min=0).sum(), I[:max(0, nw - 4)].clip(min=0).sum(), I[nw:].clip(min=0).sum()]
            n += 1
        acc /= max(n, 1); acc /= max(acc.sum(), 1e-9)
        prof[lab(j, H)] = acc.tolist()
        print(f"  {lab(j, H):8s} locus {100*acc[0]:3.0f}%  -1..-3 {100*acc[1]:3.0f}%  earlier {100*acc[2]:3.0f}%  suffix {100*acc[3]:3.0f}%")
    out["top_head_positions"] = prof

    # ------------------------------------------------------------------ 6. exact bins at the locus
    print("\n== exact faithfulness at the locus: share of the forced margin destroyed by mean-ablating the set over window + suffix ==")
    cfgs = [c for c in att[0]["bins"] if c != "clean"]
    def destroyed(r, c):
        cl = r["bins"]["clean"]
        return (cl - r["bins"][c]) / abs(cl) if abs(cl) > 0.5 else None
    def bin_table(rows, label):
        res = {}
        notes = {}
        if not rows:
            print(f"-- {label}: none"); return res
        for r in rows:
            notes.setdefault(r["_note"], []).append(r)
        print(f"-- {label}: {len(rows)} mentions over {len(notes)} notes (per-note means; median, p10-p90 over notes)")
        for c in cfgs:
            pn = [np.mean([d for d in (destroyed(r, c) for r in rs) if d is not None]) for rs in notes.values()]
            pn = [x for x in pn if np.isfinite(x)]
            res[c] = {"median": float(np.median(pn)), "p10": q(pn, 10), "p90": q(pn, 90), "n_notes": len(pn)}
        for k in (b for b in BINS if f"emis_top{b}" in res):
            e, l, rn, b = (res[f"{n}{k}"]["median"] for n in ("emis_top", "loc_top", "rand", "bot"))
            # sign tests per note: emission > random, local > random
            w_e = w_l = n_s = 0
            for rs in notes.values():
                de = [destroyed(r, f"emis_top{k}") for r in rs]; dl = [destroyed(r, f"loc_top{k}") for r in rs]; dr = [destroyed(r, f"rand{k}") for r in rs]
                trip = [(a, b_, c_) for a, b_, c_ in zip(de, dl, dr) if None not in (a, b_, c_)]
                if not trip: continue
                n_s += 1; w_e += np.mean([t[0] for t in trip]) > np.mean([t[2] for t in trip]); w_l += np.mean([t[1] for t in trip]) > np.mean([t[2] for t in trip])
            print(f"  k={k:3d}: emission set {e:+.2f} ({res[f'emis_top{k}']['p10']:+.2f}..{res[f'emis_top{k}']['p90']:+.2f}) | own top-k {l:+.2f} | "
                  f"random {rn:+.2f} | bottom {b:+.2f} | emission > random on {w_e}/{n_s} notes (p {sign_p(w_e, n_s):.1e}), own > random {w_l}/{n_s}")
            res[f"sign_k{k}"] = {"emis_gt_rand": [int(w_e), int(n_s)], "loc_gt_rand": [int(w_l), int(n_s)]}
        ks = [c for c in cfgs if c.endswith("_win")]
        for c in ks:
            base = c[:-4]
            print(f"  {base}: over window positions only {res[c]['median']:+.2f} | over suffix positions only {res[base + '_suf']['median']:+.2f} | both {res[base]['median']:+.2f}")
        return res
    attn = [r for _, r, _ in maps if r["kind"] == "P1"]
    out["faithfulness"] = {"all": bin_table(attn, "all attributed chapter mentions"),
                           "window": bin_table([r for r in attn if r["category"] == "window"], "decided in the window (d > 0)"),
                           "at_q": bin_table([r for r in attn if r["category"] == "at_q"], "decided at the code token (d = 0)")}
    cc = [abs(r["clean"] - r["clean_check"]) for r in attn]
    print(f"clean margin, grad forward vs plain forward: max |diff| {max(cc):.4f}")

    # ------------------------------------------------------------------ write
    if args.sets_out:
        top = {}
        for k in (8, 16, 40, 100):
            top[str(k)] = R["win_all"]["ranking"][:k]
        doc = {"P1_locus": {"ranking_contrast": R["win_all"]["ranking"], "I_contrast": R["win_all"]["I_contrast"],
                            "I": R["win_all"]["I"], "I_null": R["win_all"]["I_null"], "ci_lo": R["win_all"]["ci_lo"], "ci_hi": R["win_all"]["ci_hi"],
                            "top": top, "positions": "window", "n_notes": R["win_all"]["n_notes"]}}
        for key, name in (("win_d", "P1_locus_window_only"), ("suf_all", "P1_transport")):
            if key in R:
                doc[name] = {"ranking_contrast": R[key]["ranking"], "I_contrast": R[key]["I_contrast"]}
        Path(args.sets_out).write_text(json.dumps(doc, indent=1))
        print(f"wrote {args.sets_out}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
