"""Readout of the prose-locus pass B (scripts/locus_sets.py): the global prose-time set's
necessity at the locus (window-only / suffix-only / both, against random and bottom), and what
the panel heads attend to at the locus token and at the window positions where the prose-time
set acts. Writes locus_sets.json.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from read_knockin import sign_p                                 # noqa: E402

BINS = (8, 16, 40)
REGION = ("blk_self_line", "blk_same_category", "blk_same_chapter")


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = sorted(d for d in run.iterdir() if (d / "locus_sets.done").exists() and (d / "locus_sets.jsonl").exists())
    panel_doc = json.loads((run / "read_locus_panel.json").read_text())
    panel, groups, labels = panel_doc["panel"], panel_doc["groups"], panel_doc["labels"]
    pidx = {h: i for i, h in enumerate(panel)}
    out = {"n_notes": len(dirs)}
    print(f"prose locus pass B: {len(dirs)} notes")

    # ------------------------------------------------------------------ necessity
    notes = {}
    for d in dirs:
        notes[d.name] = [json.loads(l) for l in (d / "locus_sets.jsonl").read_text().splitlines()]
    cfgs = [c for c in next(iter(notes.values()))[0]["bins"] if c != "clean"]

    def destroyed(r, c):
        cl = r["bins"]["clean"]
        return (cl - r["bins"][c]) / abs(cl) if abs(cl) > 0.5 else None

    def table(sel, label):
        res = {}
        if not sel:
            print(f"\n== necessity at the locus: {label}: no mentions =="); return res
        print(f"\n== necessity of the global prose-time set at the locus: {label} ({sum(len(v) for v in sel.values())} mentions, {len(sel)} notes) ==")
        print("share of the forced margin destroyed (per-note means; median and p10-p90 over notes)")
        for c in cfgs:
            pn = [np.mean([x for x in (destroyed(r, c) for r in rs) if x is not None]) for rs in sel.values()]
            pn = [x for x in pn if np.isfinite(x)]
            res[c] = {"median": float(np.median(pn)) if pn else None, "p10": q(pn, 10), "p90": q(pn, 90), "n": len(pn)}
        for k in (b for b in BINS if f"prose_top{b}" in res):
            w_r = w_b = n_s = 0
            for rs in sel.values():
                trip = [(destroyed(r, f"prose_top{k}_win"), destroyed(r, f"rand{k}_win"), destroyed(r, f"bot{k}_win")) for r in rs]
                trip = [t for t in trip if None not in t]
                if not trip:
                    continue
                n_s += 1
                w_r += np.mean([t[0] for t in trip]) > np.mean([t[1] for t in trip])
                w_b += np.mean([t[0] for t in trip]) > np.mean([t[2] for t in trip])
            f = lambda c: f"{res[c]['median']:+.2f} ({res[c]['p10']:+.2f}..{res[c]['p90']:+.2f})"
            print(f"  k={k:3d}: prose set, window positions {f(f'prose_top{k}_win')} | suffix positions {f(f'prose_top{k}_suf')} | both {f(f'prose_top{k}')}"
                  f" | random-k window {f(f'rand{k}_win')} | bottom-k window {f(f'bot{k}_win')}"
                  f" | prose > random on {w_r}/{n_s} notes (p {sign_p(w_r, n_s):.1e}), > bottom {w_b}/{n_s}")
            res[f"sign_k{k}"] = {"prose_gt_rand_win": [int(w_r), int(n_s)], "prose_gt_bot_win": [int(w_b), int(n_s)]}
        return res
    out["necessity"] = {"all": table(notes, "all attributed mentions"),
                        "window": table({n: [r for r in rs if r["category"] == "window"] for n, rs in notes.items() if any(r["category"] == "window" for r in rs)}, "decided in the window (d > 0)")}

    # ------------------------------------------------------------------ read side
    M, NE, CN, RK, OFF, ROW, NOTE = [], [], [], [], [], [], []
    cats = None
    Iwin = {}                                              # (note, row) -> per-head I over window positions (NH,)
    for d in dirs:
        z = np.load(d / "read_locus.npz")
        cats = list(z["cats"])
        M.append(z["mass"]); NE.append(z["neff"]); CN.append(z["counts"]); RK.append(z["rank"]); OFF.append(z["offset"]); ROW.append(z["row"])
        NOTE += [d.name] * len(z["rank"])
        za = np.load(d / "locus.npz")
        rows = {}
        for l in (d / "locus.jsonl").read_text().splitlines():
            r = json.loads(l)
            if "row" in r:
                rows[r["row"]] = r
        for rr in set(z["row"].tolist()):
            r = rows[int(rr)]
            A = za["A"][int(rr)].astype(np.float32)[: r["n_win"]]
            Iwin[(d.name, int(rr))] = -A.sum(0)
    M = np.concatenate(M); NE = np.concatenate(NE); CN = np.concatenate(CN); RK = np.concatenate(RK); OFF = np.concatenate(OFF); ROW = np.concatenate(ROW)
    NOTE = np.array(NOTE)
    C = {c: i for i, c in enumerate(cats)}
    reg = [C[c] for c in REGION]
    blk = reg + [C["blk_other_chapter"], C["blk_gap"]]
    region_share = M[:, :, reg].sum(-1)                    # (rows, P)
    block_share = M[:, :, blk].sum(-1)
    prior = CN[:, reg].sum(-1) / np.maximum(CN[:, blk].sum(-1), 1)      # chapter's share of block tokens
    lift = (region_share / np.maximum(block_share, 1e-9)) / prior[:, None]

    def group_table(sel, label):
        print(f"\n== read side at {label} ({int(sel.sum())} rows) ==")
        print(f"{'group':14s} {'region':>7s} {'other ch':>8s} {'note':>6s} {'prose':>6s} {'earlier self':>12s} {'sink':>5s} {'lift':>6s} {'n_eff':>6s}")
        res = {}
        for g, hs in groups.items():
            ii = [pidx[h] for h in hs]
            m = M[sel][:, ii].mean(1)                          # (rows, C)
            res[g] = {"region": float(m[:, reg].sum(-1).mean()), "other_chapter": float(m[:, C["blk_other_chapter"]].mean()),
                      "note": float(m[:, C["note"]].mean()), "prose": float(m[:, C["trace_prose"]].mean()),
                      "trace_self": float(m[:, C["trace_self"]].mean()), "sink": float(m[:, C["sink"]].mean()),
                      "lift": float(np.median(lift[sel][:, ii].mean(1))), "neff": float(np.median(NE[sel][:, ii].mean(1)))}
            v = res[g]
            print(f"{g:14s} {v['region']:7.3f} {v['other_chapter']:8.3f} {v['note']:6.3f} {v['prose']:6.3f} {v['trace_self']:12.3f} {v['sink']:5.2f} {v['lift']:6.2f} {v['neff']:6.0f}")
        # sign test per note: prose_top region share > random
        w = n = 0
        for note in sorted(set(NOTE[sel])):
            s2 = sel & (NOTE == note)
            a = region_share[s2][:, [pidx[h] for h in groups["prose_top"]]].mean()
            b = region_share[s2][:, [pidx[h] for h in groups["random"]]].mean()
            n += 1; w += a > b
        print(f"prose-time top-{len(groups['prose_top'])} region share > random on {w}/{n} notes (p {sign_p(w, n):.1e})")
        res["sign_region"] = [int(w), int(n)]
        return res
    out["read"] = {"locus": group_table(RK == 0, "the locus token"), "top_positions": group_table(RK > 0, "the prose-set's top window positions")}

    # per-head table, prose top-16, at the locus token
    print("\n== prose-time top heads at the locus token: what they read, and does reading the region go with mattering ==")
    print(f"{'head':8s} {'region':>7s} {'note':>6s} {'prose':>6s} {'self':>6s} {'sink':>5s} {'lift':>6s} {'n_eff':>6s} {'r(region, I_win)':>16s}")
    sel = RK == 0
    per_head = {}
    for h in groups["prose_top"]:
        pi = pidx[h]
        rs = region_share[sel, pi]
        imp = np.array([Iwin[(NOTE[i], int(ROW[i]))][h] for i in np.nonzero(sel)[0]])
        r = float(np.corrcoef(rs, imp)[0, 1]) if len(rs) > 2 and rs.std() > 0 and imp.std() > 0 else float("nan")
        per_head[labels[pi]] = {"region": float(rs.mean()), "note": float(M[sel, pi, C["note"]].mean()), "prose": float(M[sel, pi, C["trace_prose"]].mean()),
                                "self": float(M[sel, pi, C["trace_self"]].mean()), "sink": float(M[sel, pi, C["sink"]].mean()),
                                "lift": float(np.median(lift[sel, pi])), "neff": float(np.median(NE[sel, pi])), "r_region_imp": r}
        v = per_head[labels[pi]]
        print(f"{labels[pi]:8s} {v['region']:7.3f} {v['note']:6.3f} {v['prose']:6.3f} {v['self']:6.3f} {v['sink']:5.2f} {v['lift']:6.2f} {v['neff']:6.0f} {r:16.2f}")
    out["per_head_locus"] = per_head
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
