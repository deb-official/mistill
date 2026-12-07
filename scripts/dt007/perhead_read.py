#!/usr/bin/env python3
"""DT-007 Stage B2, the per-head read (PLAN/DT-007-EXPLAIN.md §4b item 7, pre-registered 2026-11-01 12:55 EST; DESCRIPTIVE, decides
nothing). Numbers and head labels only.

From evidence_heads_perhead.py's per-input .npz: for each arm and head, per input the mean over its window events of the within-note
gold-window lift L_gwin = [m(gwin) / m(doc)] / [n(gwin) / n(doc)] (events with note mass and gold-window tokens only). On the SHARED heads
(in the own P1 set of every bf16 MISTILL and every bf16 CoT-KD seed) and on the supervised P1 heads: per head the seed-paired MISTILL -
CoT-KD difference (codiesp_transfer_read.mean_contrast) and MISTILL - RandHeads; how many heads move up / down; the averages of the
per-head differences weighted by the supervised pool's weights and by each arm's own weights (why the two pooled reads disagreed); the
largest movers. Never overwrites.

  python scripts/dt007/perhead_read.py --root $A/DT-007/B2ph --batch test250 --out $A/DT-007/B2_PERHEAD_test250
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import SEEDS, mean_contrast                          # noqa: E402

M = "Qwen3-4B__mech__s{}"; V = "Qwen3-4B__vanilla_bf16__s{}"; R = "Qwen3-4B__mech_randheads_pool0_l0.3__s{}"


def load_arm(root, arm, batch):
    """(meta, {head: {input: L_gwin}}) or None without DONE."""
    d = Path(root) / arm / batch
    if not (d / "DONE").exists():
        return None
    meta = json.loads((d / "META.json").read_text()); per = {}
    for f in sorted(d.glob("*.npz")):
        z = np.load(f); heads = [str(h) for h in z["heads"]]; win = np.nonzero(z["ev_role"] == "window")[0]
        if not len(win):
            continue
        m = z["mass"][win]; n = z["counts"][win].astype(float)                    # (E, nh, 4: doc, gwin, gold, other), (E, 4)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = (m[:, :, 1] / m[:, :, 0]) / (n[:, None, 1] / n[:, None, 0])       # (E, nh)
        ok = (m[:, :, 0] > 0) & (n[:, None, 1] > 0) & (n[:, None, 0] > 0)
        L = np.where(ok, L, np.nan); mean = np.nanmean(L, 0) if np.isfinite(L).any() else np.full(len(heads), np.nan)
        for j, h in enumerate(heads):
            if np.isfinite(mean[j]):
                per.setdefault(h, {})[f.stem] = float(mean[j])
    return meta, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--batch", default="test250"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    arms = {}
    for t in (M, V, R):
        for s in SEEDS:
            x = load_arm(a.root, t.format(s), a.batch)
            if x is not None:
                arms[t.format(s)] = x
    miss = [t.format(s) for t in (M, V) for s in SEEDS if t.format(s) not in arms]
    if miss:
        print(f"INCOMPLETE (no DONE): {miss} -- not reading"); return 2
    own = lambda arm: arms[arm][0]["pools"]["own"]["P1"]
    sup = arms[M.format(0)][0]["pools"]["sup"]["P1"]
    shared = sorted(set.intersection(*[set(own(t.format(s))) for t in (M, V) for s in SEEDS]), key=lambda h: tuple(int(v) for v in h[1:].split("H")))
    focus = sorted(set(shared) | set(sup), key=lambda h: tuple(int(v) for v in h[1:].split("H")))
    rows = {}
    for h in focus:
        A = {s: arms[M.format(s)][1].get(h, {}) for s in SEEDS}; B = {s: arms[V.format(s)][1].get(h, {}) for s in SEEDS}
        if not all(A.values()) or not all(B.values()):
            continue
        c = mean_contrast(A, B)
        r = {"mistill_minus_cotkd": {k: c[k] for k in ("n_inputs", "mean", "ci95", "median")} | {"pos": c["sign"]["pos"], "neg": c["sign"]["neg"]},
             "w_sup": float(sup.get(h, 0.0)), "w_own_mistill": float(np.mean([own(M.format(s)).get(h, 0.0) for s in SEEDS])),
             "w_own_cotkd": float(np.mean([own(V.format(s)).get(h, 0.0) for s in SEEDS])), "shared": h in shared, "in_sup": h in sup}
        Rr = {s: arms[R.format(s)][1].get(h, {}) for s in SEEDS if R.format(s) in arms}
        if Rr and all(Rr.values()):
            cr = mean_contrast(A, Rr); r["mistill_minus_randheads"] = {k: cr[k] for k in ("n_inputs", "mean", "ci95")}
        rows[h] = r
    d = {h: r["mistill_minus_cotkd"]["mean"] for h, r in rows.items()}
    wavg = lambda key: (sum(rows[h][key] * d[h] for h in rows) / sum(rows[h][key] for h in rows)) if sum(rows[h][key] for h in rows) > 0 else None
    summ = {"n_shared": len(shared), "n_focus_read": len(rows), "up": sum(v > 0 for v in d.values()), "down": sum(v < 0 for v in d.values()),
            "up_ci": sum(rows[h]["mistill_minus_cotkd"]["ci95"][0] > 0 for h in rows), "down_ci": sum(rows[h]["mistill_minus_cotkd"]["ci95"][1] < 0 for h in rows),
            "wavg_sup": wavg("w_sup"), "wavg_own_mistill": wavg("w_own_mistill"), "wavg_own_cotkd": wavg("w_own_cotkd"), "unweighted_mean": float(np.mean(list(d.values()))) if d else None}
    corr = None
    if len(rows) > 3:
        x = np.array([rows[h]["w_own_mistill"] - rows[h]["w_sup"] for h in rows]); y = np.array([d[h] for h in rows])
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); corr = float(np.corrcoef(rx, ry)[0, 1])
    summ["spearman_delta_vs_own_minus_sup_weight"] = corr
    res = {"rule": "PLAN/DT-007-EXPLAIN.md §4b item 7 (descriptive)", "batch": a.batch, "summary": summ, "heads": rows}
    top = sorted(rows, key=lambda h: -abs(d[h]))[:12]
    f = lambda c: f"{c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
    md = [f"# DT-007 Stage B2 — per-head window gold-window lift, {a.batch} (PLAN §4b item 7; descriptive)\n",
          f"Shared own P1 heads (every bf16 MISTILL and CoT-KD seed): {summ['n_shared']}; read {summ['n_focus_read']} heads (shared ∪ the supervised P1 pool).\n",
          f"MISTILL − CoT-KD per head: up {summ['up']} (interval above 0: {summ['up_ci']}), down {summ['down']} (interval below 0: {summ['down_ci']}). "
          f"Averages of the per-head differences: unweighted {summ['unweighted_mean']:+.3f}; weighted by the supervised pool {summ['wavg_sup']:+.3f}; "
          f"by MISTILL's own weights {summ['wavg_own_mistill']:+.3f}; by CoT-KD's own weights {summ['wavg_own_cotkd']:+.3f}. "
          f"Spearman(per-head difference, MISTILL own weight − sup weight) = {corr if corr is None else round(corr, 3)}.\n",
          "| head | MISTILL − CoT-KD [95 %] | up / down inputs | − RandHeads | w sup | w own MISTILL | w own CoT-KD | shared |", "|---|---|---|---|---|---|---|---|"]
    for h in top:
        r = rows[h]; c = r["mistill_minus_cotkd"]
        md.append(f"| {h} | {f(c)} | {c['pos']} / {c['neg']} | {f(r['mistill_minus_randheads']) if 'mistill_minus_randheads' in r else '—'} | "
                  f"{r['w_sup']:.3f} | {r['w_own_mistill']:.3f} | {r['w_own_cotkd']:.3f} | {'y' if r['shared'] else 'n'} |")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
