"""DT-005 screen, additional test 3 (record §1.7): how reliable is the ranked locus? From a ranking batch's attribution
(HD-rank-<tag>/<input>/attr.npz): the decision-specific importance I_kind - I_NULL per head (read_attribution's contrast), computed
on two disjoint halves of the inputs (odd / even in order), then the halves' Spearman correlation and top-k overlap for P2C and P2,
and the P2 vs P2C top-k overlap on all inputs (does the contrastive decision use its own heads?). A permutation floor: the same
statistics for two random halves of the NULL events' importance (a reference: it shares the heads' generic scale), and the floor
for a contrast -- the odd / even split applied to each input's NULL-half minus NULL-half contrast -- plus chance overlap k^2 / n_heads.
--site: rank on that site's decision events only. CPU only.

  python scripts/dt005/screen_locus_stability.py --run-dir $A/DT-005/eurlex/HD-rank-b0 --out $A/DT-005/eurlex/LOCUS_b0.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from read_attribution import Note   # noqa: E402


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ks", default="8,16,40")
    ap.add_argument("--site", default="", help="rank on the decision events of this site only (e.g. trace), as read_attribution --contrast --site")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    notes = [Note(d) for d in sorted(Path(args.run_dir).iterdir()) if (d / "attr.npz").exists()]
    res = {"n_inputs": len(notes)}

    def contrast(sub, kind):
        rows = []
        for nt in sub:
            x = nt.importance(kind, sel=(nt.site == args.site) if args.site else None); n0 = nt.importance("NULL")
            if x is not None and n0 is not None:
                rows.append(x - n0)
        return (np.mean(rows, 0), len(rows)) if rows else (None, 0)
    full = {}
    for kind in ("P2C", "P2"):
        a, na = contrast(notes[0::2], kind); b, nb = contrast(notes[1::2], kind); f, nf = contrast(notes, kind)
        if a is None or b is None:
            res[kind] = {"n_inputs_with_kind": nf, "note": "too few inputs with this kind in one half"}; continue
        full[kind] = f
        res[kind] = {"n_inputs_with_kind": nf, "halves_n": [na, nb], "split_half_spearman": spearman(a, b),
                     "split_half_topk_overlap": {str(k): len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) for k in ks}}
    # NULL floor: two random halves of each input's NULL events (seed 0)
    rng = np.random.default_rng(0); ha, hb = [], []
    for nt in notes:
        idx = np.nonzero(nt.kind == "NULL")[0]
        if len(idx) < 4:
            continue
        p = rng.permutation(idx); s1 = np.zeros(len(nt.kind), bool); s2 = np.zeros(len(nt.kind), bool)
        s1[p[: len(p) // 2]] = True; s2[p[len(p) // 2:]] = True
        ha.append(nt.importance("NULL", sel=s1)); hb.append(nt.importance("NULL", sel=s2))
    if ha:
        a, b = np.mean(ha, 0), np.mean(hb, 0)
        res["NULL_floor"] = {"split_spearman": spearman(a, b), "topk_overlap": {str(k): len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) for k in ks}}
        # the floor for a CONTRAST (added 2026-10-27: raw NULL importance carries the heads' generic scale, so NULL_floor is a reference,
        # not a floor): the same odd / even split of inputs applied to each input's NULL-half-1 minus NULL-half-2 contrast (expected 0)
        dd = [x - y for x, y in zip(ha, hb)]
        a, b = np.mean(dd[0::2], 0), np.mean(dd[1::2], 0)
        res["NULL_contrast_floor"] = {"split_half_spearman": spearman(a, b),
                                      "split_half_topk_overlap": {str(k): len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) for k in ks}}
        res["chance_topk_overlap"] = {str(k): round(k * k / len(a), 2) for k in ks}
    if "P2" in full and "P2C" in full:
        res["P2_vs_P2C_topk_overlap"] = {str(k): len(set(np.argsort(-full["P2"])[:k]) & set(np.argsort(-full["P2C"])[:k])) for k in ks}
        res["P2_vs_P2C_spearman"] = spearman(full["P2"], full["P2C"])
    Path(args.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
