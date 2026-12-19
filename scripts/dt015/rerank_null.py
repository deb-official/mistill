#!/usr/bin/env python3
"""DT-015 run E (PLAN/DT-015-PLACEBO-R6.md §3, item iii), CPU: the head rankings re-calibrated with the top-letter NULL.

Reads a stored HD pass (HD-001 or HD-002: <ex>/attr.npz, head_sets_contrast.json) and null_top.py's output for the same
notes, and:

  1. REPRODUCES the stored ranking: I_c = I_kind − I_NULL per note, averaged over notes (read_attribution.contrast_main's
     computation), from the stored attr.npz; the reproduced ranking must equal the stored head_sets_contrast.json
     ranking_contrast for every kind (else the re-ranking is not comparable and the script stops: exit 2).
  2. RE-RANKS with I_NULL' = the top-letter NULL importances of the same positions (merged exact / first-order exactly
     as the stored NULL was): I_c' = I_kind − I_NULL'. Writes head_sets_contrast_topnull.json in the stored file's
     schema (ranking_contrast, I_contrast as a flat list over head index, ci_lo / ci_hi, bh_pos / bh_neg, weights per
     bin), so knockin_e.py --sets-tn and the pools read it unchanged.
  3. REPORTS, per kind: top-8 / top-40 overlap of the two rankings, Spearman of I_c and I_c', BH discoveries of both;
     R6's table: the stored top-16 heads with I_kind, I_NULL (random letter), I_NULL' (top letter), I_c and I_c' and
     their ranks under I_c'; the number of stored top-16 heads with I_NULL < 0 (R6's prediction); the NULL margins and
     entropies under both targets. With --pools (a mech_config.json): the overlap of each re-ranked top-40 with the
     training pool of that kind (HD-002 → the MISTILL teacher pools).

Prints head labels, counts and statistics only.

  python scripts/dt015/rerank_null.py --stored $A/HD-001 --null $A/DT-015/E_NULL/HD-001 --out $A/DT-015/E_NULL/HD-001_rerank
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from read_attribution import BINS, Note, bh_reject, bootstrap_ci, softmax_weights  # noqa: E402

KINDS = ("P1", "P2", "P2C")


def null_new(nd: Path):
    """(H,) mean over the note's NULL events of I' = -Δmargin (exact where measured, else first-order)."""
    z = np.load(nd / "null_top.npz")
    M = np.where(np.isfinite(z["EX"]), z["EX"], z["A"])
    return (-M).mean(0), z


def ranks(x):
    return np.argsort(np.argsort(x))


def contrast(raw, nul):
    """(I_c, lo, hi, p, order) from per-note (n, H) raw and NULL importances -- contrast_main's computation."""
    Ic, lo, hi, p = bootstrap_ci(raw - nul)
    return Ic, lo, hi, p, np.argsort(-Ic)


def sets_record(labels, Ic, lo, hi, p, order, q=0.05):
    rec = {"ranking_contrast": [labels[j] for j in order], "I_contrast": Ic.tolist(), "ci_lo": lo.tolist(),
           "ci_hi": hi.tolist(), "bh_pos": int(bh_reject(p, q).sum()), "bh_neg": int(bh_reject(1 - p, q).sum()), "weights": {}}
    for k in BINS:
        w, tau = softmax_weights(Ic, order, k)
        rec["weights"][str(k)] = {"tau": tau, "w": {labels[j]: x for j, x in w.items()}}
    return rec


def overlap(a, b, k):
    return len(set(list(a)[:k]) & set(list(b)[:k]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored", required=True); ap.add_argument("--null", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pools", default="", help="a mech_config.json whose 'pools' are the training pools (HD-002's top-40)")
    a = ap.parse_args(argv)
    st, nu, out = Path(a.stored), Path(a.null), Path(a.out)
    dirs = [d for d in sorted(st.iterdir()) if (d / "attr.npz").exists()]
    missing = [d.name for d in dirs if not (nu / d.name / "null_top.done").exists()]
    if missing:
        print(f"FATAL: {len(missing)} of {len(dirs)} notes have no top-letter NULL pass"); return 1
    notes = [Note(d) for d in dirs]
    labels = notes[0].labels; H = len(labels)
    I0 = np.stack([nt.importance("NULL") for nt in notes])
    new = [null_new(nu / d.name) for d in dirs]
    I0n = np.stack([x[0] for x in new])
    stored = json.loads((st / "head_sets_contrast.json").read_text())
    res = {"notes": len(notes), "heads": H, "kinds": {}, "null_margins": {}}
    old_m = np.concatenate([nt.margin[nt.kind == "NULL"] for nt in notes])
    new_m = np.concatenate([z["margin"] for _, z in new]); new_e = np.concatenate([z["entropy"] for _, z in new])
    res["null_margins"] = {"random_letter": {"median": float(np.median(old_m)), "frac_negative": float(np.mean(old_m < 0))},
                           "top_letter": {"median": float(np.median(new_m)), "frac_negative": float(np.mean(new_m < 0)),
                                          "entropy_median": float(np.median(new_e))}}
    pools = json.loads(Path(a.pools).read_text())["pools"] if a.pools else None
    sets_new, ok = {}, True
    for kind in KINDS:
        per = [nt.importance(kind) for nt in notes]
        keep = [i for i, x in enumerate(per) if x is not None]
        raw = np.stack([per[i] for i in keep])
        Ic, lo, hi, p, order = contrast(raw, I0[keep])
        rep = [labels[j] for j in order] == stored[kind]["ranking_contrast"]
        ok &= rep
        Icn, lon, hin, pn, ordn = contrast(raw, I0n[keep])
        sets_new[kind] = sets_record(labels, Icn, lon, hin, pn, ordn)
        Ir = raw.mean(0); Nn = I0[keep].mean(0); Nt = I0n[keep].mean(0)
        _, _, _, p0 = bootstrap_ci(I0[keep])
        rank_new = {j: r for r, j in enumerate(ordn, 1)}
        top16 = [{"head": labels[j], "I": float(Ir[j]), "I_null_random": float(Nn[j]), "I_null_top": float(Nt[j]),
                  "I_c": float(Ic[j]), "I_c_top": float(Icn[j]), "rank_top": int(rank_new[j])} for j in order[:16]]
        k_res = {"reproduced_stored_ranking": bool(rep),
                 "top8_overlap": overlap(order, ordn, 8), "top40_overlap": overlap(order, ordn, 40),
                 "spearman_Ic_vs_Ic_top": float(np.corrcoef(ranks(Ic), ranks(Icn))[0, 1]),
                 "bh_stored": [int(bh_reject(p, 0.05).sum()), int(bh_reject(1 - p, 0.05).sum())],
                 "bh_top": [sets_new[kind]["bh_pos"], sets_new[kind]["bh_neg"]],
                 "top16_with_null_random_negative": int(sum(Nn[j] < 0 for j in order[:16])),
                 "top16_with_null_random_sig_negative": int(sum((Nn[j] < 0) and (1 - p0[j]) < 0.05 for j in order[:16])),
                 "top16": top16}
        if pools is not None and kind in pools:
            pool = set(pools[kind])
            k_res["pool_overlap_top40_stored"] = len(pool & {labels[j] for j in order[:40]})
            k_res["pool_overlap_top40_top"] = len(pool & {labels[j] for j in ordn[:40]})
        res["kinds"][kind] = k_res
        print(f"{kind}: reproduced {rep}; top-8 overlap {k_res['top8_overlap']}/8, top-40 {k_res['top40_overlap']}/40, "
              f"Spearman {k_res['spearman_Ic_vs_Ic_top']:.3f}; stored top-16 with I_NULL(random) < 0: "
              f"{k_res['top16_with_null_random_negative']}" + (f"; pool overlap top-40 {k_res.get('pool_overlap_top40_top')}/40" if pools else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "rerank.json").write_text(json.dumps(res, indent=1))
    if not ok:
        print("FATAL: the stored ranking was not reproduced from attr.npz; head_sets_contrast_topnull.json NOT written")
        return 2
    (out / "head_sets_contrast_topnull.json").write_text(json.dumps(sets_new, indent=1))
    print(f"wrote {out / 'head_sets_contrast_topnull.json'} and rerank.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
