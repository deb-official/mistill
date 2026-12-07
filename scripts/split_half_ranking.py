#!/usr/bin/env python3
"""W0.9: does the teacher's head discovery generalize across disjoint note halves?

The paper's global sets are the contrast ranking I_kind - I_NULL averaged over the characterization notes
(read_attribution.py); the teacher's own-heads row reads those sets on the same notes. This script splits the notes
by PATIENT into two halves at random (many splits), ranks on each half with the same contrast definition
(Note.importance, merged exact/first-order), and reports: Spearman between the two half rankings over all heads;
top-8 / top-16 / top-40 overlap between halves and of each half with the full ranking. Where the P2C exact
refinement exists (exact2.npz: the nominees patched at every P2C event), it also reports the cross-fit value: the
mean exact importance on half B of the top-k chosen on half A (by the contrast ranking, and by half-A exact
importance), as a fraction of the top-k chosen on half B itself (the in-sample optimum).

  python scripts/split_half_ranking.py --run-dir artifacts/HD-002 --out artifacts/REBUTTAL/W0.9/split_half_hd002.json
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_attribution import Note  # noqa: E402


def rankdata(a):
    o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def topk(v, k, within=None):
    idx = np.arange(len(v)) if within is None else np.asarray(within)
    return set(idx[np.argsort(-v[idx])[:k]].tolist())


def q(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)), "min": float(x.min()), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kinds", default="P1,P2,P2C")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default="8,16,40")
    ap.add_argument("--exact-cover", type=float, default=0.9, help="a head enters the exact cross-fit when it is patched on this fraction of the notes in both halves")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = [d for d in sorted(run.iterdir()) if (d / "attr.npz").exists()]
    notes = [Note(d) for d in dirs]
    H = len(notes[0].labels); labels = notes[0].labels
    ks = [int(k) for k in args.ks.split(",")]
    pid = [(re.match(r"(mimic_\d+)", n.name) or re.match(r"(\S+)", n.name)).group(1) for n in notes]
    patients = sorted(set(pid))
    rng = np.random.default_rng(args.seed)
    # P2C exact refinement (HD-001): per note, per head mean of -EX over the P2C events where that head was patched
    # (the top-40 by |A| per event plus the running global top-16); a head enters the cross-fit when it has a value on
    # at least --exact-cover of the notes in BOTH halves
    exact = {}
    for d, n in zip(dirs, notes):
        if (d / "exact2.npz").exists():
            z = np.load(d / "exact2.npz"); m = z["kind"].astype(str) == "P2C"
            if m.any():
                EX = z["EX"][m]; cnt = np.isfinite(EX).sum(0)
                v = np.full(H, np.nan); ok = cnt > 0
                v[ok] = np.nansum(-EX[:, ok], 0) / cnt[ok]
                exact[n.name] = v
    res = {"run": str(run), "n_notes": len(notes), "n_patients": len(patients), "splits": args.splits, "kinds": {}}
    print(f"{run.name}: {len(notes)} notes, {len(patients)} patients, {args.splits} patient-level splits")
    for kind in args.kinds.split(","):
        V, names = [], []
        for n in notes:
            a, z = n.importance(kind), n.importance("NULL")
            if a is not None and z is not None:
                V.append(a - z); names.append(n.name)
        V = np.stack(V); P = np.array([pid[[x.name for x in notes].index(nm)] for nm in names])
        full = V.mean(0); full_top = {k: topk(full, k) for k in ks}
        rho, ov, ov_full = [], {k: [] for k in ks}, {k: [] for k in ks}
        ex_rho, ex_ratio_contrast, ex_ratio_exact, ex_ov = [], {k: [] for k in ks}, {k: [] for k in ks}, {k: [] for k in ks}
        ups = sorted(set(P))
        for _ in range(args.splits):
            perm = rng.permutation(ups); A = set(perm[: len(perm) // 2])
            ma = np.array([p in A for p in P]); mb = ~ma
            IA, IB = V[ma].mean(0), V[mb].mean(0)
            rho.append(spearman(IA, IB))
            for k in ks:
                ta, tb = topk(IA, k), topk(IB, k)
                ov[k].append(len(ta & tb)); ov_full[k].append((len(ta & full_top[k]) + len(tb & full_top[k])) / 2)
            if kind == "P2C" and exact:
                EA = np.stack([exact[nm] for nm, x in zip(names, ma) if x and nm in exact]) if any(x and nm in exact for nm, x in zip(names, ma)) else None
                EB = np.stack([exact[nm] for nm, x in zip(names, mb) if x and nm in exact]) if any(x and nm in exact for nm, x in zip(names, mb)) else None
                if EA is None or EB is None:
                    continue
                cov_a, cov_b = np.isfinite(EA).mean(0), np.isfinite(EB).mean(0)
                nom = np.nonzero((cov_a >= args.exact_cover) & (cov_b >= args.exact_cover))[0]
                if len(nom) < min(ks) + 1:
                    continue
                with np.errstate(all="ignore"):
                    ea, eb = np.nanmean(EA, 0), np.nanmean(EB, 0)
                ex_rho.append(spearman(ea[nom], eb[nom]))
                for k in ks:
                    if k > len(nom):
                        continue
                    t_contrast_A = topk(IA, k, within=nom); t_exact_A = topk(ea, k, within=nom); t_exact_B = topk(eb, k, within=nom)
                    vB = lambda s: float(np.mean([eb[j] for j in s]))
                    ex_ratio_contrast[k].append(vB(t_contrast_A) / vB(t_exact_B)); ex_ratio_exact[k].append(vB(t_exact_A) / vB(t_exact_B))
                    ex_ov[k].append(len(t_exact_A & t_exact_B))
        r = {"n_notes": int(len(names)), "spearman_halves": q(rho),
             "top_overlap_halves": {str(k): q(ov[k]) for k in ks}, "top_overlap_with_full": {str(k): q(ov_full[k]) for k in ks},
             "full_top8": [labels[j] for j in np.argsort(-full)[:8]]}
        print(f"\n{kind}: {len(names)} notes; Spearman between half rankings median {r['spearman_halves']['median']:.3f} "
              f"[{r['spearman_halves']['q25']:.3f}, {r['spearman_halves']['q75']:.3f}]")
        for k in ks:
            print(f"  top-{k:<3d} overlap between halves median {np.median(ov[k]):.0f}/{k} [{np.percentile(ov[k],25):.0f}, {np.percentile(ov[k],75):.0f}]; "
                  f"each half vs the full ranking {np.median(ov_full[k]):.1f}/{k}")
        if ex_rho:
            r["exact_P2C"] = {"n_notes_with_exact": len(exact), "n_nominees": int(len(nom)), "spearman_halves_exact": q(ex_rho),
                              "crossfit_ratio_by_contrast": {str(k): q(ex_ratio_contrast[k]) for k in ks if ex_ratio_contrast[k]},
                              "crossfit_ratio_by_exact": {str(k): q(ex_ratio_exact[k]) for k in ks if ex_ratio_exact[k]},
                              "top_overlap_exact_halves": {str(k): q(ex_ov[k]) for k in ks if ex_ov[k]}}
            print(f"  exact P2C ({len(exact)} notes, {len(nom)} nominees): Spearman between half exact rankings median {np.median(ex_rho):.3f}")
            for k in ks:
                if ex_ratio_contrast[k]:
                    print(f"    cross-fit top-{k}: exact importance on B of the top-k chosen on A = {np.median(ex_ratio_contrast[k]):.3f} (by contrast ranking) / "
                          f"{np.median(ex_ratio_exact[k]):.3f} (by exact) of B's own top-k; exact top-{k} overlap between halves {np.median(ex_ov[k]):.0f}/{k}")
        res["kinds"][kind] = r
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
