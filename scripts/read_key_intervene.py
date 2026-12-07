#!/usr/bin/env python3
"""Readout for key_intervene.py (rebuttal S2-A).

Per (kind, head) and key set: events, the head's whole effect E = m_clean - m_abl, the key-side effect
D = m_ref - m_<set>, share = D / E on events where E > --min-effect, and the paired test of the named set against its
matched control (region vs rand at P1; trace vs rand_tr, line vs rand_ln at P2C): per-cluster mean of
D_named - D_rand, sign test and Wilcoxon over clusters, bootstrap CI over clusters. Clusters are notes and, for
HD-001's paired variants (<id>_full / <id>_nodx), patients.

  python scripts/read_key_intervene.py --run-dir artifacts/REBUTTAL/S2-A/teacher --out artifacts/REBUTTAL/S2-A/teacher_readout.json
"""
import argparse, json, re
from math import comb
from pathlib import Path

import numpy as np

PAIRS = {"P1": [("region", "rand")], "P2C": [("trace", "rand_tr"), ("line", "rand_ln")]}


def sign_p(k, n):
    if n == 0:
        return float("nan")
    t = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * t))


def wilcoxon_p(x):
    try:
        from scipy.stats import wilcoxon
        x = [v for v in x if v != 0]
        return float(wilcoxon(x).pvalue) if len(x) >= 5 else float("nan")
    except Exception:
        return float("nan")


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)))


def patient(ex):
    return re.sub(r"_(full|nodx)$", "", ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-effect", type=float, default=0.1)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    recs = []
    for f in sorted(rd.glob("*/key_intervene.jsonl")):
        for l in f.read_text().splitlines():
            r = json.loads(l); r["note"] = f.parent.name; recs.append(r)
    notes = sorted({r["note"] for r in recs})
    print(f"{len(notes)} notes ({len({patient(n) for n in notes})} patients), {len(recs)} reads")
    out = {"n_notes": len(notes), "min_effect": args.min_effect, "cells": {}}
    for kind in ("P1", "P2C"):
        heads = sorted({r["head"] for r in recs if r["kind"] == kind}, key=lambda h: (h == "SET", h))
        for h in heads:
            rs = [r for r in recs if r["kind"] == kind and r["head"] == h]
            E = np.array([r["m_clean"] - r["m_abl"] for r in rs])
            kern = np.array([abs(r["m_ref"] - r["m_clean"]) for r in rs])
            cell = {"events": len(rs), "E_median": float(np.median(E)), "E_mean": float(E.mean()),
                    "frac_E_above": float((E > args.min_effect).mean()), "ref_kernel_noise_median": float(np.median(kern))}
            print(f"\n== {kind} {h}: {len(rs)} events; head effect E median {np.median(E):+.3f} mean {E.mean():+.3f}; "
                  f"E > {args.min_effect} on {(E > args.min_effect).mean():.0%}; |m_ref - m_clean| median {np.median(kern):.4f}")
            for named, ctrl in PAIRS[kind]:
                ok = [r for r in rs if r.get(f"m_{named}") is not None and r.get(f"m_{ctrl}") is not None]
                if not ok:
                    continue
                Dn = np.array([r["m_ref"] - r[f"m_{named}"] for r in ok])
                Dc = np.array([r["m_ref"] - r[f"m_{ctrl}"] for r in ok])
                Ee = np.array([r["m_clean"] - r["m_abl"] for r in ok])
                big = Ee > args.min_effect
                sh_n = Dn[big] / Ee[big]; sh_c = Dc[big] / Ee[big]
                short = sum(1 for r in ok if r.get("rand_short") or (named == "trace" and r.get("rand_tr_short"))
                            or (named == "line" and r.get("rand_ln_short")))
                c = {"events": len(ok), "D_named_median": float(np.median(Dn)), "D_named_mean": float(Dn.mean()),
                     "D_ctrl_median": float(np.median(Dc)), "D_ctrl_mean": float(Dc.mean()),
                     "share_named_median": float(np.median(sh_n)) if big.any() else float("nan"),
                     "share_ctrl_median": float(np.median(sh_c)) if big.any() else float("nan"),
                     "events_E_above": int(big.sum()), "ctrl_short": short}
                print(f"   {named:>6} vs {ctrl:<7} {len(ok)} events (control short on {short}): D {np.median(Dn):+.3f} / "
                      f"{np.median(Dc):+.3f} (median), {Dn.mean():+.3f} / {Dc.mean():+.3f} (mean); share of E (E > "
                      f"{args.min_effect}, {big.sum()} events) {c['share_named_median']:+.2f} / {c['share_ctrl_median']:+.2f}")
                for unit, key in (("note", lambda r: r["note"]), ("patient", lambda r: patient(r["note"]))):
                    per = {}
                    for r, dn, dc in zip(ok, Dn, Dc):
                        per.setdefault(key(r), []).append(dn - dc)
                    v = np.array([np.mean(x) for x in per.values()])
                    k, n = int((v > 0).sum()), int((v != 0).sum())
                    lo, hi = boot(v)
                    c[f"by_{unit}"] = {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)), "ci": [lo, hi],
                                       "higher": k, "lower": int((v < 0).sum()), "sign_p": sign_p(k, n), "wilcoxon_p": wilcoxon_p(v)}
                    print(f"      per {unit:<7} n {len(v)}: D_named - D_ctrl mean {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], median "
                          f"{np.median(v):+.3f}, higher {k} / lower {int((v < 0).sum())}, sign p {sign_p(k, n):.2g}, "
                          f"Wilcoxon p {c[f'by_{unit}']['wilcoxon_p']:.2g}")
                cell[f"{named}_vs_{ctrl}"] = c
            out["cells"][f"{kind}:{h}"] = cell
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
