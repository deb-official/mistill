#!/usr/bin/env python3
"""Readout for follow_through.py (rebuttal W3.3).

Per set S: forced drop dF = F0 - F_S (window ablation, margin read through the suffix at the locus), natural drop
dN = N0 - N_S_win (same window ablation, original continuation, margin at the code), sustained dN_all = N0 - N_S_all;
follow-through ratio dN / dF on mentions with dF >= --min-forced (for each set its own dF); the paired test of
prose_top16 against random16 on dN per note and per patient (sign, Wilcoxon, bootstrap); the drift |F0 - pass A|.

  python scripts/read_follow_through.py --run-dir artifacts/REBUTTAL/W3.3/teacher --out artifacts/REBUTTAL/W3.3/teacher_readout.json
"""
import argparse, json
from pathlib import Path

import numpy as np

from read_key_intervene import boot, patient, sign_p, wilcoxon_p

SETS = ("prose_top8", "prose_top16", "emission_top16", "random16", "prose_bottom16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-forced", type=float, default=1.0)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    recs = []
    for f in sorted(rd.glob("*/follow_through.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); r["note"] = f.parent.name; recs.append(r)
    ok = [r for r in recs if r.get("status") == "ok"]
    notes = sorted({r["note"] for r in ok})
    drift = np.array([abs(r["F0"] - r["F_passA"]) for r in ok if r.get("F_passA") is not None])
    print(f"{len(notes)} notes ({len({patient(n) for n in notes})} patients), {len(ok)} mentions "
          f"({len(recs) - len(ok)} not ok); |F0 - pass A| median {np.median(drift):.4f} max {drift.max():.4f}")
    F0 = np.array([r["F0"] for r in ok]); N0 = np.array([r["N0"] for r in ok])
    Nq = np.array([r["N0"] - r["N_emis_q"] for r in ok])
    print(f"clean: forced F0 median {np.median(F0):+.2f}, natural N0 median {np.median(N0):+.2f}; "
          f"emission top-16 at the code only: natural drop median {np.median(Nq):+.2f}")
    out = {"n_notes": len(notes), "n_mentions": len(ok), "drift_median": float(np.median(drift)), "drift_max": float(drift.max()),
           "F0_median": float(np.median(F0)), "N0_median": float(np.median(N0)), "emis_q_drop_median": float(np.median(Nq)), "sets": {}}
    for s in SETS:
        dF = np.array([r["F0"] - r[f"F_{s}"] for r in ok]); dN = np.array([r["N0"] - r[f"N_{s}_win"] for r in ok])
        dA = np.array([r["N0"] - r[f"N_{s}_all"] for r in ok])
        big = dF >= args.min_forced
        ratio = dN[big] / dF[big]
        c = {"dF_median": float(np.median(dF)), "dN_win_median": float(np.median(dN)), "dN_all_median": float(np.median(dA)),
             "dF_mean": float(dF.mean()), "dN_win_mean": float(dN.mean()), "dN_all_mean": float(dA.mean()),
             "n_big": int(big.sum()), "ratio_median": float(np.median(ratio)) if big.any() else float("nan"),
             "frac_N_flipped_win": float(np.mean([(r["N0"] > 0) and (r[f"N_{s}_win"] <= 0) for r in ok]))}
        out["sets"][s] = c
        print(f"  {s:<15} forced drop {np.median(dF):+.2f} | natural drop, window only {np.median(dN):+.3f} (mean {dN.mean():+.3f}), "
              f"sustained {np.median(dA):+.2f} | ratio dN/dF median {c['ratio_median']:+.2f} on {big.sum()} mentions with dF >= "
              f"{args.min_forced} | natural decision flipped by the window ablation {c['frac_N_flipped_win']:.1%}")
    for unit, key in (("note", lambda r: r["note"]), ("patient", lambda r: patient(r["note"]))):
        per = {}
        for r in ok:
            per.setdefault(key(r), []).append((r["N0"] - r["N_prose_top16_win"]) - (r["N0"] - r["N_random16_win"]))
        v = np.array([np.mean(x) for x in per.values()])
        k, n = int((v > 0).sum()), int((v != 0).sum())
        lo, hi = boot(v)
        out[f"prose16_vs_random16_by_{unit}"] = {"n": len(v), "mean": float(v.mean()), "ci": [lo, hi], "higher": k,
                                                 "lower": int((v < 0).sum()), "sign_p": sign_p(k, n), "wilcoxon_p": wilcoxon_p(v)}
        print(f"  natural drop prose_top16 - random16 per {unit} (n {len(v)}): mean {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], "
              f"higher {k} / lower {int((v < 0).sum())}, sign p {sign_p(k, n):.2g}, Wilcoxon p {wilcoxon_p(v):.2g}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
