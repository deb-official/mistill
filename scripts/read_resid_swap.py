#!/usr/bin/env python3
"""Readout for resid_swap.py (rebuttal S2-B).

Per swap kind (locus, tail: forced + natural; code: natural) and grid layer: median target-letter drop and donor-letter
rise. l* = the grid layer with the largest median forced drop under the tail swap (chosen from forced data only). At
l*: transport ratio dN/dF on mentions with dF >= --min-forced, the natural target drop and donor rise per note and per
patient (sign, Wilcoxon, bootstrap). Code-token profile: median natural drop by layer and the flip layer (first grid
layer where the median natural target margin under the code swap is negative).

  python scripts/read_resid_swap.py --run-dir artifacts/REBUTTAL/S2-B/teacher --out artifacts/REBUTTAL/S2-B/teacher_readout.json
"""
import argparse, json
from pathlib import Path

import numpy as np

from read_key_intervene import boot, patient, sign_p, wilcoxon_p


def clustered(ok, vals, unit):
    key = (lambda r: r["note"]) if unit == "note" else (lambda r: patient(r["note"]))
    per = {}
    for r, v in zip(ok, vals):
        per.setdefault(key(r), []).append(v)
    v = np.array([np.mean(x) for x in per.values()])
    k, n = int((v > 0).sum()), int((v != 0).sum())
    lo, hi = boot(v)
    return {"n": len(v), "mean": float(v.mean()), "ci": [lo, hi], "higher": k, "lower": int((v < 0).sum()),
            "sign_p": sign_p(k, n), "wilcoxon_p": wilcoxon_p(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-forced", type=float, default=1.0)
    args = ap.parse_args()
    recs = []
    for f in sorted(Path(args.run_dir).glob("*/resid_swap.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); r["note"] = f.parent.name; recs.append(r)
    ok = [r for r in recs if r.get("status") == "ok"]
    grid = ok[0]["grid"] if ok else []
    print(f"{len({r['note'] for r in ok})} notes, {len(ok)} mentions ({len(recs) - len(ok)} not ok); grid {grid}")
    out = {"n_mentions": len(ok), "grid": grid, "profile": {}}
    for kind, reads in (("locus", "FN"), ("tail", "FN"), ("code", "N")):
        for rd in reads:
            row = []
            for l in grid:
                base, key = ("F0", f"F_{kind}_{l}") if rd == "F" else ("N0", f"N_{kind}_{l}")
                td = np.array([r[base][0] - r[key][0] for r in ok]); dr = np.array([r[key][1] - r[base][1] for r in ok])
                row.append({"layer": l, "target_drop_median": float(np.median(td)), "donor_rise_median": float(np.median(dr)),
                            "target_margin_median": float(np.median([r[key][0] for r in ok]))})
            out["profile"][f"{kind}_{rd}"] = row
            print(f"  {kind:<5} {'forced ' if rd == 'F' else 'natural'}: " + "  ".join(
                f"L{x['layer']} {x['target_drop_median']:+.2f}/{x['donor_rise_median']:+.2f}" for x in row))
    tf = out["profile"]["tail_F"]
    lstar = max(tf, key=lambda x: x["target_drop_median"])["layer"]
    cf = out["profile"]["code_N"]
    flip = next((x["layer"] for x in cf if x["target_margin_median"] < 0), None)
    dF = np.array([r["F0"][0] - r[f"F_tail_{lstar}"][0] for r in ok]); dN = np.array([r["N0"][0] - r[f"N_tail_{lstar}"][0] for r in ok])
    rise = np.array([r[f"N_tail_{lstar}"][1] - r["N0"][1] for r in ok])
    big = dF >= args.min_forced
    out.update({"l_star": lstar, "code_flip_layer": flip, "n_big": int(big.sum()),
                "transport_ratio_median": float(np.median(dN[big] / dF[big])) if big.any() else float("nan"),
                "natural_drop_at_lstar": {u: clustered(ok, dN, u) for u in ("note", "patient")},
                "donor_rise_at_lstar": {u: clustered(ok, rise, u) for u in ("note", "patient")}})
    print(f"l* = L{lstar} (largest median forced drop, tail swap); code-token flip layer: {flip}")
    print(f"at l*: forced drop median {np.median(dF):+.2f}, natural drop {np.median(dN):+.3f}, donor natural rise {np.median(rise):+.3f}; "
          f"transport ratio dN/dF median {out['transport_ratio_median']:+.2f} on {big.sum()} mentions with dF >= {args.min_forced}")
    for name in ("natural_drop_at_lstar", "donor_rise_at_lstar"):
        for u in ("note", "patient"):
            c = out[name][u]
            print(f"  {name} per {u:<7} n {c['n']}: mean {c['mean']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}], higher {c['higher']} / "
                  f"lower {c['lower']}, sign p {c['sign_p']:.2g}, Wilcoxon p {c['wilcoxon_p']:.2g}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
