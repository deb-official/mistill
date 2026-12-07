#!/usr/bin/env python3
"""Readout for evidence_edit.py (rebuttal W3.2 evidence edit).

Per variant v in {evidence, sibling, control, control_nd}: effect = m_ident - m_v (positive = removing the words
lowered the contrastive margin); with --mediate heads, effect_abl = m_ident_abl - m_v_abl and mediated share
(effect - effect_abl) / effect on events with |effect| >= --min-effect. Paired per event then clustered per note and per
patient: evidence - control, evidence - control_nd, sibling - control (sign, Wilcoxon, bootstrap). Coverage by status.

  python scripts/read_evidence_edit.py --run-dir artifacts/REBUTTAL/W3.2/evidence_teacher --out artifacts/REBUTTAL/W3.2/evidence_readout.json
"""
import argparse, collections, json
from pathlib import Path

import numpy as np

from read_key_intervene import boot, patient, sign_p, wilcoxon_p

VARIANTS = ("evidence", "sibling", "control", "control_nd")
PAIRS = (("evidence", "control"), ("evidence", "control_nd"), ("sibling", "control"))


def clustered(rows, vals, unit):
    key = (lambda r: r["note"]) if unit == "note" else (lambda r: patient(r["note"]))
    per = {}
    for r, v in zip(rows, vals):
        per.setdefault(key(r), []).append(v)
    v = np.array([np.mean(x) for x in per.values()])
    k, n = int((v > 0).sum()), int((v != 0).sum())
    lo, hi = boot(v)
    return {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)), "ci": [lo, hi], "higher": k,
            "lower": int((v < 0).sum()), "sign_p": sign_p(k, n), "wilcoxon_p": wilcoxon_p(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-effect", type=float, default=0.25)
    args = ap.parse_args()
    recs = []
    for f in sorted(Path(args.run_dir).glob("*/evidence_edit.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); r["note"] = f.parent.name; recs.append(r)
    cov = collections.Counter(r["status"] for r in recs)
    ok = [r for r in recs if r["status"] == "ok"]
    notes = sorted({r["note"] for r in ok})
    noise = np.array([abs(r["m_ident"] - r["m_clean"]) for r in ok])
    print(f"{len({r['note'] for r in recs})} notes, {len(recs)} P2C events: {dict(cov)}; read on {len(ok)} events in "
          f"{len(notes)} notes ({len({patient(n) for n in notes})} patients); |m_ident - m_clean| median {np.median(noise):.3f}")
    out = {"coverage": dict(cov), "n_ok": len(ok), "ident_noise_median": float(np.median(noise)), "variants": {}, "pairs": {}}
    for v in VARIANTS:
        rs = [r for r in ok if f"m_{v}" in r]
        if not rs:
            continue
        e = np.array([r["m_ident"] - r[f"m_{v}"] for r in rs])
        c = {"events": len(rs), "effect_median": float(np.median(e)), "effect_mean": float(e.mean()),
             "frac_positive": float((e > 0).mean()), "frac_negative": float((e < 0).mean())}
        if rs[0].get("m_ident_abl") is not None:
            ea = np.array([r["m_ident_abl"] - r[f"m_{v}_abl"] for r in rs])
            big = np.abs(e) >= args.min_effect
            c["effect_abl_median"] = float(np.median(ea)); c["effect_abl_mean"] = float(ea.mean())
            c["mediated_share_median"] = float(np.median((e[big] - ea[big]) / e[big])) if big.any() else float("nan")
            c["mediated_events"] = int(big.sum())
        nw = [r.get(f"{v}_nwords", 0) for r in rs]
        c["words_median"] = float(np.median(nw))
        out["variants"][v] = c
        print(f"  {v:<10} {len(rs):>4} events, {c['words_median']:.0f} words removed (median): effect median {np.median(e):+.3f} "
              f"mean {e.mean():+.3f}, > 0 on {c['frac_positive']:.0%}, < 0 on {c['frac_negative']:.0%}"
              + (f"; with L30H11+L38H39 ablated mean {c['effect_abl_mean']:+.3f}, mediated share median {c['mediated_share_median']:+.2f} "
                 f"({c['mediated_events']} events |effect| >= {args.min_effect})" if "effect_abl_mean" in c else ""))
    for a, b in PAIRS:
        rs = [r for r in ok if f"m_{a}" in r and f"m_{b}" in r]
        if not rs:
            continue
        d = [(r["m_ident"] - r[f"m_{a}"]) - (r["m_ident"] - r[f"m_{b}"]) for r in rs]
        c = {u: clustered(rs, d, u) for u in ("note", "patient")}
        c["events"] = len(rs); c["event_mean"] = float(np.mean(d))
        out["pairs"][f"{a}-{b}"] = c
        for u in ("note", "patient"):
            x = c[u]
            print(f"  {a} - {b:<10} per {u:<7} n {x['n']}: mean {x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}], median "
                  f"{x['median']:+.3f}, higher {x['higher']} / lower {x['lower']}, sign p {x['sign_p']:.2g}, Wilcoxon p {x['wilcoxon_p']:.2g}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
