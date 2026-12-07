#!/usr/bin/env python3
"""Readout for prefix_edit.py (W3.2): per variant, the edit effect on the P2C margin at the original decision and the
share of it carried by the named heads, over events and over notes.

  effect       = m_ident - m_edit                       (nats; positive = the edit removed support for the code; the
                                                         identity edit is the reference -- same re-feed path)
  effect_abl   = m_ident_abl - m_edit_abl               (the same with the --mediate heads mean-ablated in both passes)
  mediated     = (effect - effect_abl) / effect         (per event, where |effect| > --min-effect)
Prints per variant: n events, mean / median effect, sign test (effect > 0), median mediated share, and the per-note
means' median; the neutral edit against the string-copy controls (unrelated / othercat) paired per event. The identity
variant is the self-test: its |effect| must be ~0.

  python scripts/read_prefix_edit.py --run-dir artifacts/REBUTTAL/W3.2/teacher [--out ...json]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_mech import cp_ci, sign_p  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-effect", type=float, default=0.5, help="nats; mediated share is read only on events the edit moved this much")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    by_v = defaultdict(list); per_note = defaultdict(lambda: defaultdict(list)); paired = defaultdict(dict)
    n_notes = 0; status = defaultdict(int)
    for nd in sorted(p for p in run.iterdir() if (p / "prefix_edit.done").exists()):
        n_notes += 1
        for r in map(json.loads, (nd / "prefix_edit.jsonl").read_text().splitlines()):
            status[r.get("status", "?")] += 1
            if r.get("status") != "ok":
                continue
            ref, ref_abl = r.get("m_ident", r["m_clean"]), r.get("m_ident_abl", r["m_clean_abl"])
            if r["variant"] == "identity":
                ref, ref_abl = r["m_clean"], r["m_clean_abl"]                  # the identity row reports the re-feed noise itself
            eff = ref - r["m_edit"]; eff_abl = ref_abl - r["m_edit_abl"]
            med = (eff - eff_abl) / eff if abs(eff) > args.min_effect else None
            by_v[r["variant"]].append((eff, eff_abl, med, r["m_clean"], r["m_clean_abl"]))
            per_note[r["variant"]][nd.name].append(eff)
            paired[(nd.name, r["event"])][r["variant"]] = eff
    print(f"{n_notes} notes; records by status: {dict(status)}")
    res = {"n_notes": n_notes, "status": dict(status), "variants": {}}
    print(f"\n{'variant':10s} {'n':>5s} {'mean eff':>9s} {'median':>8s} {'eff>0':>9s} {'sign p':>8s} {'med. share (n)':>16s} {'note-mean median':>17s} {'clean margin':>13s}")
    for v, rows in by_v.items():
        eff = np.array([x[0] for x in rows]); abl = np.array([x[1] for x in rows]); med = [x[2] for x in rows if x[2] is not None]
        w = int((eff > 0).sum()); l = int((eff < 0).sum()); p = sign_p(max(w, l), w + l) if w + l else float("nan")
        note_means = [float(np.mean(e)) for e in per_note[v].values()]
        res["variants"][v] = {"n": len(eff), "effect_mean": float(eff.mean()), "effect_median": float(np.median(eff)), "effect_abl_mean": float(abl.mean()),
                              "higher": w, "lower": l, "sign_p": p, "mediated_median": (float(np.median(med)) if med else None), "n_mediated": len(med),
                              "note_mean_median": float(np.median(note_means)) if note_means else None,
                              "clean_margin_mean": float(np.mean([x[3] for x in rows])), "clean_abl_margin_mean": float(np.mean([x[4] for x in rows]))}
        r_ = res["variants"][v]
        print(f"{v:10s} {len(eff):5d} {eff.mean():+9.3f} {np.median(eff):+8.3f} {w:4d}/{l:<4d} {p:8.2g} "
              f"{(np.median(med) if med else float('nan')):+8.3f} ({len(med):4d}) {np.median(note_means) if note_means else float('nan'):+17.3f} {r_['clean_margin_mean']:+13.3f}")
    for ctl in ("unrelated", "othercat"):
        d = [p_["neutral"] - p_[ctl] for p_ in paired.values() if "neutral" in p_ and ctl in p_]
        if d:
            w = sum(1 for x in d if x > 0); l = sum(1 for x in d if x < 0)
            res[f"neutral_minus_{ctl}"] = {"n": len(d), "median": float(np.median(d)), "higher": w, "lower": l, "sign_p": sign_p(max(w, l), w + l)}
            print(f"neutral − {ctl:9s}: n {len(d)}, median Δ effect {np.median(d):+.3f}, neutral larger on {w}/{w + l}, sign p {sign_p(max(w, l), w + l):.2g}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1)); print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
