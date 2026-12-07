#!/usr/bin/env python3
"""DT-009: how far a teacher-side control target set is from the ranked one, before any student is trained.

For every training note present in both sets and every supervised row, the bucket distributions p of the ranked set
(DT-001/targets_mech_dtk) and of a control set are compared: total variation (0.5 * sum |p - q|) and KL(ranked || control)
in nats (eps-smoothed). Rows are grouped by their pool (P1, P2, P2C: the event rows whose pool the control replaces; the
locus rows of the P1 window, whose pool is kept and must not move). For the event rows the region mass m and the margin
contribution c are compared too. With --control-attn, the second set of the same pass is checked: its p must equal the
control's, and its m and c must reproduce the ranked set's (the pass recomputes them through the ranked pools, so this
is the regression of the new code path against the stored targets).

The pre-registered rule (PLAN/DT-009 Section 2): a control "barely differs" from the ranked target when the median
KL(ranked || control) is below --kl-floor (0.05 nats) on BOTH the P2 and the P2C rows.

  python scripts/dt009/target_divergence.py --ranked $A/DT-001/targets_mech_dtk --control $A/DT-009/targets_mech_dtk_tuni \\
      --control-attn $A/DT-009/targets_mech_dtk_tuni_attn --out $A/DT-009/divergence_tuni.json
"""
import argparse, glob, json, os, sys
from pathlib import Path

import torch


def quant(x, qs=(0.25, 0.5, 0.75)):
    if not len(x):
        return [float("nan")] * len(qs)
    t = torch.tensor(x, dtype=torch.float64)
    return [float(torch.quantile(t, q)) for q in qs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", required=True); ap.add_argument("--control", required=True)
    ap.add_argument("--control-attn", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--kl-floor", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--require-notes", type=int, default=0, help="the pre-registered read: exit 1 unless exactly this many notes are compared "
                    "with no missing, layout-mismatched, m/c-length-mismatched or (with --control-attn) attention-scope-missing record")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.control}/*.mech.pt"))
    if a.limit:
        files = files[:a.limit]
    acc, n_notes, n_missing, n_layout = {}, 0, 0, 0
    n_mc_len, n_attn_missing = 0, 0
    reg = {"p_attn_vs_control_max": 0.0, "m_attn_vs_ranked_max": 0.0, "c_attn_vs_ranked_max": 0.0, "c_attn_vs_ranked_abs": [],
           "locus_p_control_vs_ranked_max": 0.0, "n": 0}
    for f in files:
        ex = os.path.basename(f)
        fr = os.path.join(a.ranked, ex)
        if not os.path.exists(fr):
            n_missing += 1; continue
        c = torch.load(f, weights_only=False, map_location="cpu"); r = torch.load(fr, weights_only=False, map_location="cpu")
        at = None
        if a.control_attn:
            if os.path.exists(os.path.join(a.control_attn, ex)):
                at = torch.load(os.path.join(a.control_attn, ex), weights_only=False, map_location="cpu")
            else:
                n_attn_missing += 1
        n_notes += 1
        for ph, sc in c["phases"].items():
            sr = r["phases"].get(ph)
            if sr is None or list(sr["keys"]) != list(sc["keys"]) or sr["p"].shape != sc["p"].shape:
                n_layout += 1; continue
            P = sr["p"].double().clamp_min(0); Q = sc["p"].double().clamp_min(0)
            P = (P + a.eps) / (P + a.eps).sum(1, keepdim=True); Q = (Q + a.eps) / (Q + a.eps).sum(1, keepdim=True)
            tv = 0.5 * (P - Q).abs().sum(1); kl = (P * (P / Q).log()).sum(1)
            pools = [row[1] for row in sc["rows"]]
            for i, kind in enumerate(pools):
                d = acc.setdefault(kind, {"tv": [], "kl": [], "dm": [], "m_r": [], "m_c": [], "c_r": [], "c_c": []})
                d["tv"].append(float(tv[i])); d["kl"].append(float(kl[i]))
            ev_rows = [row for row in sc["rows"] if row[1] != "locus"]      # m and c: one value per EVENT row, in row order
            if not (len(ev_rows) == len(sr["m"]) == len(sc["m"])):
                n_mc_len += 1
            else:
                for j, row in enumerate(ev_rows):
                    d = acc[row[1]]
                    d["m_r"].append(float(sr["m"][j])); d["m_c"].append(float(sc["m"][j])); d["dm"].append(abs(float(sr["m"][j]) - float(sc["m"][j])))
                    d["c_r"].append(float(sr["c"][j])); d["c_c"].append(float(sc["c"][j]))
            loc = [i for i, kind in enumerate(pools) if kind == "locus"]
            if loc:
                reg["locus_p_control_vs_ranked_max"] = max(reg["locus_p_control_vs_ranked_max"], float((sr["p"].float()[loc] - sc["p"].float()[loc]).abs().max()))
            if at is not None and ph in at["phases"]:
                sa = at["phases"][ph]
                reg["n"] += 1
                reg["p_attn_vs_control_max"] = max(reg["p_attn_vs_control_max"], float((sa["p"].float() - sc["p"].float()).abs().max()))
                if len(sa["m"]) == len(sr["m"]) and len(sa["m"]):
                    reg["m_attn_vs_ranked_max"] = max(reg["m_attn_vs_ranked_max"], float((sa["m"].float() - sr["m"].float()).abs().max()))
                    dc = (sa["c"].float() - sr["c"].float()).abs()
                    reg["c_attn_vs_ranked_max"] = max(reg["c_attn_vs_ranked_max"], float(dc.max())); reg["c_attn_vs_ranked_abs"] += [float(x) for x in dc]
    res = {"ranked": a.ranked, "control": a.control, "notes": n_notes, "missing_in_ranked": n_missing, "phase_layout_mismatch": n_layout, "pools": {}}
    print(f"{n_notes} notes compared ({n_missing} not in the ranked set, {n_layout} phase layouts differing)")
    print(f"{'pool':6s} {'rows':>7s} | TV q25 / median / q75      | KL(ranked||control) q25 / median / q75 | share TV<0.05 | m ranked / control (median) | |c| ranked / control (median)")
    for kind in sorted(acc):
        d = acc[kind]; tvq = quant(d["tv"]); klq = quant(d["kl"])
        small = sum(1 for x in d["tv"] if x < 0.05) / max(1, len(d["tv"]))
        mr, mc = quant(d["m_r"], (0.5,))[0], quant(d["m_c"], (0.5,))[0]
        cr, cc = quant([abs(x) for x in d["c_r"]], (0.5,))[0], quant([abs(x) for x in d["c_c"]], (0.5,))[0]
        res["pools"][kind] = {"rows": len(d["tv"]), "tv_q25_med_q75": tvq, "kl_q25_med_q75": klq, "share_tv_below_0.05": small,
                              "m_median_ranked": mr, "m_median_control": mc, "abs_c_median_ranked": cr, "abs_c_median_control": cc,
                              "abs_dm_median": quant(d["dm"], (0.5,))[0]}
        print(f"{kind:6s} {len(d['tv']):7d} | {tvq[0]:.3f} / {tvq[1]:.3f} / {tvq[2]:.3f}     | {klq[0]:.3f} / {klq[1]:.3f} / {klq[2]:.3f}                  | {small:.3f}         | {mr:.3f} / {mc:.3f}            | {cr:.3f} / {cc:.3f}")
    med = {k: res["pools"].get(k, {}).get("kl_q25_med_q75", [float('nan')] * 3)[1] for k in ("P2", "P2C")}
    res["kl_floor"] = a.kl_floor
    res["counts"] = {"notes": n_notes, "missing_in_ranked": n_missing, "phase_layout_mismatch": n_layout,
                     "m_c_length_mismatch": n_mc_len, "attn_scope_missing": n_attn_missing}
    if any(v != v for v in med.values()):
        res["barely_differs"] = None
        print(f"pre-registered rule: NOT READ (no P2 or no P2C rows: {med})")
    else:
        res["barely_differs"] = bool(all(v < a.kl_floor for v in med.values()))
        print(f"pre-registered rule: median KL at P2 {med['P2']:.3f}, at P2C {med['P2C']:.3f}; floor {a.kl_floor} -> the control {'BARELY DIFFERS from' if res['barely_differs'] else 'DIFFERS from'} the ranked target")
    print(f"counts: {res['counts']}")
    reg["c_attn_vs_ranked_median"] = quant(reg.pop("c_attn_vs_ranked_abs"), (0.5,))[0]
    res["regression"] = reg
    print(f"window rows (pool kept): max |p control - p ranked| = {reg['locus_p_control_vs_ranked_max']:.2e}")
    if a.control_attn:
        print(f"second set ({reg['n']} phase records): max |p - control p| = {reg['p_attn_vs_control_max']:.2e}; against the stored ranked set: "
              f"max |m| diff {reg['m_attn_vs_ranked_max']:.2e}, |c| diff max {reg['c_attn_vs_ranked_max']:.2e} median {reg['c_attn_vs_ranked_median']:.2e}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if a.require_notes:
        bad = (n_notes != a.require_notes or n_missing or n_layout or n_mc_len or n_attn_missing or res["barely_differs"] is None)
        if bad:
            print(f"FATAL: --require-notes {a.require_notes}: {res['counts']}; the pre-registered read needs a complete, consistent set"); return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
