#!/usr/bin/env python3
"""DT-007 Stage D1 -- THE read (PLAN/DT-007-EXPLAIN.md §6a, pre-registered 2026-11-01 14:27 EST before any D1 output). Numbers only.

Per event (status ok): d_v = (m_ident - m_v) / max(|m_ident|, 1 nat) for v in {evidence, control}; Delta = d_evidence - d_control (the
evidence-specific normalised margin drop). Under own-heads ablation (P1 events) the same with the ablated margins, each normalised by its
own identity margin: Delta_abl; mediated = Delta - Delta_abl. Per document the mean over its events of the kind.
  VALIDITY  the teacher's Delta at P1, input-bootstrap interval above 0 -- read first; a failure labels the primary "no target".
  PRIMARY   bf16 MISTILL - bf16 CoT-KD in Delta at P1 (codiesp_transfer_read.mean_contrast over the three seed pairs).
            detected = interval above 0; meaningful = the THRESHOLDS file's rule (mean >= min_mean AND every seed pair's per-document
            median difference > 0).
Secondaries (decide nothing): Delta at P2C; d_evidence at P1; the mediated part at P1; MISTILL - RandHeads; the fp32 pair; MISTILL s0 -
no-window s0; levels. The lock is checked first (exit 3), a mapping-mismatched input refuses the batch (exit 4), never overwrites.

  python scripts/dt007/evidence_delete_read.py --root $A/DT-007/D1 --batch test250 --lock $A/DT-007/D1/LOCK.json \
      --thresholds $A/DT-007/D1/THRESHOLDS.json --out $A/DT-007/D1_RESULT_test250
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import GROUPS, PRIMARY, SEEDS, mean_contrast           # noqa: E402
from evidence_heads_read import MISTILL, NOWIN, level, load                       # noqa: E402
import lock as LK                                                                 # noqa: E402

CELLS = [("P1", "delta"), ("P1", "d_evidence"), ("P1", "mediated"), ("P1", "delta_abl"), ("P2C", "delta"), ("P2C", "d_evidence")]


def event_values(e):
    """{quantity: value} for one ok event (None where undefined)."""
    mi = e["m_ident"]; den = max(abs(mi), 1.0)
    d_ev = (mi - e["m_evidence"]) / den; d_ct = (mi - e["m_control"]) / den
    v = {"d_evidence": d_ev, "delta": d_ev - d_ct, "delta_abl": None, "mediated": None}
    if e.get("m_ident_abl") is not None:
        ma = e["m_ident_abl"]; dena = max(abs(ma), 1.0)
        v["delta_abl"] = (ma - e["m_evidence_abl"]) / dena - (ma - e["m_control_abl"]) / dena
        v["mediated"] = v["delta"] - v["delta_abl"]
    return v


def per_input(recs, kind, quant):
    out = {}
    for r in recs:
        vals = [event_values(e)[quant] for e in r.get("events", []) if e.get("status") == "ok" and e["kind"] == kind]
        vals = [x for x in vals if x is not None]
        if vals:
            out[r["input"]] = float(np.mean(vals))
    return out


def detected(c):
    return bool(c.get("n_inputs") and c.get("ci95") and c["ci95"][0] > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--batch", default="test250"); ap.add_argument("--lock", required=True)
    ap.add_argument("--thresholds", required=True); ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists() or Path(a.out + ".md").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    bad = LK.check(a.lock, a.repo)
    if bad:
        print(f"LOCK MISMATCH: {bad}"); return 3
    thr = json.loads(Path(a.thresholds).read_text())
    arms = load(a.root, a.batch)
    mism = {arm: [r["input"] for r in recs if r.get("skipped")] for arm, recs in arms.items()}
    mism = {k: v for k, v in mism.items() if v}
    if mism:
        print(f"MAPPING MISMATCH in the batch (refused): {mism}"); return 4
    status = {arm: dict(sorted({s: sum(1 for r in recs for e in r.get("events", []) if e.get("status") == s) for s in
                                {e.get("status") for r in recs for e in r.get("events", [])}}.items())) for arm, recs in arms.items()}
    res = {"rule": "PLAN/DT-007-EXPLAIN.md §6a (pre-registered 2026-11-01 14:27 EST)", "thresholds": thr, "batch": a.batch, "arms_read": sorted(arms),
           "event_status": status, "levels": {}, "contrasts": {}, "nowindow": {}}
    vals = defaultdict(dict)
    for arm, recs in arms.items():
        for cell in CELLS:
            v = per_input(recs, *cell)
            if v:
                vals[cell][arm] = v; res["levels"].setdefault("|".join(cell), {})[arm] = level(v)
    tl = level(vals.get(("P1", "delta"), {}).get("teacher", {}))
    valid = bool(tl.get("n_inputs") and tl["ci95"][0] > 0)
    res["validity"] = {"teacher_P1_delta": tl, "teacher_decision_depends_on_evidence": valid}
    for cell in CELLS:
        key = "|".join(cell); res["contrasts"][key] = {}
        for g, (pa, pb) in GROUPS.items():
            A = {s: vals[cell][pa.format(s)] for s in SEEDS if pa.format(s) in vals[cell]}
            B = {s: vals[cell][pb.format(s)] for s in SEEDS if pb.format(s) in vals[cell]}
            c = mean_contrast(A, B) if set(A) & set(B) else {"n_inputs": 0, "note": "no complete seed pair"}
            c["detected"] = detected(c); res["contrasts"][key][g] = c
        if NOWIN in vals[cell] and MISTILL[0] in vals[cell]:
            c = mean_contrast({0: vals[cell][MISTILL[0]]}, {0: vals[cell][NOWIN]}); c["detected"] = detected(c)
            res["nowindow"][key] = {"mistill_s0_minus_nowindow_s0": c}
    p = res["contrasts"]["P1|delta"][PRIMARY]
    meaningful = bool(p.get("n_inputs") and p["mean"] >= thr["meaningful"]["min_mean"]
                      and (not thr["meaningful"].get("every_seed_pair_median_positive") or all(v > 0 for v in p["per_seed_pair_median"].values())))
    res["decision"] = {"primary": "P1|delta " + PRIMARY, "mean": p.get("mean"), "ci95": p.get("ci95"), "per_seed_pair_median": p.get("per_seed_pair_median"),
                       "detected": p["detected"], "meaningful": meaningful, "teacher_valid": valid,
                       "label": (("DETECTED and MEANINGFUL" if meaningful else "detected, not meaningful") if p["detected"] else "not detected") if valid else "no target (the teacher's decision does not depend on the evidence beyond the control)"}
    f3 = lambda c: f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    md = [f"# DT-007 Stage D1 — the gold-evidence deletion test, on own heads, {a.batch} (PLAN §6a; the frozen read)\n",
          "Teacher-forced on the teacher's own test250 traces. Δ = normalised margin drop when the code's gold evidence is deleted minus the drop for a matched control deletion; mediated = Δ − Δ with the arm's own P1 heads ablated.\n",
          f"**Validity:** teacher Δ at P1 = {f3(tl) if tl.get('n_inputs') else '—'} (n {tl.get('n_inputs', 0)}) → {'met' if valid else 'FAILS: no target'}\n",
          f"**Primary ({res['decision']['primary']}):** {f3(p) if p.get('n_inputs') else '—'}; per seed pair median {p.get('per_seed_pair_median')} → **{res['decision']['label']}** "
          f"(thresholds: mean ≥ {thr['meaningful']['min_mean']}, every seed pair positive)\n",
          f"Event status per arm: {status}\n", "| cell (kind|quantity) | arm levels: mean (n) |", "|---|---|"]
    for key, lv in res["levels"].items():
        md.append(f"| {key} | " + "; ".join(f"{arm.replace('Qwen3-4B__', '')} {v['mean']:+.4f} ({v['n_inputs']})" for arm, v in lv.items() if v.get("n_inputs")) + " |")
    md += ["", "| cell | contrast | n inputs | mean [95 %] | median | above / below | sign p | detected |", "|---|---|---|---|---|---|---|---|"]
    for key, cs in list(res["contrasts"].items()) + list(res["nowindow"].items()):
        for g, c in cs.items():
            if not c.get("n_inputs"):
                md.append(f"| {key} | {g} | — | {c.get('note', 'n/a')} | | | | — |"); continue
            md.append(f"| {key} | {g} | {c['n_inputs']} | {f3(c)} | {c['median']:+.4f} | {c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {'YES' if c['detected'] else 'no'} |")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
