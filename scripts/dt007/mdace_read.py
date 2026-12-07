#!/usr/bin/env python3
"""DT-007 Stage E -- THE read (PLAN/DT-007-EXPLAIN.md §7 item 8, pre-registered 2026-11-01 18:56 EST before any Stage E output). Numbers only.

The frozen readers' functions and rules on the two MDACE trees; only the labels and the secondary `own_cx` cells are new:
  E-B2 (--b2-root): evidence_heads_b2_read's cells (per_input_any over evidence_heads_read), its PRIMARY (bf16 MISTILL - bf16 CoT-KD, own,
        window, L_gwin; `own` = the in-domain MIMIC ranking here), its VALIDITY (the teacher's locus pool, window, L_gwin, interval
        above 1) and POSITIVE = detected with validity met; secondary own_cx (B2's CodiEsp-ranked heads) window L_gwin / a_gwin.
  E-D1 (--d1-root): evidence_delete_read's cells and event_values, its PRIMARY (Delta at P1), the author's THRESHOLDS file, its VALIDITY
        (the teacher's Delta at P1, interval above 0).
The decision lines below are copies of the frozen readers' main(); tests/test_dt007_e.py checks that every number they share equals the
frozen readers' own output on synthetic trees. The lock is checked first (exit 3), a mapping-mismatched input in either tree refuses
the read (exit 4), nothing is overwritten.

  python scripts/dt007/mdace_read.py --b2-root $A/DT-007/E/B2 --d1-root $A/DT-007/E/D1 --batch mdace --lock $A/DT-007/E/LOCK.json \
      --thresholds $A/DT-007/E/D1/THRESHOLDS.json --out $A/DT-007/E/E_RESULT_mdace
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import GROUPS, PRIMARY, SEEDS, mean_contrast           # noqa: E402
from xtask_read import unpaired_contrast                                          # noqa: E402
from evidence_heads_read import MISTILL, NOWIN, level, load                       # noqa: E402
import evidence_heads_b2_read as B2R                                              # noqa: E402  (frozen B2 reader: cells, per_input_any, detected)
import evidence_delete_read as D1R                                                # noqa: E402  (frozen D1 reader: cells, per_input, event_values)
import lock as LK                                                                 # noqa: E402

RULE = "PLAN/DT-007-EXPLAIN.md §7 item 8 (pre-registered 2026-11-01 18:56 EST)"
B2_EXTRA = [("own_cx", "window", "L_gwin"), ("own_cx", "window", "a_gwin")]


def mismatched(arms):
    m = {arm: [r["input"] for r in recs if r.get("skipped")] for arm, recs in arms.items()}
    return {k: v for k, v in m.items() if v}


def b2_result(arms, batch):
    """evidence_heads_b2_read.main's computation (its lines, + the own_cx cells as secondaries)."""
    cells = B2R.CELLS + B2_EXTRA
    res = {"rule": RULE + "; E-B2 = B2's rules (§4b)", "batch": batch, "arms_read": sorted(arms),
           "inputs": {arm: len(r) for arm, r in arms.items()}, "levels": {}, "contrasts": {}, "nowindow": {}}
    vals = defaultdict(dict)
    for arm, recs in arms.items():
        for cell in cells + B2R.TEACHER:
            v = B2R.per_input_any(recs, *cell)
            if v:
                vals[cell][arm] = v; res["levels"].setdefault("|".join(cell), {})[arm] = level(v)
    tl = level(vals.get(("teacher", "window", "L_gwin"), {}).get("teacher", {}))
    valid = bool(tl.get("n_inputs") and tl["ci95"][0] > 1.0)
    res["validity"] = {"teacher_window_L_gwin": tl, "teacher_points_at_gold": valid}
    for cell in cells:
        key = "|".join(cell); res["contrasts"][key] = {}
        for g, (pa, pb) in GROUPS.items():
            A = {s: vals[cell][pa.format(s)] for s in SEEDS if pa.format(s) in vals[cell]}
            B = {s: vals[cell][pb.format(s)] for s in SEEDS if pb.format(s) in vals[cell]}
            c = mean_contrast(A, B) if set(A) & set(B) else {"n_inputs": 0, "note": "no complete seed pair"}
            c["detected"] = B2R.detected(c); res["contrasts"][key][g] = c
        if NOWIN in vals[cell] and MISTILL[0] in vals[cell]:
            c = mean_contrast({0: vals[cell][MISTILL[0]]}, {0: vals[cell][NOWIN]}); c["detected"] = B2R.detected(c)
            u = unpaired_contrast(MISTILL, [NOWIN], vals[cell]); u["detected"] = B2R.detected(u)
            res["nowindow"][key] = {"mistill_s0_minus_nowindow_s0": c, "mistill_3seeds_minus_nowindow": u}
    p = res["contrasts"]["|".join(B2R.PRIMARY_CELL)][PRIMARY]
    res["decision"] = {"primary": "|".join(B2R.PRIMARY_CELL) + " " + PRIMARY, "mean": p.get("mean"), "ci95": p.get("ci95"), "median": p.get("median"),
                       "detected": p["detected"], "teacher_valid": valid, "positive": bool(p["detected"] and valid),
                       "label": ("POSITIVE (primary detected)" if p["detected"] else "not detected") if valid else "no target (teacher validity failed)"}
    return res


def d1_result(arms, batch, thr):
    """evidence_delete_read.main's computation (its lines)."""
    status = {arm: dict(sorted({s: sum(1 for r in recs for e in r.get("events", []) if e.get("status") == s) for s in
                                {e.get("status") for r in recs for e in r.get("events", [])}}.items())) for arm, recs in arms.items()}
    res = {"rule": RULE + "; E-D1 = D1's rules (§6a, Amendment D1-2)", "thresholds": thr, "batch": batch, "arms_read": sorted(arms),
           "event_status": status, "levels": {}, "contrasts": {}, "nowindow": {}}
    vals = defaultdict(dict)
    for arm, recs in arms.items():
        for cell in D1R.CELLS:
            v = D1R.per_input(recs, *cell)
            if v:
                vals[cell][arm] = v; res["levels"].setdefault("|".join(cell), {})[arm] = level(v)
    tl = level(vals.get(("P1", "delta"), {}).get("teacher", {}))
    valid = bool(tl.get("n_inputs") and tl["ci95"][0] > 0)
    res["validity"] = {"teacher_P1_delta": tl, "teacher_decision_depends_on_evidence": valid}
    for cell in D1R.CELLS:
        key = "|".join(cell); res["contrasts"][key] = {}
        for g, (pa, pb) in GROUPS.items():
            A = {s: vals[cell][pa.format(s)] for s in SEEDS if pa.format(s) in vals[cell]}
            B = {s: vals[cell][pb.format(s)] for s in SEEDS if pb.format(s) in vals[cell]}
            c = mean_contrast(A, B) if set(A) & set(B) else {"n_inputs": 0, "note": "no complete seed pair"}
            c["detected"] = D1R.detected(c); res["contrasts"][key][g] = c
        if NOWIN in vals[cell] and MISTILL[0] in vals[cell]:
            c = mean_contrast({0: vals[cell][MISTILL[0]]}, {0: vals[cell][NOWIN]}); c["detected"] = D1R.detected(c)
            res["nowindow"][key] = {"mistill_s0_minus_nowindow_s0": c}
    p = res["contrasts"]["P1|delta"][PRIMARY]
    meaningful = bool(p.get("n_inputs") and p["mean"] >= thr["meaningful"]["min_mean"]
                      and (not thr["meaningful"].get("every_seed_pair_median_positive") or all(v > 0 for v in p["per_seed_pair_median"].values())))
    res["decision"] = {"primary": "P1|delta " + PRIMARY, "mean": p.get("mean"), "ci95": p.get("ci95"), "per_seed_pair_median": p.get("per_seed_pair_median"),
                       "detected": p["detected"], "meaningful": meaningful, "teacher_valid": valid,
                       "label": (("DETECTED and MEANINGFUL" if meaningful else "detected, not meaningful") if p["detected"] else "not detected") if valid else "no target (the teacher's decision does not depend on the evidence beyond the control)"}
    return res


def _md_tables(res, fmt):
    md = ["| cell | arm levels: mean (n) |", "|---|---|"]
    for key, lv in res["levels"].items():
        md.append(f"| {key} | " + "; ".join(f"{arm.replace('Qwen3-4B__', '')} {v['mean']:{fmt}} ({v['n_inputs']})" for arm, v in lv.items() if v.get("n_inputs")) + " |")
    md += ["", "| cell | contrast | n inputs | mean [95 %] | median | above / below | sign p | detected |", "|---|---|---|---|---|---|---|---|"]
    for key, cs in list(res["contrasts"].items()) + list(res["nowindow"].items()):
        for g, c in cs.items():
            if not c.get("n_inputs"):
                md.append(f"| {key} | {g} | — | {c.get('note', 'n/a')} | | | | — |"); continue
            md.append(f"| {key} | {g} | {c['n_inputs']} | {c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['median']:+.4f} | "
                      f"{c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {'YES' if c['detected'] else 'no'} |")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2-root", required=True); ap.add_argument("--d1-root", required=True); ap.add_argument("--batch", default="mdace")
    ap.add_argument("--lock", required=True); ap.add_argument("--thresholds", required=True); ap.add_argument("--repo", default=str(HERE.parents[2]))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists() or Path(a.out + ".md").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    bad = LK.check(a.lock, a.repo)
    if bad:
        print(f"LOCK MISMATCH: {bad}"); return 3
    thr = json.loads(Path(a.thresholds).read_text())
    arms_b2, arms_d1 = load(a.b2_root, a.batch), load(a.d1_root, a.batch)
    mism = {"E-B2": mismatched(arms_b2), "E-D1": mismatched(arms_d1)}
    if mism["E-B2"] or mism["E-D1"]:
        print(f"MAPPING MISMATCH in the batch (refused): {mism}"); return 4
    b2, d1 = b2_result(arms_b2, a.batch), d1_result(arms_d1, a.batch, thr)
    res = {"rule": RULE, "batch": a.batch, "decision": {"E-B2": b2["decision"], "E-D1": d1["decision"]}, "b2": b2, "d1": d1}
    f3 = lambda c: f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]" if c.get("n_inputs") else "—"
    tb, td = b2["validity"]["teacher_window_L_gwin"], d1["validity"]["teacher_P1_delta"]
    pb, pd = b2["contrasts"]["|".join(B2R.PRIMARY_CELL)][PRIMARY], d1["contrasts"]["P1|delta"][PRIMARY]
    md = [f"# DT-007 Stage E — MDACE, in domain ({a.batch}; PLAN §7; the frozen readers' rules)\n",
          "MIMIC-III discharge summaries in the students' training format (PHI → ___, the training dx cut, the RT-003 shortlist), coder-annotated "
          "ICD-10-CM evidence (MDACE); teacher-forced on the teacher's own MDACE traces; own heads = each arm's in-domain MIMIC ranking.\n",
          "## E-B2 — own heads on the gold evidence\n",
          f"**Validity:** teacher locus pool, window, L_gwin = {f3(tb)} (n {tb.get('n_inputs', 0)}) → {'met' if b2['decision']['teacher_valid'] else 'FAILS: no target'}\n",
          f"**Primary ({b2['decision']['primary']}):** {f3(pb)} (median {pb.get('median', float('nan')):+.4f}"
          f"{', ' + str(pb['sign']['pos']) + ' / ' + str(pb['sign']['neg']) if pb.get('sign') else ''}) → **{b2['decision']['label']}**\n"]
    md += _md_tables(b2, ".4f")
    md += ["", "## E-D1 — the gold-evidence deletion test\n",
           f"**Validity:** teacher Δ at P1 = {f3(td)} (n {td.get('n_inputs', 0)}) → {'met' if d1['decision']['teacher_valid'] else 'FAILS: no target'}\n",
           f"**Primary ({d1['decision']['primary']}):** {f3(pd)}; per seed pair median {pd.get('per_seed_pair_median')} → **{d1['decision']['label']}** "
           f"(thresholds: mean ≥ {thr['meaningful']['min_mean']}, every seed pair positive)\n", f"Event status per arm: {d1['event_status']}\n"]
    md += _md_tables(d1, "+.4f")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
