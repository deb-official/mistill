#!/usr/bin/env python3
"""DT-007 Stage F -- THE read (PLAN/DT-007-EXPLAIN.md §7b, pre-registered before any Stage F output). Numbers only.

Stage E's E-B2 computation (mdace_read.b2_result: the frozen cells, per_input_any, level, mean_contrast, detected) for ONE 7-8B student
of DT-006 Stage 1b / 1c, with that student's arms in place of Qwen3-4B's:
  PRIMARY   MISTILL(lambda*) - CoT-KD, pool `own` (each arm's in-domain MIMIC ranking), role `window`, L_gwin -- mean_contrast over the
            student's seed pairs (per input the seed-averaged difference on the common support; input bootstrap). Detected = interval above 0.
  VALIDITY  the teacher's locus pool, window, L_gwin, interval above 1 -- Stage E's own validity, recomputed from Stage E's stored teacher
            pass (--teacher-root; the same MDACE set and the same teacher traces every Stage F pass is forced on).
  POSITIVE  = the primary detected with validity met.
Secondaries (decide nothing): each seed pair on its own; the absolute share a_gwin; s_note; the own P1 and P2C roles; the `sup` and
`random` pools; each trained arm minus the UNTRAINED student, paired per input (seed-averaged and per seed); MISTILL - RandHeads where
the student has that arm.
The lock is checked first (exit 3), a mapping-mismatched input refuses the read (exit 4), a missing arm refuses it (exit 2), nothing is
overwritten. tests/test_dt007_f.py checks that the primary equals the frozen Stage E reader's on a tree both can read.

  python scripts/dt007/mdace_read_f.py --root $A/DT-007/F/B2 --teacher-root $A/DT-007/E/B2 --batch mdace --student Llama-3.1-8B-Instruct \
      --mistill 'Llama-3.1-8B-Instruct__mech_l0.03__s{}' --cotkd 'Llama-3.1-8B-Instruct__vanilla_bf16__s{}' --base base-Llama-3.1-8B-Instruct \
      --seeds 0 1 --lock $A/DT-007/F/LOCK_Llama-3.1-8B-Instruct.json --out $A/DT-007/F/F_RESULT_Llama-3.1-8B-Instruct
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "dt006"))
from codiesp_transfer_read import mean_contrast                                   # noqa: E402  (the §6 statistic, unchanged)
from evidence_heads_read import level, load                                       # noqa: E402
import evidence_heads_b2_read as B2R                                              # noqa: E402  (frozen B2 reader: cells, per_input_any, detected)
import lock as LK                                                                 # noqa: E402

RULE = "PLAN/DT-007-EXPLAIN.md §7b (Stage F, pre-registered 2026-11-11)"
TEACHER_CELL = ("teacher", "window", "L_gwin")


def mismatched(arms):
    m = {arm: [r["input"] for r in recs if r.get("skipped")] for arm, recs in arms.items()}
    return {k: v for k, v in m.items() if v}


def f_result(arms, teacher_recs, student, mistill, cotkd, base, seeds, randheads="", batch="mdace"):
    """arms: {arm name: [per-input records]} (the student's arms); teacher_recs: Stage E's teacher records. Templates take the seed."""
    cells = B2R.CELLS
    res = {"rule": RULE + "; the computation of Stage E's E-B2 (B2's rules, §4b)", "batch": batch, "student": student, "seeds": list(seeds),
           "arms": {"mistill": [mistill.format(s) for s in seeds], "cotkd": [cotkd.format(s) for s in seeds], "untrained": base,
                    "randheads": [randheads.format(s) for s in seeds] if randheads else []},
           "inputs": {arm: len(r) for arm, r in arms.items()}, "levels": {}, "contrasts": {}}
    vals = defaultdict(dict)
    for arm, recs in arms.items():
        for cell in cells:
            v = B2R.per_input_any(recs, *cell)
            if v:
                vals[cell][arm] = v; res["levels"].setdefault("|".join(cell), {})[arm] = level(v)
    tl = level(B2R.per_input_any(teacher_recs, *TEACHER_CELL))
    valid = bool(tl.get("n_inputs") and tl["ci95"][0] > 1.0)
    res["validity"] = {"teacher_window_L_gwin": tl, "teacher_points_at_gold": valid}

    def contrast(A, B):
        c = mean_contrast(A, B) if set(A) & set(B) else {"n_inputs": 0, "note": "no complete seed pair"}
        c["detected"] = B2R.detected(c)
        return c

    for cell in cells:
        key = "|".join(cell); out = res["contrasts"][key] = {}; v = vals[cell]
        M = {s: v[mistill.format(s)] for s in seeds if mistill.format(s) in v}
        C = {s: v[cotkd.format(s)] for s in seeds if cotkd.format(s) in v}
        U = {s: v[base] for s in seeds} if base in v else {}
        out["mistill_minus_cotkd"] = contrast(M, C)
        for s in seeds:
            out[f"mistill_minus_cotkd_s{s}"] = contrast({s: M[s]} if s in M else {}, {s: C[s]} if s in C else {})
        out["mistill_minus_untrained"] = contrast(M, U)
        out["cotkd_minus_untrained"] = contrast(C, U)
        for s in seeds:
            out[f"mistill_minus_untrained_s{s}"] = contrast({s: M[s]} if s in M else {}, {s: U[s]} if s in U else {})
            out[f"cotkd_minus_untrained_s{s}"] = contrast({s: C[s]} if s in C else {}, {s: U[s]} if s in U else {})
        if randheads:
            R = {s: v[randheads.format(s)] for s in seeds if randheads.format(s) in v}
            out["mistill_minus_randheads"] = contrast(M, R)
    p = res["contrasts"]["|".join(B2R.PRIMARY_CELL)]["mistill_minus_cotkd"]
    res["decision"] = {"primary": "|".join(B2R.PRIMARY_CELL) + " mistill_minus_cotkd", "mean": p.get("mean"), "ci95": p.get("ci95"), "median": p.get("median"),
                       "per_seed_pair_median": p.get("per_seed_pair_median"), "sign": p.get("sign"), "n_inputs": p.get("n_inputs"),
                       "detected": p["detected"], "teacher_valid": valid, "positive": bool(p["detected"] and valid),
                       "label": ("POSITIVE (primary detected)" if p["detected"] else "not detected") if valid else "no target (teacher validity failed)"}
    return res


def to_md(res):
    d = res["decision"]; st = res["student"]
    f = lambda c: (f"{c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]" if c.get("n_inputs") else "—")
    md = [f"# DT-007 Stage F — the evidence-attention read at 8B: {st} on {res['batch']} (teacher-forced, own heads)", "", f"Rule: {res['rule']}.", "",
          f"**DECISION: {d['label']}** — primary {d['primary']}: " + (f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}], median {d['median']:+.3f}, "
          f"{d['sign']['pos']} / {d['sign']['neg']} inputs above / below, {d['n_inputs']} inputs, seed pairs {res['seeds']}" if d.get("n_inputs") else "no inputs") + ".",
          f"Validity (the teacher's locus pool, window L_gwin, Stage E's pass): {res['validity']['teacher_window_L_gwin'].get('mean', float('nan')):.2f} "
          f"{[round(x, 2) for x in res['validity']['teacher_window_L_gwin'].get('ci95', [])]}, interval above 1: {res['validity']['teacher_points_at_gold']}.", "",
          "| cell | arm levels: mean (n) |", "|---|---|"]
    for key, lv in res["levels"].items():
        md.append(f"| {key} | " + "; ".join(f"{arm.replace(st + '__', '').replace('base-' + st, 'untrained')} {v['mean']:.3f} ({v['n_inputs']})" for arm, v in lv.items() if v.get("n_inputs")) + " |")
    md += ["", "| cell | contrast | n inputs | mean [95 %] | median | above / below | sign p | detected |", "|---|---|---|---|---|---|---|---|"]
    for key, cs in res["contrasts"].items():
        for g, c in cs.items():
            if not c.get("n_inputs"):
                md.append(f"| {key} | {g} | 0 | — | — | — | — | — |"); continue
            md.append(f"| {key} | {g} | {c['n_inputs']} | {f(c)} | {c['median']:+.3f} | {c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.2g} | {c['detected']} |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--teacher-root", required=True); ap.add_argument("--batch", default="mdace")
    ap.add_argument("--student", required=True); ap.add_argument("--mistill", required=True); ap.add_argument("--cotkd", required=True)
    ap.add_argument("--base", required=True); ap.add_argument("--randheads", default=""); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--lock", required=True); ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out + ".json").exists() or Path(a.out + ".md").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    bad = LK.check(a.lock, a.repo)
    if bad:
        print(f"LOCK MISMATCH: {bad}"); return 3
    want = [t.format(s) for t in (a.mistill, a.cotkd) + ((a.randheads,) if a.randheads else ()) for s in a.seeds] + [a.base]
    allarms = load(a.root, a.batch); arms = {k: allarms[k] for k in want if k in allarms}
    miss = [k for k in want if k not in arms]
    if miss:
        print(f"INCOMPLETE (no DONE): {miss} -- not reading"); return 2
    teacher = load(a.teacher_root, a.batch).get("teacher")
    if not teacher:
        print(f"no teacher pass under {a.teacher_root} -- not reading"); return 2
    mism = mismatched({**arms, "teacher": teacher})
    if mism:
        print(f"MAPPING MISMATCH (refused): {mism}"); return 4
    res = f_result(arms, teacher, a.student, a.mistill, a.cotkd, a.base, a.seeds, a.randheads, a.batch)
    res["lock"] = a.lock; res["root"] = a.root; res["teacher_root"] = a.teacher_root
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text(to_md(res))
    d = res["decision"]; print(f"{a.student}: {d['label']}; primary mean {d['mean']} ci95 {d['ci95']} n {d['n_inputs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
