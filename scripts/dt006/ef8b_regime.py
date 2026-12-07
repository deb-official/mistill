#!/usr/bin/env python3
"""DT-006 step 3 Stage 1 -- THE regime check before the 8B A1 primary (PLAN/DT-006-EVIDENCE.md §3 item 4 (iii); operationalised in §5
on 2026-10-30, before any 8B evidence-flip output existed). Rates and intervals only; no case text.

The bar (Stage 0's, §2): the 8B MISTILL arm follows the flip -- Pr(v_flipped = -1), B-only under the flip -- at >= 0.25 with its
patient-clustered 95 % interval above 0.17. "The arm" = its two seeds pooled per case (the mean of the seeds' per-case rates, as the
primary pools its seed pairs per case), then ef_common.clustered_summary (bootstrap over patients, 10,000, seed 0: the computation behind
Stage 0's intervals; run on efconf_base it gives base-8B 0.114 [0.061, 0.174] and base-4B 0.030 [0.000, 0.091]). Each seed alone and every
other --group are printed beside it, descriptive. PASS -> the primary tests the link (outcome A or B); FAIL -> the regime is not off the
floor and the primary is read as a second scoped non-detection (outcome C). Reads the locked reader's per-case tables (read_ef.json).
  python scripts/dt006/ef8b_regime.py --read $A/efconf8B/read_ef.json --cases $A/efconf8B/cases.jsonl \
      --ledger $A/efconf8B/approval_ledger.csv --group mistill_8B=Qwen3-8B__mech_l0.1__s0,Qwen3-8B__mech_l0.1__s1 \
      --regime-group mistill_8B --out $A/efconf8B/regime.json --md $A/efconf8B/regime.md
"""
import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "rebuttal"))
from ef_common import cluster_key, clustered_summary, fmt, load_cases   # noqa: E402

BAR, FLOOR = 0.25, 0.17          # §2: the midpoint of the student ceiling and the teacher, rounded down; the highest 4B student arm
KEYS = ("follow_flipped", "follow_original")


def nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def summ(values_by_case, cluster_of):
    s = clustered_summary(values_by_case, cluster_of)
    return {"mean": s["mean"], "ci": s["ci"], "n_cases": s["n_cases"], "n_clusters": s["n_clusters"]}


def passes(s):
    return bool(s["mean"] >= BAR and s["ci"][0] > FLOOR)


def ci(s):
    return f"{fmt(s['mean'])} [{fmt(s['ci'][0])}, {fmt(s['ci'][1])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", required=True, help="read_ef.json of the tag (the locked reader's per-case tables)")
    ap.add_argument("--cases", required=True); ap.add_argument("--ledger", required=True)
    ap.add_argument("--group", action="append", default=[], help="label=arm1,arm2,... (the arms pooled per case)")
    ap.add_argument("--regime-group", default="", help="the group the bar applies to")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    behav = json.loads(Path(a.read).read_text())["behavioural"]
    cases = load_cases(a.cases, a.ledger, accepted_only=True)
    cl = {c["case_id"]: cluster_key(c) for c in cases}
    groups = [(g.split("=", 1)[0], [x for x in g.split("=", 1)[1].split(",") if x]) for g in a.group]
    if a.regime_group and a.regime_group not in dict(groups):
        sys.exit(f"REFUSE: the regime group {a.regime_group} is not among the groups")
    for _, arms in groups:
        for arm in arms:
            if arm not in behav:
                sys.exit(f"REFUSE: arm {arm} is not in {a.read}")
            if set(behav[arm]["cases"]) != set(cl):
                sys.exit(f"REFUSE: {arm}'s cases differ from the ledger's accepted cases ({len(behav[arm]['cases'])} vs {len(cl)})")
    res = {"bar": BAR, "floor": FLOOR, "n_cases": len(cl), "n_patients": len(set(cl.values())), "groups": {}, "regime": None}
    md = [f"# 8B regime check -- {len(cl)} cases / {len(set(cl.values()))} patients; bar: follows the flip >= {BAR} with the "
          f"patient-clustered 95 % interval above {FLOOR}", "",
          "| group / arm | follows flip [95 %] | follows original [95 %] | bar met |", "|---|---|---|---|"]
    for label, arms in groups:
        g = {"arms": arms, "per_arm": {a_: {} for a_ in arms}}
        for key in KEYS:
            g[key] = summ({c: nanmean([behav[x]["cases"][c].get(key) for x in arms]) for c in cl}, cl)
            for x in arms:
                g["per_arm"][x][key] = summ({c: behav[x]["cases"][c].get(key) for c in cl}, cl)
        res["groups"][label] = g
        md.append(f"| **{label}** (pooled per case over {len(arms)}) | {ci(g['follow_flipped'])} | {ci(g['follow_original'])} | "
                  f"{'yes' if passes(g['follow_flipped']) else 'no'} |")
        for x in arms:
            px = g["per_arm"][x]
            md.append(f"| &nbsp; {x} | {ci(px['follow_flipped'])} | {ci(px['follow_original'])} | {'yes' if passes(px['follow_flipped']) else 'no'} |")
    if a.regime_group:
        g = res["groups"][a.regime_group]; ok = passes(g["follow_flipped"])
        res["regime"] = {"group": a.regime_group, "follow_flipped": g["follow_flipped"], "pass": ok,
                         "per_arm_pass": {x: passes(v["follow_flipped"]) for x, v in g["per_arm"].items()},
                         "reading": ("off the floor: the primary tests the mechanism -> behaviour link (outcome A or B)" if ok else
                                     "not off the floor: the primary is read as a second scoped non-detection (outcome C)")}
        md += ["", f"**Regime check ({a.regime_group}): {'PASS' if ok else 'FAIL'}** -- follows the flip {ci(g['follow_flipped'])} against "
                   f">= {BAR} with the interval above {FLOOR}; {res['regime']['reading']}."]
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.md:
        Path(a.md).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
