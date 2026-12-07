#!/usr/bin/env python3
"""DT-003 A1: score evidence-flip generations (vLLM behavioural arms or HF intervention arms; same layout
<arm dir>/<cond>/generations/<case>__s<k>.txt + gen_meta.jsonl). Memo A1 §1.3; PLAN §1.2.

Per answer v = +1 (A present, B absent), -1 (B present, A absent), 0 (both / neither / invalid; cap hit or an
unclosed reasoning block is invalid, scored 0 and counted). Per case: D = [mean v(original) - mean v(flipped)] / 2
(the sole primary behavioural endpoint), s = [follow(original) + follow(flipped)] / 2, both / neither / invalid rates
per condition, paired success over the sampling pairs, stability (agreement with the original at the same sample
index for the irrelevant and order controls), answer micro-F1 against the case's gold list. Case = unit; tests are
note-clustered by patient (`ef_common.clustered_summary`: bootstrap over clusters, sign test, Wilcoxon from
mistill.metrics). --pair a:b gives the per-case ΔD = D_a - D_b with its clustered interval. --power d1,d2,...
computes the cases needed for each δ in D at 80% power (two-sided 0.05) from the development variance: the SD of the
per-case paired ΔD for each --pair, else the SD of D per arm; --n-available gives the achievable δ.
Prints numbers only; writes one JSON.

  python scripts/rebuttal/ef_score.py --cases $A/smoke_dev3/cases.jsonl --inventory $D/data/mimic4/ef_smoke3_original/inventory.json \
      --arm teacher=$A/smoke_dev3/gen/teacher --arm mistill=$A/smoke_dev3/gen/Qwen3-4B__mech__s0 --arm cotkd=$A/smoke_dev3/gen/Qwen3-4B__vanilla_bf16__s0 \
      --pair mistill:cotkd --power 0.1,0.2,0.3 --out $A/smoke_dev3/score_behav.json
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from ef_common import (CONDS, arm_table, clustered_summary, detectable_delta, fmt, load_cases, sample_size,  # noqa: E402
                       score_arm)


def nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")


def summarize(table, cluster_of, conds):
    cases = list(table)
    D = {c: table[c]["D"] for c in cases}
    summ = {"n_cases": len(cases), "n_patients": len({cluster_of[c] for c in cases}),
            "D": clustered_summary(D, cluster_of), "D_case_mean": nanmean(D.values()),
            "D_case_sd": float(np.nanstd([v for v in D.values()], ddof=1)) if len(cases) > 1 else float("nan"),
            "s_mean": nanmean(table[c]["s"] for c in cases),
            "follow_original": nanmean(table[c]["follow_original"] for c in cases),
            "follow_flipped": nanmean(table[c]["follow_flipped"] for c in cases),
            "paired_success": nanmean(table[c]["paired_success"] for c in cases),
            "agree_irrelevant": nanmean(table[c].get("agree_irrelevant") for c in cases),
            "agree_order": nanmean(table[c].get("agree_order") for c in cases),
            "agree_control": nanmean(table[c].get("agree_control") for c in cases),
            "expected_rate_irrelevant": nanmean(table[c].get("expected_rate_irrelevant") for c in cases),
            "expected_rate_order": nanmean(table[c].get("expected_rate_order") for c in cases),
            "expected_rate_control": nanmean(table[c].get("expected_rate_control") for c in cases),
            "P": clustered_summary({c: table[c]["paired_success"] for c in cases}, cluster_of)}
    for cond in conds:
        for r in ("both", "neither", "invalid"):
            summ[f"rate_{r}_{cond}"] = nanmean(table[c].get(f"rate_{r}_{cond}") for c in cases)
        summ[f"f1_{cond}"] = nanmean(table[c].get(f"f1_{cond}") for c in cases)
        summ[f"mean_v_{cond}"] = nanmean(table[c].get(f"mean_v_{cond}") for c in cases)
        summ[f"n_answers_{cond}"] = int(sum(table[c].get(f"n_{cond}", 0) for c in cases))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--inventory", default="", help="inventory.json of a condition set (the valid code set); not used by a QA task")
    ap.add_argument("--task", default="icd", help="task registry entry (DT-004: musique -> the task's parser, alias A / B rule, official F1, group clustering)")
    ap.add_argument("--arm", action="append", default=[], help="name=<arm dir> (repeatable)")
    ap.add_argument("--pair", action="append", default=[], help="a:b -> per-case D_a - D_b (repeatable)")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--n-samples", type=int, default=0, help="0 = whatever gen_meta lists")
    ap.add_argument("--cap", type=int, default=16384)
    ap.add_argument("--ledger", default=""); ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--power", default="", help="comma-separated δ values in D")
    ap.add_argument("--n-available", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    conds = [c for c in args.conds.split(",") if c]
    cases = load_cases(args.cases, args.ledger or None, args.accepted_only)
    from ef_common import cluster_key
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from mistill.tasks import get_task
    task = get_task(args.task)
    cluster_of = {c["case_id"]: cluster_key(c) for c in cases}
    valid = {c for c, _ in json.loads(Path(args.inventory).read_text())} if args.inventory else task.valid_set("")
    arms = dict(a.split("=", 1) for a in args.arm)
    res = {"config": {"cases": args.cases, "n_cases": len(cases), "n_patients": len(set(cluster_of.values())), "conds": conds,
                      "cap": args.cap, "accepted_only": args.accepted_only, "arms": arms}, "arms": {}, "pairs": {}, "power": {}}
    tables = {}
    print(f"ef_score: {len(cases)} cases / {len(set(cluster_of.values()))} patients; conditions {conds}; arms {list(arms)}")
    for name, d in arms.items():
        scored = score_arm(d, cases, valid, conds, args.n_samples or None, args.cap, task=task)
        tab = arm_table(scored, cases)
        tables[name] = tab
        summ = summarize(tab, cluster_of, conds)
        absent = sum(scored[c][k]["absent"] for c in scored for k in scored[c])
        summ["absent_generations"] = int(absent)
        res["arms"][name] = {"summary": summ, "cases": tab, "per_sample": {c: {k: {kk: v for kk, v in scored[c][k].items()} for k in scored[c]} for c in scored}}
        D = summ["D"]
        print(f"  {name:<28} n {summ['n_cases']} cases / {summ['n_patients']} patients; D mean {fmt(summ['D_case_mean'])} "
              f"[{fmt(D['ci'][0])}, {fmt(D['ci'][1])}] median {fmt(D['median'])}; s {fmt(summ['s_mean'])}; follow orig {fmt(summ['follow_original'])} "
              f"flip {fmt(summ['follow_flipped'])}; paired success {fmt(summ['paired_success'])}; agree irr {fmt(summ['agree_irrelevant'])} "
              f"order {fmt(summ['agree_order'])}; absent {absent}")
        print("     rates " + "; ".join(f"{cond}: both {fmt(summ[f'rate_both_{cond}'])} neither {fmt(summ[f'rate_neither_{cond}'])} "
                                       f"invalid {fmt(summ[f'rate_invalid_{cond}'])} f1 {fmt(summ[f'f1_{cond}'])} (n {summ[f'n_answers_{cond}']})" for cond in conds))
        for cid, t in tab.items():
            print(f"     {cid}: D {fmt(t['D'])} s {fmt(t['s'])} v_orig {fmt(t['mean_v_original'])} v_flip {fmt(t['mean_v_flipped'])} "
                  + " ".join(f"v_{c} {fmt(t.get(f'mean_v_{c}'))}" for c in conds if c not in ('original', 'flipped')))
    for pr in args.pair:
        a, b = pr.split(":")
        if a not in tables or b not in tables:
            print(f"  pair {pr}: arm missing"); continue
        dD = {c: tables[a][c]["D"] - tables[b][c]["D"] for c in cases_ids(cases) if c in tables[a] and c in tables[b]
              and not math.isnan(tables[a][c]["D"]) and not math.isnan(tables[b][c]["D"])}
        ds = {c: tables[a][c]["s"] - tables[b][c]["s"] for c in dD}
        cs = clustered_summary(dD, cluster_of)
        res["pairs"][pr] = {"delta_D": cs, "delta_D_cases": dD, "delta_s": clustered_summary(ds, cluster_of),
                            "sd_delta_D": float(np.std(list(dD.values()), ddof=1)) if len(dD) > 1 else float("nan")}
        print(f"  pair {a} - {b}: ΔD mean {fmt(cs['mean'])} [{fmt(cs['ci'][0])}, {fmt(cs['ci'][1])}] over {cs['n_cases']} cases / "
              f"{cs['n_clusters']} patients; higher {cs['higher']} lower {cs['lower']}; sign p {cs['sign_p']:.2g}; Wilcoxon p {cs['wilcoxon_p']:.2g}; "
              f"SD(ΔD) {fmt(res['pairs'][pr]['sd_delta_D'])}")
    if args.power:
        deltas = [float(x) for x in args.power.split(",") if x]
        sources = {f"pair {p}": v["sd_delta_D"] for p, v in res["pairs"].items()}
        if not sources:
            sources = {f"arm {n}": res["arms"][n]["summary"]["D_case_sd"] for n in res["arms"]}
        for src, sd in sources.items():
            row = {"sd": sd, "n_for_delta": {str(d): sample_size(sd, d) for d in deltas}}
            if args.n_available:
                row["delta_at_n"] = {str(args.n_available): detectable_delta(sd, args.n_available)}
            res["power"][src] = row
            print(f"  power ({src}; SD {fmt(sd)}; 80% power, two-sided 0.05): " + ", ".join(f"δ {d} -> n {row['n_for_delta'][str(d)]}" for d in deltas)
                  + (f"; δ at n {args.n_available}: {fmt(row['delta_at_n'][str(args.n_available)])}" if args.n_available else ""))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {args.out}")
    return 0


def cases_ids(cases):
    return [c["case_id"] for c in cases]


if __name__ == "__main__":
    raise SystemExit(main())
