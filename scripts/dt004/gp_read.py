#!/usr/bin/env python3
"""DT-004 primary step 3, behaviour (memo B2 §1b §8): G_P,clean = MISTILL(pick) − CoT-KD paired correctness on the frozen `EF-MQ`, per pair
P = the share of the N = 4 sample-index-paired (original k, flipped k) generations with A on the original and B on the flip (read_ef.py
--task musique `paired_success`), per pair within each seed pair, averaged per pair over the three seed pairs, mean over pairs; 95 %
percentile bootstrap over base-question groups (10,000 draws, seed 0); criterion lower bound > 0. Beside it, per arm: B adoption on the
flip, D, irrelevant-edit and control stability (by control type when `--control-types` is given) and invalid rates. Every frozen pair must
be present in every arm (generation failures are already in the denominator).

  python scripts/dt004/gp_read.py --cases $B/ef_mq/cases.jsonl --read-ef behav.json --pairs mistill_s0:cotkd_s0,... --out gp.json --md gp.md
"""
import argparse, csv, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dt004_stats import group_boot, mean_over_pairs   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True); ap.add_argument("--read-ef", required=True, help="read_ef.py --task musique JSON with one --behav arm per checkpoint")
    ap.add_argument("--pairs", required=True); ap.add_argument("--control-types", default=""); ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    cases = [json.loads(l) for l in Path(a.cases).read_text().splitlines() if l.strip()]
    beh = json.loads(Path(a.read_ef).read_text())["behavioural"]
    grp = {c["case_id"]: c.get("group_id") or c["case_id"] for c in cases}
    ctype = {r["case_id"]: r["irrelevant_type"] for r in csv.DictReader(open(a.control_types))} if a.control_types else {}
    diffs, per_seed = [], []
    for pair in a.pairs.split(","):
        m, c = pair.split(":"); cm, cc = beh[m]["cases"], beh[c]["cases"]
        ids = sorted(cm)
        if sorted(cc) != ids:
            raise SystemExit(f"{m} / {c}: different case sets -- every frozen pair must be present in every arm")
        d = {i: float(cm[i]["paired_success"]) - float(cc[i]["paired_success"]) for i in ids}; diffs.append(d)
        per_seed.append({"mistill": m, "cotkd": c, "G_P": st.mean(d.values()), "P_mistill": st.mean(cm[i]["paired_success"] for i in ids),
                         "P_cotkd": st.mean(cc[i]["paired_success"] for i in ids)})
    per_case = mean_over_pairs(diffs)
    mean, lo, hi, n, ng = group_boot(per_case, grp)
    beside = {}
    for arm, v in beh.items():
        cs = v["cases"].values()
        row = {k: st.mean(x[k] for x in cs) for k in ("D", "follow_flipped", "expected_rate_irrelevant", "expected_rate_control",
                                                        "rate_invalid_original", "rate_invalid_flipped") if all(k in x for x in v["cases"].values())}
        if ctype:
            for t in sorted(set(ctype.values())):
                xs = [v["cases"][i]["expected_rate_irrelevant"] for i in v["cases"] if ctype.get(i) == t]
                if xs:
                    row[f"irrelevant_stability[{t}]"] = st.mean(xs)
        beside[arm] = row
    res = {"estimand": "G_P,clean = MISTILL(pick) - CoT-KD paired correctness on EF-MQ, per pair, mean over seed pairs", "n_pairs": n, "n_groups": ng,
           "n_seed_pairs": len(diffs), "mean": mean, "ci95": [lo, hi], "positive": bool(lo > 0), "per_seed": per_seed, "beside": beside,
           "bootstrap": {"unit": "base-question group", "draws": 10000, "seed": 0}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    txt = (f"# Behaviour (memo B2 §1b step 3)\n\nG_P,clean: **{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]** ({n} pairs, {ng} groups, {len(diffs)} seed pairs) → direction "
           f"**{'positive' if lo > 0 else ('negative' if hi < 0 else 'unresolved')}**.\n\n| seed pair | G_P | P MISTILL / CoT-KD |\n|---|---|---|\n"
           + "".join(f"| {p['mistill']} − {p['cotkd']} | {p['G_P']:+.4f} | {p['P_mistill']:.4f} / {p['P_cotkd']:.4f} |\n" for p in per_seed))
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)


if __name__ == "__main__":
    main()
