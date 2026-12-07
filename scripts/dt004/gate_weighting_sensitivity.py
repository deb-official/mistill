#!/usr/bin/env python3
"""DT-004 Stage 8 reporting reconciliation (the author's assessment of 2026-10-26): the pinned reader's teacher-gate contrasts (E_P, E_P^rand)
are EQUAL-GROUP means (ef_common.clustered_summary: the mean of per-group means, bootstrap over groups) while its per-arm P levels are
EQUAL-PAIR means. This script reads the STORED read (gate_read/prefill.json) and the frozen cases, and writes both conventions side by side
from the same per-pair values: the recorded equal-group analysis (unchanged) and the equal-pair sensitivity (mean over pairs; 95 % percentile
bootstrap resampling groups, 10,000 draws, seed 0). No generation is re-read; nothing in the lock changes.

  python scripts/dt004/gate_weighting_sensitivity.py --read $B/gate_read/prefill.json --cases $B/ef_mq/cases.jsonl --out $B/gate_read/prefill_weighting.json --md ...
"""
import argparse, json, random, statistics as st
from pathlib import Path


def boot_pairs(vals, grp, draws=10000, seed=0):
    """equal-pair mean; interval from resampling GROUPS with replacement and averaging over the pairs they contain"""
    rng = random.Random(seed); gs = sorted(set(grp.values())); by = {g: [vals[q] for q in vals if grp[q] == g] for g in gs}
    ms = []
    for _ in range(draws):
        xs = [x for g in (rng.choice(gs) for _ in gs) for x in by[g]]; ms.append(sum(xs) / len(xs))
    ms.sort(); return st.mean(vals.values()), ms[int(0.025 * draws)], ms[int(0.975 * draws) - 1]


def boot_groups(vals, grp, draws=10000, seed=0):
    """equal-group mean (the pinned reader's convention): the mean of per-group means; bootstrap over groups"""
    rng = random.Random(seed); gs = sorted(set(grp.values())); gm = {g: st.mean(vals[q] for q in vals if grp[q] == g) for g in gs}
    ms = []
    for _ in range(draws):
        ms.append(st.mean(gm[rng.choice(gs)] for _ in gs))
    ms.sort(); return st.mean(gm.values()), ms[int(0.025 * draws)], ms[int(0.975 * draws) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--set", default="top40")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    j = json.loads(Path(a.read).read_text()); reg = next(iter(j["causal"].values()))
    arms = {k.split("/", 1)[1]: v for k, v in reg["arms"].items() if k.startswith(a.set + "/")}   # keys are "<set>/<kind>"
    grp = {c["case_id"]: c.get("group_id") or c["case_id"] for c in (json.loads(l) for l in Path(a.cases).read_text().splitlines() if l.strip())}
    dP = {k: v["delta_P_cases"] for k, v in arms.items()}
    cases = sorted(dP["target"]); grp = {q: grp[q] for q in cases}
    rand = sorted(k for k in dP if k.startswith("randheads"))
    EP = {q: dP["target"][q] - dP["sham"][q] for q in cases}                                   # P_sham - P_target per pair
    EPr = {q: dP["target"][q] - st.mean(dP[r][q] for r in rand) for q in cases}                 # mean P_random - P_target per pair
    P_clean = reg["clean"]["summary"]["paired_success"]
    out = {"n_pairs": len(cases), "n_groups": len(set(grp.values())), "contrasts": {}}
    sel = reg["selectivity"][a.set]
    rec = {"E_P (P_sham - P_target)": sel["E_P (target-sham on P)"], "E_P^rand (mean P_random - P_target)": sel["E_P^rand (target-randheads on P)"]}
    for name, v in (("E_P (P_sham - P_target)", EP), ("E_P^rand (mean P_random - P_target)", EPr)):
        r = rec[name]                                             # the pinned reader's recorded equal-group statistic, copied, not redrawn
        m_g2, _, _ = boot_groups(v, grp)                          # a check that the per-pair values reproduce the reader's equal-group mean
        assert abs(m_g2 - r["mean"]) < 1e-9, (name, m_g2, r["mean"])
        m_p, lo_p, hi_p = boot_pairs(v, grp)
        out["contrasts"][name] = {"equal_group_recorded": [r["mean"], r["ci"][0], r["ci"][1]], "equal_group_source": "gate_read/prefill.json selectivity (ef_common.clustered_summary; numpy bootstrap over groups, 10,000 draws, seed 0)",
                                  "equal_pair_sensitivity": [m_p, lo_p, hi_p], "equal_pair_method": "mean over the 16 pairs; percentile bootstrap resampling the 11 groups with replacement, pairs re-weighted by the draw (Python random, 10,000 draws, seed 0)",
                                  "pairs_moved_up": sum(1 for x in v.values() if x > 0), "pairs_moved_down": sum(1 for x in v.values() if x < 0)}
    # P levels per arm in both conventions (from delta_P per pair and the reader's equal-pair P_clean)
    pc_pair = reg["clean"]["summary"]["paired_success"]
    out["P_levels"] = {"clean": {"equal_pair": pc_pair}}
    for k in ("sham", "target", *rand):
        out["P_levels"][k] = {"equal_pair_reader": arms[k].get("P_int_mean")}
    Path(a.out).write_text(json.dumps(out, indent=1))
    if a.md:
        L = [f"# Teacher gate: weighting conventions ({out['n_pairs']} pairs / {out['n_groups']} groups; the same per-pair values)", "",
             "| contrast | **equal-group (the pinned reader's recorded statistic)** | equal-pair (sensitivity; groups resampled) | pairs up / down |", "|---|---|---|---|"]
        for name, c in out["contrasts"].items():
            g, p = c["equal_group_recorded"], c["equal_pair_sensitivity"]
            L.append(f"| {name} | {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] | {p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}] | {c['pairs_moved_up']} / {c['pairs_moved_down']} |")
        L += ["", "Equal-pair P levels (the reader's per-arm table): clean " + f"{pc_pair:.3f}" + "; " + "; ".join(f"{k} {arms[k].get('P_int_mean'):.3f}" for k in ("sham", "target", *rand)),
              "", "The recorded analysis is the equal-group one (the lock's group-aware reading); the equal-pair column is a labelled sensitivity. Neither weighting is chosen by its outcome."]
        Path(a.md).write_text("\n".join(L) + "\n")
    print(json.dumps(out["contrasts"], indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
