#!/usr/bin/env python
"""DT-003 A1 — the LOCKED behavioural comparisons from ef_score.py's per-case D (memo A1 §1b item 7): a pair GROUP is pooled per case
(the mean over its seed-matched pairs of D_a − D_b), then the case (= patient here, one case per patient) is the unit: percentile bootstrap
over cases (10,000, seed 0), exact two-sided sign test on the non-tied cases, the per-pair estimates beside, SD and the detectable δ at n
(80 % power, two-sided 0.05, normal approximation), and the pre-registered decision fields: interval above 0?, effect ≥ δ?. Control
sensitivities (memo §1b.1, 2026-10-18): the irrelevant / order agreement per arm over all cases and without --exclude-cases.
  python scripts/rebuttal/ef_pooled_pairs.py --score $A/efconf/score_behav.json --delta 0.10 \
    --group primary_bf16=mistill:cotkd,Qwen3-4B__mech__s1:Qwen3-4B__vanilla_bf16__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla_bf16__s2 \
    --group secondary_fp32=mistill_fp32:cotkd_fp32,Qwen3-4B__mech_fp32_l0.01__s1:Qwen3-4B__vanilla__s1,Qwen3-4B__mech_fp32_l0.01__s2:Qwen3-4B__vanilla__s2 \
    --exclude-cases efc_test_070_nodx__N18.3__N19 --out $A/efconf/pooled_pairs.json --md $A/efconf/pooled_pairs.md
"""
import argparse, json, math, statistics
import numpy as np

Z = 1.959964 + 0.841621   # two-sided 0.05 + 80 % power


def sign_p(h, l):
    n = h + l
    if n == 0:
        return 1.0
    k = min(h, l); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    m = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stats(vals, delta):
    x = np.asarray(vals, float); lo, hi = boot_ci(x)
    h = int((x > 0).sum()); l = int((x < 0).sum()); t = int((x == 0).sum())
    sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    out = {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "ci": [lo, hi], "higher": h, "lower": l, "ties": t,
           "sign_p": sign_p(h, l), "sd": sd, "detectable_delta_at_n": (sd * Z / math.sqrt(len(x))) if len(x) > 1 else None,
           "interval_above_0": lo > 0, "effect_ge_delta": float(x.mean()) >= delta, "p_lt_0.05": sign_p(h, l) < 0.05}
    try:
        from scipy.stats import wilcoxon
        nz = x[x != 0]; out["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
    except Exception:
        out["wilcoxon_p"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True); ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--group", action="append", default=[], help="label=a1:b1,a2:b2,...")
    ap.add_argument("--exclude-cases", default="", help="comma-separated case ids for the control sensitivity")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    S = json.load(open(a.score)); arms = S["arms"]
    cases = sorted(next(iter(arms.values()))["cases"])
    res = {"delta": a.delta, "n_cases": len(cases), "groups": {}, "arms": {}, "controls": {}}
    lines = [f"# pooled pairs — {len(cases)} cases (case = patient), δ = {a.delta}", ""]
    for g in a.group:
        label, spec = g.split("=", 1); pairs = [tuple(p.split(":")) for p in spec.split(",")]
        per_pair = {}; pooled = []
        for cid in cases:
            ds = [arms[x]["cases"][cid]["D"] - arms[y]["cases"][cid]["D"] for x, y in pairs]; pooled.append(float(np.mean(ds)))
        for x, y in pairs:
            per_pair[f"{x}:{y}"] = stats([arms[x]["cases"][c]["D"] - arms[y]["cases"][c]["D"] for c in cases], a.delta)
        st = stats(pooled, a.delta)
        arm_means = {x: float(np.mean([arms[x]["cases"][c]["D"] for c in cases])) for p in pairs for x in p}
        res["groups"][label] = {"pairs": [f"{x}:{y}" for x, y in pairs], "pooled": st, "per_pair": per_pair, "arm_mean_D": arm_means,
                                "group_mean_D": {"a": float(np.mean([arm_means[x] for x, _ in pairs])), "b": float(np.mean([arm_means[y] for _, y in pairs]))}}
        lines += [f"## {label}: pooled over {len(pairs)} seed-matched pairs",
                  f"ΔD pooled per case **{st['mean']:+.3f} [{st['ci'][0]:+.3f}, {st['ci'][1]:+.3f}]**, median {st['median']:+.3f}, higher / lower / ties {st['higher']} / {st['lower']} / {st['ties']}, "
                  f"exact sign p {st['sign_p']:.3f}" + (f", Wilcoxon p {st['wilcoxon_p']:.3f}" if st.get("wilcoxon_p") is not None else "") +
                  f"; SD {st['sd']:.3f} → detectable δ at n {st['n']}: {st['detectable_delta_at_n']:.3f}; interval above 0: {st['interval_above_0']}; effect ≥ δ: {st['effect_ge_delta']}",
                  f"group means D: a {res['groups'][label]['group_mean_D']['a']:+.3f}, b {res['groups'][label]['group_mean_D']['b']:+.3f}", "", "| pair | ΔD mean [95 %] | higher / lower / ties | sign p |", "|---|---|---|---|"]
        for k, v in per_pair.items():
            lines.append(f"| {k} | {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['higher']} / {v['lower']} / {v['ties']} | {v['sign_p']:.3f} |")
        lines.append("")
    excl = [c for c in a.exclude_cases.split(",") if c]
    # Two distinct control statistics (the user's closing review 2026-10-19): `agree_*` = agreement of the control condition's v with the ORIGINAL
    # condition's v at the same sample index (matching wrong answers and matching zeros count); `expected_rate_*` = the rate of the expected A-only
    # answer under the control. Both over all cases and without --exclude-cases (the position-55 control-word shortfall).
    lines += ["## controls (two statistics): agreement with the ORIGINAL v at the same sample index, and the expected A-only rate — all cases vs without " + (", ".join(excl) or "—"), "",
              "| arm | D | agree-with-original irr (all / excl.) | agree-with-original order (all / excl.) | expected A-only irr (all / excl.) | expected A-only order (all / excl.) |", "|---|---|---|---|---|---|"]
    for arm in sorted(arms):
        cs = arms[arm]["cases"]; keep = [c for c in cases if c not in excl]
        mean = lambda key, ids: float(np.mean([cs[c][key] for c in ids if cs[c].get(key) is not None]))
        res["arms"][arm] = {"D": mean("D", cases)}
        r = {"agree_irrelevant_all": mean("agree_irrelevant", cases), "agree_irrelevant_excl": mean("agree_irrelevant", keep),
             "agree_order_all": mean("agree_order", cases), "agree_order_excl": mean("agree_order", keep),
             "expected_irrelevant_all": mean("expected_rate_irrelevant", cases), "expected_irrelevant_excl": mean("expected_rate_irrelevant", keep),
             "expected_order_all": mean("expected_rate_order", cases), "expected_order_excl": mean("expected_rate_order", keep), "n_all": len(cases), "n_excl": len(keep)}
        res["controls"][arm] = r
        lines.append(f"| {arm} | {res['arms'][arm]['D']:+.3f} | {r['agree_irrelevant_all']:.3f} / {r['agree_irrelevant_excl']:.3f} | {r['agree_order_all']:.3f} / {r['agree_order_excl']:.3f} | {r['expected_irrelevant_all']:.3f} / {r['expected_irrelevant_excl']:.3f} | {r['expected_order_all']:.3f} / {r['expected_order_excl']:.3f} |")
    json.dump(res, open(a.out, "w"), indent=1)
    if a.md:
        open(a.md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
