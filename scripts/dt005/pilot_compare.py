#!/usr/bin/env python3
"""DT-005 programming pilot: THE comparison, frozen as one route before any pilot outcome (the author's decisions 2026-10-28, record §6.5;
pilot/PILOT_LOCK.md). Refuses to run unless pilot/THRESHOLDS.json exists (the author's "meaningful" / "acceptable", fixed before any
outcome is read) and the evaluation code still matches pilot/ARTIFACTS.lock.json.

Primary: MISTILL − CoT-KD own-heads P2C recovery at k = 40 on b1 (k = 29 the prespecified sensitivity). Per input the mean over its
evaluable events (each run's CAUSAL-b1_P2C.json, screen_causal_read.py); per input the average over the two seed pairs of the MISTILL −
CoT-KD difference; the median over inputs. The sign test (two-sided, exact; zeros dropped) is the primary test, the Wilcoxon
signed-rank supporting, the bootstrap mean [95%] a separate summary. Common support: inputs evaluable in both arms of both seed pairs;
each seed pair's paired comparison is also reported (on the common support and on its own). Random-head − CoT-KD and MISTILL −
random-head on their declared supports, with the three-arm intersection as a sensitivity. Resampling keeps arms and seed pairs together
(the unit is the input, carrying every run) and respects near-duplicate groups (split_v1 group_of: groups are resampled). Beside the
ratio: coverage, the raw knock-in gain in nats (ki_ranked@k − corrupt), P2 (descriptive; the objective supervises P2-phase events of
both kinds). Native: pass@1 on the 180 development tasks (b0 + b1 + b2, the sandbox's gold.passed) as paired per-task changes,
seed-averaged, with the cluster bootstrap; no non-inferiority claim; computed only when every expected task of every run has a
terminal sandbox outcome (Amendment 1, 2026-10-28). With two seeds every interval is conditional on these runs.

  python scripts/dt005/pilot_compare.py --pilot $A/DT-005/pilot --data $D/data/bigcodebench --repo . --out $A/DT-005/pilot/PILOT_RESULT
"""
import argparse, hashlib, json, sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mistill.metrics import wilcoxon_p  # noqa: E402

ARMS = {"cotkd": "Qwen3-4B__vanilla_bcb__s{}", "mistill": "Qwen3-4B__mech_bcb_l0.01__s{}", "random": "Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s{}"}
CONTRASTS = [("mistill", "cotkd"), ("random", "cotkd"), ("mistill", "random")]
SEEDS = (0, 1)


def sign_test(d):
    pos, neg = int(sum(x > 0 for x in d)), int(sum(x < 0 for x in d)); n = pos + neg
    p = float("nan") if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(max(pos, neg), n + 1)) / 2 ** n)
    return {"pos": pos, "neg": neg, "zero": len(d) - n, "p_two_sided": p}


def cluster_boot(d, groups, n=10000, seed=0):
    """Mean of d over inputs, resampling near-duplicate groups (each input carries all its runs)."""
    ids = sorted(d); gs = sorted({groups[i] for i in ids}); members = {g: [d[i] for i in ids if groups[i] == g] for g in gs}
    rng = np.random.default_rng(seed); means = []
    for _ in range(n):
        pick = rng.integers(0, len(gs), len(gs)); vals = [v for j in pick for v in members[gs[j]]]
        means.append(float(np.mean(vals)))
    return [float(np.mean(list(d.values()))), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summary(d, groups):
    v = list(d.values())
    return {"n": len(v), "median": float(np.median(v)) if v else None, "mean_ci": cluster_boot(d, groups) if v else None,
            "inputs_above": int(sum(x > 0 for x in v)), "sign": sign_test(v), "wilcoxon_p": wilcoxon_p(np.zeros(len(v)), np.array(v)) if v else None}


def contrast(vals, a, b, support, groups):
    ds = {s: {i: vals[a][s][i] - vals[b][s][i] for i in support} for s in SEEDS}
    d = {i: float(np.mean([ds[s][i] for s in SEEDS])) for i in support}
    own = {s: {i: vals[a][s][i] - vals[b][s][i] for i in set(vals[a][s]) & set(vals[b][s])} for s in SEEDS}
    return {"support": len(support), "seed_averaged": summary(d, groups), "per_seed_common": {s: summary(ds[s], groups) for s in SEEDS},
            "per_seed_own_support": {s: summary(own[s], groups) for s in SEEDS}}


def raw_gain(run_dir, kind, k, min_range=1.0):
    """Per input the mean over its evaluable events of ki_global@k − corrupt (nats), with the event coverage."""
    out, cov = {}, {"events": 0, "with_donor": 0, "evaluable": 0}
    for d in sorted(x for x in (run_dir / "HD-assess-b1").iterdir() if (x / "pass2.done").exists()):
        recs = {}
        for l in (d / "patch2.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["kind"] == kind and r.get("margin") is not None:
                recs.setdefault(r["event"], {})[r["config"] + (f"@{r['k']}" if "k" in r else "")] = r["margin"]
        g = []
        for c in recs.values():
            cov["events"] += 1
            if "corr" not in c:
                continue
            cov["with_donor"] += 1
            if c["all"] - c["corr"] < min_range:
                continue
            cov["evaluable"] += 1
            if f"ki_global@{k}" in c:
                g.append(c[f"ki_global@{k}"] - c["corr"])
        if g:
            out[d.name] = float(np.mean(g))
    return out, cov


def passed(run_dir, manifests):
    """Per task 1 / 0 from the sandbox's gold.passed, for TERMINAL outcomes only: a sandbox result merged into the task's record
    (gold.status and gold.passed; an invalid answer runs as an empty program, so it ends as a failure). Returns (per task, []) when
    every expected task has one, else (None, the pending ids): pending or missing scoring never counts as a failure. (Amendment 1,
    the author's review 2026-10-28: before, one scored task made the run count and every unscored task scored 0.)"""
    out, pending = {}, []
    for bt, man in manifests.items():
        for m in man:
            f = run_dir / f"GEN-{bt}" / "examples" / m["example_id"] / "record.json"
            g = (json.loads(f.read_text()).get("gold") or {}) if f.exists() else {}
            if "status" in g and "passed" in g:
                out[m["example_id"]] = int(bool(g["passed"]))
            else:
                pending.append(m["example_id"])
    return (None, pending) if pending else (out, [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True); ap.add_argument("--data", required=True); ap.add_argument("--repo", default=".")
    ap.add_argument("--out", required=True); ap.add_argument("--test-no-lock", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    P, Dd, repo = Path(a.pilot), Path(a.data), Path(a.repo)
    tf = P / "THRESHOLDS.json"
    if not tf.exists():
        print("no pilot/THRESHOLDS.json: the author fixes 'meaningful' and 'acceptable' before any outcome is read -- not comparing"); return 2
    T = json.loads(tf.read_text())
    code = {}
    if not a.test_no_lock:
        L = json.loads((P / "ARTIFACTS.lock.json").read_text())
        code = {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() == h for f, h in L["code_sha256"].items()}
        if not all(code.values()):
            print("evaluation / analysis code differs from ARTIFACTS.lock.json:", [f for f, ok in code.items() if not ok]); return 3
    man = {bt: [json.loads(l) for l in (Dd / "screen" / bt / "manifest.jsonl").read_text().splitlines() if l.strip()] for bt in ("b0", "b1", "b2")}
    group_of = json.loads((Dd / "split_v1" / "split.json").read_text())["group_of"]
    groups = {m["example_id"]: group_of[m["gold"]["task_id"]] for ms in man.values() for m in ms}
    runs = {arm: {s: pat.format(s) for s in SEEDS} for arm, pat in ARMS.items()}
    res = {"thresholds": T, "code_matches_lock": code, "runs": {}, "recovery": {}, "raw_gain_nats": {}, "native": {}}
    md = [f"# Programming pilot — the frozen comparison (thresholds fixed {T.get('fixed_at', '?')} by {T.get('fixed_by', '?')})\n"]
    for kind, k in (("P2C", 40), ("P2C", 29), ("P2", 40), ("P2", 29)):
        key = f"{kind}@{k}"; vals = {}
        for arm, by_s in runs.items():
            vals[arm] = {}
            for s, run in by_s.items():
                c = json.loads((P / "eval" / run / f"CAUSAL-b1_{kind}.json").read_text())
                vals[arm][s] = {p["input"]: p[f"rec_global@{k}"] for p in c["per_input"] if p.get(f"rec_global@{k}") is not None}
                if kind == "P2C" and k == 40:
                    res["runs"][run] = {"inputs_run": c["summary"]["inputs_run"], "inputs_evaluable": c["summary"]["inputs_evaluable"],
                                        "events": c["summary"]["events"], "events_evaluable": c["summary"]["events_evaluable"]}
        sup = lambda arms: sorted(set.intersection(*[set(vals[x][s]) for x in arms for s in SEEDS]))
        res["recovery"][key] = {f"{x}_minus_{y}": contrast(vals, x, y, sup((x, y)), groups) for x, y in CONTRASTS}
        tri = sup(tuple(ARMS))
        res["recovery"][key]["three_arm_intersection"] = {f"{x}_minus_{y}": contrast(vals, x, y, tri, groups) for x, y in CONTRASTS}
        if kind == "P2C":
            rg = {arm: {s: raw_gain(P / "eval" / run, kind, k)[0] for s, run in by_s.items()} for arm, by_s in runs.items()}
            supr = lambda arms: sorted(set.intersection(*[set(rg[x][s]) for x in arms for s in SEEDS]))
            res["raw_gain_nats"][key] = {f"{x}_minus_{y}": contrast(rg, x, y, supr((x, y)), groups) for x, y in CONTRASTS}
    pv, pend = {}, {}
    for arm, by_s in runs.items():
        pv[arm] = {}
        for s, run in by_s.items():
            pv[arm][s], left = passed(P / "eval" / run, man)
            if left:
                pend[run] = len(left)
    if not pend:
        tasks = sorted(groups)
        res["native"] = {"pass1": {run: float(np.mean([pv[arm][s][t] for t in tasks])) for arm, by_s in runs.items() for s, run in by_s.items()},
                         **{f"{x}_minus_{y}": contrast(pv, x, y, tasks, groups) for x, y in CONTRASTS}}
    else:
        res["native"] = {"available": False, "pending_tasks": pend,
                         "note": "every expected task needs a terminal sandbox outcome; the pass@1 gate is not computed"}
    p = res["recovery"]["P2C@40"]["mistill_minus_cotkd"]; r = res["recovery"]["P2C@40"]["mistill_minus_random"]
    M, A = T["meaningful"], T["acceptable"]
    seeds_pos = lambda c: all(c["per_seed_common"][s]["median"] > 0 for s in SEEDS)
    dec = {"primary_median": p["seed_averaged"]["median"], "primary_min": M["mistill_minus_cotkd_median_min"],
           "primary_met": p["seed_averaged"]["median"] >= M["mistill_minus_cotkd_median_min"] and (seeds_pos(p) or not M.get("both_seed_pairs_positive", True)),
           "vs_random_median": r["seed_averaged"]["median"], "vs_random_min": M["mistill_minus_random_median_min"],
           "vs_random_met": r["seed_averaged"]["median"] >= M["mistill_minus_random_median_min"] and (seeds_pos(r) or not M.get("both_seed_pairs_positive", True))}
    dec["meaningful"] = dec["primary_met"] and dec["vs_random_met"]
    if res["native"].get("mistill_minus_cotkd"):
        ch = res["native"]["mistill_minus_cotkd"]["seed_averaged"]["mean_ci"][0]
        dec.update({"pass1_change": ch, "pass1_min": A["pass1_change_min"], "acceptable": ch >= A["pass1_change_min"]})
    else:
        dec.update({"pass1_min": A["pass1_change_min"], "acceptable": None,
                    "acceptable_note": f"not computed: sandbox scoring incomplete (pending tasks per run: {json.dumps(pend)})"})
    res["decision"] = dec
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    md += ["| Readout | Contrast | Support | Seed-averaged median | Bootstrap mean [95%] | Inputs above | Sign test p (+ / −) | Wilcoxon p | Seed 0 median · seed 1 median (common support) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key, block in list(res["recovery"].items()) + [(f"raw gain (nats) {k}", v) for k, v in res["raw_gain_nats"].items()]:
        for cname, c in block.items():
            if cname == "three_arm_intersection":
                continue
            s = c["seed_averaged"]
            md.append(f"| {key} | {cname} | {c['support']} | {s['median']:+.3f} | {f(s['mean_ci'])} | {s['inputs_above']} / {s['n']} | "
                      f"{s['sign']['p_two_sided']:.3g} ({s['sign']['pos']} / {s['sign']['neg']}) | {s['wilcoxon_p']:.3g} | "
                      f"{c['per_seed_common'][0]['median']:+.3f} · {c['per_seed_common'][1]['median']:+.3f} |")
    md.append(f"\n**Decision under the author's thresholds:** {json.dumps(dec)}. Significance alone does not decide.")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
