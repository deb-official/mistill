#!/usr/bin/env python3
"""DT-006 step 1b reader (PLAN/DT-006-SPLIT.md §4.1, pre-registered): the programming pilot's own-heads recovery at k = 8 from the
k8 pass (each checkpoint's CAUSAL-b1-k8_P2C.json, screen_causal_read.py over HD-assess-b1-k8), the pilot_compare.py contrasts at
k = 8 and k = 40 on seed-matched common support, and the replication check of the pass's k = 40 against the locked CAUSAL-b1_P2C.json
per input. Writes <out>.json / <out>.md. Margins only; no text.
  python scripts/dt006/pilot_k8_read.py --pilot $A/DT-005/pilot --out $A/DT-006/PILOT_K8
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = {"cotkd": "Qwen3-4B__vanilla_bcb__s{}", "mistill": "Qwen3-4B__mech_bcb_l0.01__s{}", "random": "Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s{}"}
SEEDS = (0, 1)
CONTRASTS = [("mistill_minus_random", "mistill", "random"), ("mistill_minus_cotkd", "mistill", "cotkd"), ("random_minus_cotkd", "random", "cotkd")]


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float(x.mean()) if len(x) else None, None, None]
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def per_input(path, q):
    c = json.loads(Path(path).read_text())
    return {p["input"]: p[q] for p in c["per_input"] if p.get(q) is not None}


def fmt(x, d=3):
    return "—" if x is None else f"{x:+.{d}f}" if isinstance(x, float) and d else str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True); ap.add_argument("--out", required=True); ap.add_argument("--kind", default="P2C")
    a = ap.parse_args()
    P = Path(a.pilot); K = a.kind
    runs = {arm: {s: pat.format(s) for s in SEEDS} for arm, pat in ARMS.items()}
    res = {"kind": K, "levels": {}, "contrasts": {}, "replication_k40": {}, "pass": None}
    # levels per checkpoint, k = 8 and 40, from the k8 pass
    levels = {}
    for name in ["base"] + [r for arm in runs.values() for r in arm.values()]:
        f = P / "eval" / name / f"CAUSAL-b1-k8_{K}.json"
        if not f.is_file():
            res["levels"][name] = {"missing": str(f)}; continue
        c = json.loads(f.read_text()); s = c["summary"]
        levels[name] = {k: per_input(f, f"rec_global@{k}") for k in (8, 40)}
        res["levels"][name] = {"inputs_evaluable": s.get("inputs_evaluable"), "events_evaluable": s.get("events_evaluable"),
                               "range_median": s.get("range_median"), "clean_margin_median": s.get("clean_margin_median"),
                               **{f"rec_global@{k}_median": float(np.median(list(levels[name][k].values()))) if levels[name][k] else None for k in (8, 40)},
                               "by_k": s.get("by_k")}
        # replication of the locked k = 40 per input (global set only; the random set is a fresh draw)
        lf = P / "eval" / name / f"CAUSAL-b1_{K}.json"
        if lf.is_file():
            locked = per_input(lf, "rec_global@40"); new = levels[name][40]
            common = sorted(set(locked) & set(new)); d = [new[i] - locked[i] for i in common]
            res["replication_k40"][name] = {"inputs_common": len(common), "inputs_locked": len(locked), "inputs_new": len(new),
                                            "max_abs_diff": float(np.max(np.abs(d))) if d else None, "median_abs_diff": float(np.median(np.abs(d))) if d else None,
                                            "median_locked": float(np.median([locked[i] for i in common])) if common else None,
                                            "median_new": float(np.median([new[i] for i in common])) if common else None}
    # contrasts on seed-matched common support (pilot_compare.py's rule: per input the mean over the seed pairs)
    for k in (8, 40):
        for label, A, B in CONTRASTS:
            per = defaultdict(list); per_seed = {}
            for s in SEEDS:
                ra, rb = runs[A][s], runs[B][s]
                if ra not in levels or rb not in levels:
                    continue
                va, vb = levels[ra][k], levels[rb][k]
                ds = {i: va[i] - vb[i] for i in set(va) & set(vb)}
                per_seed[f"s{s}"] = {"median": float(np.median(list(ds.values()))) if ds else None, "n": len(ds)}
                for i, d in ds.items():
                    per[i].append(d)
            d = [float(np.mean(v)) for v in per.values()]
            res["contrasts"][f"{label}@{k}"] = {"seed_averaged_median": float(np.median(d)) if d else None, "mean_ci": boot(d), "n": len(d),
                                                "inputs_above": int(sum(x > 0 for x in d)), "per_seed": per_seed}
    # the pre-registered primary: MISTILL − RandHeads at k = 8, median > 0 and both seed-pair medians > 0
    pr = res["contrasts"].get("mistill_minus_random@8")
    if pr and pr["seed_averaged_median"] is not None and len(pr["per_seed"]) == len(SEEDS):
        res["pass"] = bool(pr["seed_averaged_median"] > 0 and all(v["median"] is not None and v["median"] > 0 for v in pr["per_seed"].values()))
        res["primary"] = {"rule": "P2C own-heads rec_global@8, MISTILL - RandHeads, per input the mean over the two seed pairs on common support: median > 0 AND both seed-pair medians > 0",
                          "seed_averaged_median": pr["seed_averaged_median"], "per_seed": pr["per_seed"], "mean_ci": pr["mean_ci"], "pass": res["pass"]}
    # markdown
    L = [f"# DT-006 step 1b — the programming pilot at k = 8 ({K}, own heads)", ""]
    if res.get("primary"):
        p = res["primary"]
        pairs = ", ".join("%s %+.3f (n %d)" % (k, v["median"], v["n"]) for k, v in p["per_seed"].items())
        verdict = "HOLDS" if p["pass"] else "DOES NOT HOLD"
        L += [f"**Primary (pre-registered):** MISTILL − RandHeads at k = 8: seed-averaged median {p['seed_averaged_median']:+.3f} "
              f"(seed pairs {pairs}); mean {p['mean_ci'][0]:+.3f} [{p['mean_ci'][1]:+.3f}, {p['mean_ci'][2]:+.3f}] → **{verdict}**", ""]
    L += ["| checkpoint | inputs / events | rec@8 median | rec@40 median (k8 pass) | rec@40 median (locked) | max |Δ@40| vs locked | range | clean |", "|---|---|---|---|---|---|---|---|"]
    for name, v in res["levels"].items():
        if "missing" in v:
            L.append(f"| {name} | missing | | | | | | |"); continue
        r = res["replication_k40"].get(name, {})
        L.append(f"| {name} | {v['inputs_evaluable']} / {v['events_evaluable']} | {fmt(v['rec_global@8_median'])} | {fmt(v['rec_global@40_median'])} | "
                 f"{fmt(r.get('median_locked'))} | {fmt(r.get('max_abs_diff'), 4)} | {v['range_median']:.1f} | {v['clean_margin_median']:.1f} |")
    L += ["", "| contrast (seed-matched common support) | k | seed-averaged median | mean [95 %] | above / n | per seed |", "|---|---|---|---|---|---|"]
    for key, c in res["contrasts"].items():
        label, k = key.split("@"); m = c["mean_ci"]
        L.append(f"| {label} | {k} | {fmt(c['seed_averaged_median'])} | {fmt(m[0])} [{fmt(m[1])}, {fmt(m[2])}] | {c['inputs_above']} / {c['n']} | "
                 + ", ".join("%s %s" % (s, fmt(v["median"])) for s, v in c["per_seed"].items()) + " |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
