#!/usr/bin/env python3
"""DT-005 gate 1 (the author's gates 2026-10-28: "report measurable coverage and raw margins"): the knock-in assay's coverage and its RAW
margins beside the normalised recovery that screen_causal_read.py reports, from one HD-assess dir's patch2.jsonl, per kind. Coverage:
inputs run, with an event of the kind, evaluable; events, with a donor, evaluable (all-heads - corrupt >= --min-range, the reader's rule).
Raw margins (scorer.margin: the target's logit minus the logsumexp over its competitors -- M1's margin; the knock-in's clean margins match
M1's trace-site margins to bf16 noise, 492 events checked on the base student 2026-10-28): clean, corrupt, all-heads, the range all -
corrupt, and the knock-in gain ki<set>@k - corrupt for the ranked set, random and bottom at every k the pass ran; per input the mean over
its evaluable events, the median over inputs and the bootstrap mean [95%] (10,000, seed 0); the paired ranked - random gain by input.
Writes <out>.json / <out>.md.
  python scripts/dt005/assay_margins.py --run-dir $A/DT-005/bigcodebench_tci_r1/HD-assess-b1 --out $A/DT-005/bigcodebench_tci_r1/MARGINS_b1
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float(x.mean()) if len(x) else float("nan"), float("nan"), float("nan")]
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def describe(v):
    return {"n_inputs": len(v), "median": float(np.median(v)) if len(v) else float("nan"), "mean_ci": boot(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--min-range", type=float, default=1.0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = sorted(d for d in Path(a.run_dir).iterdir() if (d / "pass2.done").exists())
    res, md = {"run_dir": a.run_dir, "min_range": a.min_range, "inputs_run": len(dirs), "kinds": {}}, []
    for kind in ("P2C", "P2"):
        cov = defaultdict(int); per_in = defaultdict(list); ks = set(); n_with = 0
        for d in dirs:
            recs = defaultdict(dict)
            for l in (d / "patch2.jsonl").read_text().splitlines():
                r = json.loads(l)
                if r["kind"] == kind:
                    recs[r["event"]][r["config"] + (f"@{r['k']}" if "k" in r else "")] = r.get("margin")
                    if "k" in r:
                        ks.add(r["k"])
            n_with += bool(recs)
            vals = defaultdict(list)
            for c in recs.values():
                cov["events"] += 1
                if "corr" not in c:
                    continue
                cov["with_donor"] += 1
                mc, mr, ma = c["clean"], c["corr"], c["all"]
                if ma - mr < a.min_range:
                    continue
                cov["evaluable"] += 1
                for name, v in (("clean", mc), ("corrupt", mr), ("all", ma), ("range", ma - mr)):
                    vals[name].append(v)
                for k in sorted(ks):
                    g = {s: c.get(f"ki_{s}@{k}") for s in ("global", "random", "bottom")}
                    for s, v in g.items():
                        if v is not None:
                            vals[f"gain_{s}@{k}"].append(v - mr)
                    if g["global"] is not None and g["random"] is not None:
                        vals[f"gain_global_minus_random@{k}"].append(g["global"] - g["random"])
                        cov[f"events_global_above_random@{k}"] += g["global"] > g["random"]
            for name, v in vals.items():
                per_in[name].append(float(np.mean(v)))
        row = {"inputs_with_kind": n_with, "inputs_evaluable": len(per_in["range"]), **cov,
               "frac_evaluable_of_events": cov["evaluable"] / max(cov["events"], 1), "ks": sorted(ks),
               "per_input": {name: describe(v) for name, v in per_in.items()}}
        res["kinds"][kind] = row
        f = lambda t: f"{t['median']:+.2f} · {t['mean_ci'][0]:+.2f} [{t['mean_ci'][1]:+.2f}, {t['mean_ci'][2]:+.2f}]"
        p = row["per_input"]
        md += [f"## {kind} — {Path(a.run_dir).name}\n",
               f"Coverage: inputs run {len(dirs)}, with a {kind} event {n_with}, evaluable {row['inputs_evaluable']}; events {cov['events']}, "
               f"with a donor {cov['with_donor']}, evaluable {cov['evaluable']} ({row['frac_evaluable_of_events']:.0%} of events).\n",
               "Raw margins, nats (per input the mean over its evaluable events; median · mean [95%] over inputs):\n",
               "| quantity | median · mean [95%] |", "|---|---|"]
        md += [f"| {name} | {f(p[name])} |" for name in ("clean", "corrupt", "all", "range") if name in p]
        for k in sorted(ks):
            md += [f"| knock-in gain @{k}: {lab} − corrupt | {f(p[f'gain_{s}@{k}'])} |" for s, lab in (("global", "ranked"), ("random", "random"), ("bottom", "bottom"))
                   if f"gain_{s}@{k}" in p]
            if f"gain_global_minus_random@{k}" in p:
                md.append(f"| knock-in @{k}: ranked − random (paired) | {f(p[f'gain_global_minus_random@{k}'])}; events ranked > random "
                          f"{cov[f'events_global_above_random@{k}']} / {cov['evaluable']} |")
        md.append("")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
