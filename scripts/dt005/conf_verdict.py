#!/usr/bin/env python3
"""DT-005 gate 2's reading (declared 2026-10-28 05:35, before any confirmation output; record §6.5): one task's characterization on the
fresh `conf` inputs under CHAR_LOCK.json is CONFIRMED if §1.5's four bands hold at k = 40 -- char_lock.verdict(), the rule gate 1 used:
the ranked - random interval above 0, both split halves positive, the ceiling median < 0.05, >= 50% of P2C events evaluable; NOT
CONFIRMED if the point estimate is <= 0; INCONCLUSIVE otherwise. Beside it, gating nothing: k = 8 / 40 / 100 (the sufficiency budget) with
medians over inputs, necessity, the full and evaluable denominators, the raw margins (MARGINS_conf.json), the read-back contrasts
(READBACK_conf_PAIRED.json), P2 for reference; native scores are added on AICR. The k = 8 / 40 rows of the all-k summary must equal the
gate-2 job's own CAUSAL_conf_P2C.json (the locked reader, the same records). Writes <task dir>/CONF_VERDICT.{json,md}.
  python scripts/dt005/conf_verdict.py --task-dir $A/DT-005/eurlex_to_r1
"""
import argparse, importlib.util, json
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("char_lock", Path(__file__).with_name("char_lock.py"))
cl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cl)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task-dir", required=True); a = ap.parse_args()
    T = Path(a.task_dir); load = lambda n: json.loads((T / n).read_text())
    c, job = load("CAUSAL_conf_P2C_allk.json"), load("CAUSAL_conf_P2C.json")
    same = all(c["summary"]["by_k"][k] == job["summary"]["by_k"][k] for k in job["summary"]["by_k"])
    v, checks, nums = cl.verdict(c)
    v = {"CALIBRATED": "CONFIRMED", "NOT CALIBRATED": "NOT CONFIRMED"}.get(v, v)
    res = {"task_dir": str(T), "verdict": v, "checks": checks, "allk_matches_job": same, **{k: x for k, x in nums.items() if k != "median_recovery_k40"},
           "mean_recovery_k40": nums["median_recovery_k40"], "by_k": {}, "P2": {}}
    md = [f"# Gate 2 — {T.name} on `conf`: **{v}**\n", f"Checks at k = 40: {checks}; the all-k summary reproduces the job's k = 8 / 40 rows: {same}\n",
          f"Coverage: inputs run {nums['inputs_run']}, evaluable {nums['inputs_evaluable']}; P2C events {nums['events']}, evaluable {nums['events_evaluable']}; "
          f"ceiling median {nums['ceiling_abs_median']}\n",
          "| Kind | k | Ranked: mean [95%] · median | Random · bottom (means) | Ranked − random: mean [95%] · median · inputs above | Split halves | Necessity ranked vs random (means) |",
          "|---|---|---|---|---|---|---|"]
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    for kind, cc in (("P2C", c), ("P2", load("CAUSAL_conf_P2_allk.json"))):
        pi = cc["per_input"]
        for k, row in cc["summary"]["by_k"].items():
            r, n = row["rec"], row["nec"]
            g = [p[f"rec_global@{k}"] for p in pi if f"rec_global@{k}" in p and f"rec_random@{k}" in p]
            d = [p[f"rec_global@{k}"] - p[f"rec_random@{k}"] for p in pi if f"rec_global@{k}" in p and f"rec_random@{k}" in p]
            out = {"n_inputs": r["n_inputs"], "ranked": r["global"], "ranked_median": float(np.median(g)) if g else None, "random": r["random"],
                   "bottom": r["bottom"], "ranked_minus_random": r["global_minus_random"], "ranked_minus_random_median": float(np.median(d)) if d else None,
                   "inputs_above": r["global_beats_random_inputs"], "split_halves": r["split_half_diff"], "necessity": n["global"], "necessity_random": n["random"]}
            (res["by_k"] if kind == "P2C" else res["P2"])[k] = out
            md.append(f"| {kind} | {k} | {f(r['global'])} · {out['ranked_median']:+.3f} | {r['random'][0]:+.3f} · {r['bottom'][0]:+.3f} | "
                      f"{f(r['global_minus_random'])} · {out['ranked_minus_random_median']:+.3f} · {r['global_beats_random_inputs']} / {r['n_inputs']} | "
                      f"{r['split_half_diff'][0]:+.3f} / {r['split_half_diff'][1]:+.3f} | {n['global'][0]:+.3f} vs {n['random'][0]:+.3f} |")
    for name in ("MARGINS_conf.json", "READBACK_conf_PAIRED.json"):
        if (T / name).exists():
            res[name.split(".")[0]] = load(name)
    if (T / "MARGINS_conf.md").exists():
        md += ["", (T / "MARGINS_conf.md").read_text()]
    if (T / "READBACK_conf_PAIRED.md").exists():
        md += ["", (T / "READBACK_conf_PAIRED.md").read_text()]
    (T / "CONF_VERDICT.json").write_text(json.dumps(res, indent=1)); (T / "CONF_VERDICT.md").write_text("\n".join(md) + "\n"); print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
