"""DT-005 screen, Stage C reader: the teacher assay on a DISJOINT assessment batch (knockin_bins.py --no-attr with the head sets
ranked on the Stage-B batch). Per event (kind P2C, and P2 for reference):
  ceiling      m_all - m_clean (knocking in every head reproduces the clean residual at q: ~0 is the no-op check)
  range        m_all - m_corr; an event is evaluable only when it is >= --min-range nats (the denominator-validity rule)
  recovery     (m_ki<set> - m_corr) / (m_all - m_corr) for set = global (the ranked top-k), random (count-matched, the
               knock-in pass's seeded draw), bottom (the ranked bottom-k)
  necessity    (m_clean - m_nec<set>) / |m_clean| on the input's own context (mean-ablation of the set)
Per input: the mean over its evaluable events; the unit is the INPUT (document / task), so every interval is a bootstrap over
inputs (10,000 draws, seed 0). Reported: evaluable inputs / inputs run, the paired global - random recovery difference with its
interval at each k, the same for necessity, bottom-k, the split-half (odd / even inputs) signs, and the dynamic range. Writes
<out>.json and <out>.md.

  python scripts/dt005/screen_causal_read.py --run-dir $A/DT-005/eurlex/HD-assess-b1 --kind P2C --out $A/DT-005/eurlex/CAUSAL_b1
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--kind", default="P2C"); ap.add_argument("--min-range", type=float, default=1.0)
    ap.add_argument("--ks", default="8,40"); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    dirs = sorted(d for d in Path(args.run_dir).iterdir() if (d / "pass2.done").exists())
    per_in = []
    ceil, rng_all, clean_m, n_ev, n_eval, n_nodonor = [], [], [], 0, 0, 0
    for d in dirs:
        ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()] if (d / "events.jsonl").exists() else []
        recs = defaultdict(dict)
        for l in (d / "patch2.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["kind"] != args.kind:
                continue
            key = r["config"] + (f"@{r['k']}" if "k" in r else "")
            recs[r["event"]][key] = r.get("margin")
        vals = defaultdict(list)
        for e, c in recs.items():
            n_ev += 1
            if "corr" not in c:
                n_nodonor += 1; continue
            mc, mr, ma = c["clean"], c["corr"], c["all"]
            ceil.append(ma - mc); rng_all.append(ma - mr); clean_m.append(mc)
            if ma - mr < args.min_range:
                continue
            n_eval += 1
            for k in ks:
                for s in ("global", "random", "bottom"):
                    if f"ki_{s}@{k}" in c:
                        vals[f"rec_{s}@{k}"].append((c[f"ki_{s}@{k}"] - mr) / (ma - mr))
                    if f"nec_{s}@{k}" in c and abs(mc) > 1e-6:
                        vals[f"nec_{s}@{k}"].append((mc - c[f"nec_{s}@{k}"]) / abs(mc))
        if vals:
            per_in.append({"input": d.name, "n_events": len(vals[f"rec_global@{ks[0]}"]), **{k: float(np.mean(v)) for k, v in vals.items()}})
    res = {"run_dir": args.run_dir, "kind": args.kind, "min_range": args.min_range, "inputs_run": len(dirs), "inputs_evaluable": len(per_in),
           "events": n_ev, "events_evaluable": n_eval, "events_without_donor": n_nodonor,
           "ceiling_abs_median": float(np.median(np.abs(ceil))) if ceil else None, "ceiling_abs_max": float(np.max(np.abs(ceil))) if ceil else None,
           "range_median": float(np.median(rng_all)) if rng_all else None, "clean_margin_median": float(np.median(clean_m)) if clean_m else None,
           "frac_events_range_ok": n_eval / max(n_ev - n_nodonor, 1), "by_k": {}}
    for k in ks:
        row = {}
        for metric in ("rec", "nec"):
            g = [p[f"{metric}_global@{k}"] for p in per_in if f"{metric}_global@{k}" in p and f"{metric}_random@{k}" in p]
            r = [p[f"{metric}_random@{k}"] for p in per_in if f"{metric}_global@{k}" in p and f"{metric}_random@{k}" in p]
            b = [p[f"{metric}_bottom@{k}"] for p in per_in if f"{metric}_bottom@{k}" in p]
            diff = np.array(g) - np.array(r)
            half = [boot(diff[i::2])[0] for i in (0, 1)] if len(diff) >= 4 else [float("nan")] * 2
            row[metric] = {"n_inputs": len(g), "global": boot(g), "random": boot(r), "bottom": boot(b), "global_minus_random": boot(diff),
                           "global_beats_random_inputs": int((diff > 0).sum()), "split_half_diff": half}
        res["by_k"][str(k)] = row
    Path(args.out + ".json").write_text(json.dumps({"summary": res, "per_input": per_in}, indent=1))
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    md = [f"# Teacher assay ({args.kind}) — {Path(args.run_dir).name}\n",
          f"inputs run {res['inputs_run']}, evaluable {res['inputs_evaluable']}; events {n_ev} (evaluable {n_eval}, no donor {n_nodonor}); "
          f"range median {res['range_median']}; clean margin median {res['clean_margin_median']}; ceiling |all−clean| median {res['ceiling_abs_median']} max {res['ceiling_abs_max']}\n",
          "| k | metric | n inputs | ranked set | random | bottom | ranked − random | ranked > random (inputs) | split halves |", "|---|---|---|---|---|---|---|---|---|"]
    for k in ks:
        for metric, name in (("rec", "knock-in recovery"), ("nec", "necessity")):
            r = res["by_k"][str(k)][metric]
            md.append(f"| {k} | {name} | {r['n_inputs']} | {f(r['global'])} | {f(r['random'])} | {f(r['bottom'])} | {f(r['global_minus_random'])} | "
                      f"{r['global_beats_random_inputs']}/{r['n_inputs']} | {r['split_half_diff'][0]:+.3f} / {r['split_half_diff'][1]:+.3f} |")
    Path(args.out + ".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
