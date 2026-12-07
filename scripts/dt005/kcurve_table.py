"""DT-005 reassessment (e), record §4.9: the head-budget curve with matched fractions -- per task (first-mention site, b1) and model,
knock-in recovery and necessity of the model's own ranked top-k against count-matched random heads, by k and by the fraction k / heads.
Medians over inputs (the record's statistic), the reader's bootstrap mean of ranked - random beside them.
  python scripts/dt005/kcurve_table.py <artifacts/DT-005> <out.md>"""
import json, statistics as st, sys
from pathlib import Path

A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HEADS = {"Qwen3-14B": 1600, "Qwen3-4B": 1152, "SmolLM3-3B": 576, "Qwen3-1.7B": 448}
L = ["# Head-budget curve with matched fractions — first-mention site, `b1` (record §4.9 (e))\n"]
for task in ("eurlex_to", "bigcodebench_tci"):
    for kind in ("P2C", "P2"):
        L += [f"\n## {task}, {kind}\n", "| model | k | fraction of heads | inputs | median recovery (random) | ranked − random, mean [95%] | inputs > random | median necessity (random) |",
              "|---|---|---|---|---|---|---|---|"]
        for m, n in HEADS.items():
            f = A / task / (f"KCURVE_b1_{kind}.json" if m == "Qwen3-14B" else f"KCURVE-S-{m}-b1_{kind}.json")
            if not f.exists():
                L.append(f"| {m} | — | — | missing | | | | |"); continue
            d = json.loads(f.read_text()); pi = d["per_input"]
            for k, row in sorted(d["summary"]["by_k"].items(), key=lambda kv: int(kv[0])):
                g = [p[f"rec_global@{k}"] for p in pi if f"rec_global@{k}" in p]
                r = [p[f"rec_random@{k}"] for p in pi if f"rec_random@{k}" in p]
                ng = [p[f"nec_global@{k}"] for p in pi if f"nec_global@{k}" in p]
                nr = [p[f"nec_random@{k}"] for p in pi if f"nec_random@{k}" in p]
                gm = row["rec"]["global_minus_random"]
                L.append(f"| {m} | {k} | {100 * int(k) / n:.2f}% | {row['rec']['n_inputs']} | {st.median(g):.3f} ({st.median(r):.3f}) | "
                         f"{gm[0]:+.3f} [{gm[1]:+.3f}, {gm[2]:+.3f}] | {row['rec']['global_beats_random_inputs']} / {row['rec']['n_inputs']} | "
                         f"{st.median(ng):.3f} ({st.median(nr):.3f}) |")
OUT.write_text("\n".join(L) + "\n"); print("\n".join(L))
