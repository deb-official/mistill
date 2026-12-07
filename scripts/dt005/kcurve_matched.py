"""DT-005 reassessment (e), record §4.9: student minus teacher at matched head fractions, paired by input -- per task (first-mention site,
b1) and kind, each model's own ranked top-k recovery (the reader's per-input mean over evaluable events) at the k closest to the teacher's
0.5 / 1.25 / 2.5 / 5% of heads. Each model's recovery is on its own denominators (not a common scale): this asks only whether the k = 40
reading survives matching the head share. Median of the paired differences, bootstrap mean [95%] beside it (10,000 resamples, seed 0).
  python scripts/dt005/kcurve_matched.py <artifacts/DT-005> <out.md>"""
import json, statistics as st, sys
from pathlib import Path
import numpy as np

A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HEADS = {"Qwen3-14B": 1600, "Qwen3-4B": 1152, "SmolLM3-3B": 576, "Qwen3-1.7B": 448}
MATCH = {"Qwen3-14B": (8, 20, 40, 80), "Qwen3-4B": (6, 14, 29, 58), "SmolLM3-3B": (3, 7, 14, 29), "Qwen3-1.7B": (2, 6, 11, 22)}

def boot(x, n=10000):
    x = np.asarray(x); i = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    m = x[i].mean(1); return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))

def per_input(task, kind, m):
    f = A / task / (f"KCURVE_b1_{kind}.json" if m == "Qwen3-14B" else f"KCURVE-S-{m}-b1_{kind}.json")
    return {p["input"]: p for p in json.loads(f.read_text())["per_input"]}

L = ["# Student − teacher at matched head fractions, paired by input — first-mention site, `b1` (record §4.9 (e))\n"]
for task in ("eurlex_to", "bigcodebench_tci"):
    for kind in ("P2C", "P2"):
        T = per_input(task, kind, "Qwen3-14B")
        L += [f"\n## {task}, {kind}\n", "| student | teacher k → student k | fraction (teacher / student) | common inputs | "
              "teacher median | student median | student − teacher: median | mean [95%] | inputs student < teacher |", "|---|---|---|---|---|---|---|---|---|"]
        for m in ("Qwen3-4B", "SmolLM3-3B", "Qwen3-1.7B"):
            S = per_input(task, kind, m)
            for kt, ks in zip(MATCH["Qwen3-14B"], MATCH[m]):
                c = [x for x in sorted(set(T) & set(S)) if f"rec_global@{kt}" in T[x] and f"rec_global@{ks}" in S[x]]
                t = [T[x][f"rec_global@{kt}"] for x in c]; s = [S[x][f"rec_global@{ks}"] for x in c]; d = [b - a for a, b in zip(t, s)]
                mu = boot(d)
                L.append(f"| {m} | {kt} → {ks} | {100 * kt / 1600:.2f}% / {100 * ks / HEADS[m]:.2f}% | {len(c)} | {st.median(t):.3f} | "
                         f"{st.median(s):.3f} | {st.median(d):+.3f} | {mu[0]:+.3f} [{mu[1]:+.3f}, {mu[2]:+.3f}] | {sum(x < 0 for x in d)} / {len(c)} |")
OUT.write_text("\n".join(L) + "\n"); print("\n".join(L))
