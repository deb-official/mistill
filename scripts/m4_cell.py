"""One-line summary of M4 cells (faithfulness2.json) for the §6 arm table: knock-in at k = 8 / 40 (global, random),
necessity at 40, the global-beats-random count, and the share of events above the range gate.

  python scripts/m4_cell.py artifacts/M4-SmolLM3-3B__base artifacts/M6-SmolLM3-3B__base
"""
import json, sys
from pathlib import Path

for d in sys.argv[1:]:
    f = Path(d) / "faithfulness2.json"
    if not f.exists():
        print(f"{Path(d).name}: no readout"); continue
    j = json.loads(f.read_text())
    for kd in ("P1", "P2", "P2C"):
        if kd not in j:
            continue
        k, n, w, dn = j[kd]["knockin"], j[kd]["necessity"], j[kd]["wins_ki_global_vs_random"]["40"], j[kd]["donor"]
        g8, r8, g40, r40 = k["8"]["global"], k["8"]["random"], k["40"]["global"], k["40"]["random"]
        print(f"{Path(d).name:32s} {kd:3s} n={j[kd]['n_notes']:3d}  ki@8 {g8:.3f} ({r8:.3f})  ki@40 {g40:.3f} ({r40:.3f})  "
              f"nec@40 {n['40']['global']:.2f}  g>r@40 {w[0]}/{w[1]}  usable {dn['usable_frac']:.2f}")
