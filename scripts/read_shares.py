"""Where an arm's own top heads put their attention at a phase's events: the category shares behind M2 / M3.

  python scripts/read_shares.py --kind P2C artifacts/M6-SmolLM3-3B__mech__s0 artifacts/M6-SmolLM3-3B__vanilla__s0
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--kind", default="P2C")
ap.add_argument("--top", type=int, default=8, help="categories to print, by the first arm's share")
args = ap.parse_args()
keys = None
for d in args.dirs:
    f = Path(d) / "readside.json"
    if not f.exists():
        print(f"{Path(d).name}: no readside.json"); continue
    j = json.loads(f.read_text())
    g = j[args.kind]["groups"]; top, rnd = g[f"top_{args.kind}"], g["random"]
    sh, rs = top["shares"], rnd["shares"]
    if keys is None:
        keys = sorted(sh, key=lambda k: -sh[k])[: args.top]
    cells = "  ".join(f"{k} {sh.get(k, 0):.3f} ({rs.get(k, 0):.3f})" for k in keys)
    print(f"{Path(d).name:32s} {args.kind} n={j[args.kind]['n_notes']} lift {top['lift_median']:.2f} (rand {rnd['lift_median']:.2f}) | {cells}")
