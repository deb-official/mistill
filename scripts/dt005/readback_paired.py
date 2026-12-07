#!/usr/bin/env python3
"""DT-005 characterization (record §6.5, the author's gate 2: "read-back specificity separately"): the paired read-back contrasts from
screen_readback.py's per-input records -- per input, the mean over its P2C events of the attention mass on Y's earlier namings
(`trace_alt`; also Y's candidate line `cand_alt`), then the P2C top-k minus each control panel: random heads, the P2C bottom-k, the P2
top-k. Bootstrap over inputs (10,000, seed 0); inputs where the top-k is higher. A positive top − random is attention to the earlier item;
specificity is top − bottom and top − P2 top; neither is evidence that the attended content causally drives the decision.
  python scripts/dt005/readback_paired.py <READBACK dir> <out prefix>
"""
import json, sys
from pathlib import Path
import numpy as np

CATS = None


def boot(x, n=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    i = np.random.default_rng(0).integers(0, len(x), (n, len(x))); m = x[i].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main():
    d, out = Path(sys.argv[1]), sys.argv[2]
    cats = json.loads((d / "READBACK.json").read_text())["cats"]
    recs = [json.loads(f.read_text()) for f in sorted(d.glob("*.json")) if f.name != "READBACK.json"]
    res = {"n_inputs_with_P2C": 0, "contrasts": {}}
    per = {}
    for r in recs:
        m = {}
        for g, rows in r["rows"].items():
            rs = [x for x in rows if x["kind"] == "P2C"]
            if rs:
                m[g] = np.mean([x["mass"] for x in rs], 0)
        if "P2C_top" in m:
            per[r["input"]] = m
    res["n_inputs_with_P2C"] = len(per)
    lines = [f"# Paired read-back — {d.name}: P2C events, {len(per)} inputs (per input the mean over its P2C events; bootstrap over inputs)", "",
             "| Category | Control panel | Top − control, mean [95%] | Inputs higher / n |", "|---|---|---|---|"]
    for c in ("trace_alt", "cand_alt"):
        ci = cats.index(c)
        for g in ("random", "P2C_bottom", "P2_top"):
            dd = [m["P2C_top"][ci] - m[g][ci] for m in per.values() if g in m]
            b = boot(dd); hi = int(sum(x > 0 for x in dd))
            res["contrasts"][f"{c}:{g}"] = {"mean_ci": b, "inputs_higher": hi, "n": len(dd)}
            if b:
                lines.append(f"| {c} | {g} | {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}] | {hi} / {len(dd)} |")
    Path(out + ".json").write_text(json.dumps(res, indent=1)); Path(out + ".md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
