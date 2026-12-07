#!/usr/bin/env python3
"""DT-006 CodiEsp pilot, the layer-matched random control (PLAN/DT-006-CODIESP.md §7, pre-registered 2026-10-31 ≈ 20:30 before any control
code or output): build the frozen pool `pools_lm0/randheads_lm0.json` from the pilot's MISTILL pool `pools/mistill_hd.json`, BEFORE any
control training. For each kind and each MISTILL head, in descending weight (ties by head name), one head is drawn uniformly from the SAME
layer's heads, excluding that kind's MISTILL heads and the heads already drawn, with random.Random(pool_seed * 104729 + {P1: 1, P2: 2, P2C: 3})
(mistill.mech.resample_pool's seeding), and carries that MISTILL head's weight. Result: the identical layer histogram and per-layer weight mass
as MISTILL, zero overlap with it -- the matched random pool's design with the layer footprint held fixed. Self-checks every property and
refuses to overwrite an existing pool. Writes the --pool-file format the trainer reads ({meta, pools: {kind: {head: weight}}}).

  python scripts/dt006/codiesp_lm_pool.py --mistill $A/DT-006/codiesp/pilot/pools/mistill_hd.json --out $A/DT-006/codiesp/pilot/pools_lm0/randheads_lm0.json
"""
import argparse, json, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

KIND_OFFSET = {"P1": 1, "P2": 2, "P2C": 3, "locus": 4}


def parse(h):
    m = re.fullmatch(r"L(\d+)H(\d+)", h)
    if not m:
        raise ValueError(f"bad head name {h}")
    return int(m.group(1)), int(m.group(2))


def layer_matched(w, n_heads, seed, kind):
    """{head: weight} -> the layer-matched surrogate pool (see the module docstring)."""
    rng = random.Random(seed * 104729 + KIND_OFFSET.get(kind, 0)); taken = set(w); out = {}
    for h, x in sorted(w.items(), key=lambda kv: (-kv[1], kv[0])):
        l, _ = parse(h)
        cands = [f"L{l}H{j}" for j in range(n_heads) if f"L{l}H{j}" not in taken]
        if not cands:
            raise ValueError(f"{kind}: no free head left in layer {l}")
        g = rng.choice(cands); taken.add(g); out[g] = x
    return out


def check(m, lm, n_layers, n_heads):
    """Every property the plan states, per kind; returns a list of problems (empty = pass)."""
    bad = []
    for kind, w in m.items():
        s = lm.get(kind, {})
        hist = lambda d: Counter(parse(h)[0] for h in d)
        mass = lambda d: {l: round(sum(x for h, x in d.items() if parse(h)[0] == l), 12) for l in hist(d)}
        if len(s) != len(w): bad.append(f"{kind}: {len(s)} heads vs {len(w)}")
        if hist(s) != hist(w): bad.append(f"{kind}: layer histogram differs")
        if mass(s) != mass(w): bad.append(f"{kind}: per-layer weight mass differs")
        if set(s) & set(w): bad.append(f"{kind}: overlap {sorted(set(s) & set(w))}")
        if sorted(s.values()) != sorted(w.values()): bad.append(f"{kind}: weight profile differs")
        if any(not (0 <= parse(h)[0] < n_layers and 0 <= parse(h)[1] < n_heads) for h in s): bad.append(f"{kind}: head outside {n_layers}x{n_heads}")
    if set(lm) != set(m): bad.append(f"kinds {sorted(lm)} vs {sorted(m)}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mistill", required=True, help="pools/mistill_hd.json (the pilot's MISTILL pool, as trained)")
    ap.add_argument("--out", required=True); ap.add_argument("--pool-seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"{out} exists -- a frozen pool is never redrawn"); return 2
    src = json.loads(Path(a.mistill).read_text()); meta = src["meta"]; m = src["pools"]
    nl, nh = int(meta["n_layers"]), int(meta["n_heads"])
    lm = {kind: layer_matched(w, nh, a.pool_seed, kind) for kind, w in m.items()}
    bad = check(m, lm, nl, nh)
    if bad:
        print("self-check FAILED:", bad); return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    newmeta = {"task": meta.get("task"), "heads_mode": "random_layer_matched", "pool_seed": a.pool_seed, "k": meta.get("k"), "tau_scale": meta.get("tau_scale"),
               "matched_to": str(a.mistill), "n_layers": nl, "n_heads": nh, "written_by": "scripts/dt006/codiesp_lm_pool.py (before training)",
               "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "self_check": "identical layer histogram and per-layer weight mass, identical weight profile, zero overlap with the MISTILL pool"}
    out.write_text(json.dumps({"meta": newmeta, "pools": lm}, indent=1))
    for kind in lm:
        print(kind, len(lm[kind]), "heads,", len({parse(h)[0] for h in lm[kind]}), "layers, overlap 0, max weight", max(lm[kind].values()))
    print("self-check PASS ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
