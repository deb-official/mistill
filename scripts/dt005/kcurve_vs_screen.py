"""DT-005 reassessment (e), record §4.9: the head-budget run re-measures k = 8 / 40 -- compare it per event with the screen's run of the
same assay (same rankings, inputs, donors). Only the random draws are re-seeded, so clean / all / corrupt and the ranked set should agree up
to GPU numerics; prints the events whose evaluability (all - corrupt >= 1 nat) flips. Run on AICR CPU (`srun -p cpu`).
  python scripts/dt005/kcurve_vs_screen.py $A/DT-005/eurlex_to HD-assess-b1 HD-assess-b1-kcurve HD-S-Qwen3-4B-assess-b1 HD-S-Qwen3-4B-assess-b1-kcurve"""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

def load(run):
    out = {}
    for d in sorted(Path(run).iterdir()):
        f = d / "patch2.jsonl"
        if not f.exists():
            continue
        ev = defaultdict(dict)
        for r in map(json.loads, f.read_text().splitlines()):
            if r["kind"] not in ("P2", "P2C"):
                continue
            key = (r["kind"], r["event"]); c = r["config"] + (f"@{r['k']}" if "k" in r else "")
            if r.get("margin") is not None:          # e.g. corr without a donor
                ev[key][c] = r["margin"]
        out[d.name] = ev
    return out

def rec(e, k):
    a, c, g = e.get("all"), e.get("corr"), e.get(f"ki_global@{k}")
    if a is None or c is None or g is None or a - c < 1:
        return None
    return (g - c) / (a - c)

root = Path(sys.argv[1])
for s_run, k_run in zip(sys.argv[2::2], sys.argv[3::2]):
    S, K = load(root / s_run), load(root / k_run)
    common = sorted(set(S) & set(K))
    print(f"== {s_run} vs {k_run}: inputs {len(S)} / {len(K)}, common {len(common)}")
    for kind in ("P2C", "P2"):
        n = flip = base_diff = 0; d40 = []; d8 = []; per_s = []; per_k = []; nd40 = []
        flips = []
        for ex in common:
            rs, rk = [], []
            for key in set(S[ex]) | set(K[ex]):
                if key[0] != kind:
                    continue
                a, b = S[ex].get(key, {}), K[ex].get(key, {})
                n += 1
                if any(a.get(c) != b.get(c) for c in ("clean", "all", "corr")):
                    base_diff += 1
                ea = a.get("all") is not None and a.get("corr") is not None and a["all"] - a["corr"] >= 1
                eb = b.get("all") is not None and b.get("corr") is not None and b["all"] - b["corr"] >= 1
                if ea != eb:
                    flip += 1; flips.append((ex, key, a.get("all"), a.get("corr"), b.get("all"), b.get("corr")))
                for k, dl in ((40, d40), (8, d8)):
                    x, y = rec(a, k), rec(b, k)
                    if x is not None and y is not None:
                        dl.append(abs(x - y))
                if a.get("nec_global@40") is not None and b.get("nec_global@40") is not None:
                    nd40.append(abs(a["nec_global@40"] - b["nec_global@40"]))
                x, y = rec(a, 40), rec(b, 40)
                if x is not None: rs.append(x)
                if y is not None: rk.append(y)
            if rs: per_s.append(st.median(rs))
            if rk: per_k.append(st.median(rk))
        q = lambda v: (f"median {st.median(v):.4f}, max {max(v):.3f}, share > 0.05: {sum(x > 0.05 for x in v) / len(v):.3f}" if v else "none")
        print(f"  {kind}: events {n}; clean/all/corr differ on {base_diff}; evaluability flips {flip}")
        for f in flips[:5]:
            print(f"     flip {f}")
        print(f"  {kind}: |Δ recovery| per event at k=40: {q(d40)}; at k=8: {q(d8)}; |Δ nec margin| k=40 (nats): {q(nd40)}")
        print(f"  {kind}: median over inputs of the per-input median recovery @40: screen {st.median(per_s):.3f} ({len(per_s)} inputs) · "
              f"kcurve {st.median(per_k):.3f} ({len(per_k)} inputs)")
