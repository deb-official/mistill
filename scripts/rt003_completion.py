"""RT-003 follow-up: restricted category completion. For the chosen retriever arm, at each K,
add the inventory siblings of only the top-N retrieved codes and report recall, shortlist
size, and the share of gold codes (that have siblings) with at least one sibling present --
the near-miss structure Phase 2 needs. Writes completion.json."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mimic_retriever as R

ap = argparse.ArgumentParser()
ap.add_argument("--retriever", required=True); ap.add_argument("--arm", default="linear+dense")
ap.add_argument("--sets", nargs="+", required=True, help="name=path[:arm_filter]")
ap.add_argument("--out", required=True)
args = ap.parse_args()
retr = R.Retriever(args.retriever, device="cuda:0" if torch.cuda.is_available() else "cpu")
KS, NS = (500, 750, 1000, 1500), (0, 50, 100, 200, 1000000)
out = {}
print(f"{'set':6s} {'K':>5s} {'compl.top-N':>11s} {'recall':>7s} {'size':>6s} {'gold_w_sibling':>15s}")
for spec in args.sets:
    name, rest = spec.split("=", 1)
    path, _, filt = rest.partition(":")
    ex = R.load_eval_examples(Path(path), filt or None)
    acc = {}
    for ex_id, lab, note, gold in ex:
        r = retr.rank(note, arms=(args.arm,))[args.arm]
        gidx = {retr.index[c] for c in gold if c in retr.index}
        for K in KS:
            top = [int(i) for i in r[:K]]
            for N in NS:
                sel = set(top)
                for i in top[:min(N, K)]:
                    sel.update(retr.cat_members[retr.codes[i][:3]])
                hit = len(gidx & sel) / max(len(gidx), 1)
                with_sib = [g for g in gidx if len(retr.cat_members[retr.codes[g][:3]]) > 1]
                sib = sum(1 for g in with_sib if any(j in sel and j != g for j in retr.cat_members[retr.codes[g][:3]])) / max(len(with_sib), 1)
                acc.setdefault((K, N), []).append((hit, len(sel), sib))
    out[name] = {}
    for (K, N), v in sorted(acc.items()):
        m = np.mean(v, 0)
        out[name][f"K{K}_N{min(N, K)}"] = {"recall": float(m[0]), "size": float(m[1]), "gold_with_sibling": float(m[2])}
        print(f"{name:6s} {K:5d} {min(N, K):11d} {m[0]:7.3f} {m[1]:6.0f} {m[2]:15.3f}")
Path(args.out).write_text(json.dumps(out, indent=1))
