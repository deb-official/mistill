import os, sys, json, numpy as np
from pathlib import Path
D = os.environ.get("MISTILL_DURABLE", ".")
sys.path.insert(0, D + "/repo/scripts")
from read_attribution import Note
I = Path(D + "/artifacts/REBUTTAL/W3.4/HD-001-intact"); H = Path(D + "/artifacts/HD-001")
names = sorted(p.name for p in I.iterdir() if (p / "attr.npz").exists()); print("notes", len(names))
cache = {}
def note(root, n):
    k = (str(root), n)
    if k not in cache: cache[k] = Note(root / n)
    return cache[k]
def rank(root, kind, source):
    V = []
    for n in names:
        nt = note(root, n); a = nt.importance(kind, source=source); z = nt.importance("NULL", source=source)
        if a is not None and z is not None: V.append(a - z)
    I_ = np.stack(V).mean(0); return I_, np.argsort(-I_)
labels = note(I, names[0]).labels
def rk(x): o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r
def sp(a, b): return float(np.corrcoef(rk(a), rk(b))[0, 1])
res = {}
for kind in ("P2", "P1", "P2C"):
    Ii, oi = rank(I, kind, "merged"); Ic, oc = rank(H, kind, "merged"); Ia, oa = rank(I, kind, "A")
    r = {"spearman": sp(Ii, Ic), "top8": len(set(oi[:8]) & set(oc[:8])), "top16": len(set(oi[:16]) & set(oc[:16])), "top40": len(set(oi[:40]) & set(oc[:40])),
         "intact_top8": [labels[j] for j in oi[:8]], "cut_top8": [labels[j] for j in oc[:8]]}
    print(f"{kind}: intact (merged) vs cut-graph (merged), same 50 notes: Spearman {r['spearman']:.3f}, top-8 {r['top8']}/8, top-16 {r['top16']}/16, top-40 {r['top40']}/40")
    print("     intact top-8:", r["intact_top8"]); print("     cut    top-8:", r["cut_top8"])
    if kind == "P2":
        r["firstorder_vs_merged_intact"] = {"spearman": sp(Ia, Ii), "top8": len(set(oa[:8]) & set(oi[:8])), "top40": len(set(oa[:40]) & set(oi[:40]))}
        print(f"     intact first-order-only vs intact merged (exact-refined nominees): Spearman {sp(Ia, Ii):.3f}, top-8 {r['firstorder_vs_merged_intact']['top8']}/8, top-40 {r['firstorder_vs_merged_intact']['top40']}/40")
        EX = []
        for n in names:
            nt = note(I, n); m = nt.kind == "P2"
            if m.any(): EX.append(np.where(np.isfinite(nt.EX[m]), -nt.EX[m], np.nan))
        EX = np.concatenate(EX); cov = np.isfinite(EX).mean(0); r["exact_top8"] = {}
        for j in oi[:8]:
            r["exact_top8"][labels[j]] = {"exact_mean": float(np.nanmean(EX[:, j])), "n": int(np.isfinite(EX[:, j]).sum()), "coverage": float(cov[j]), "first_order_mean": float(Ia[j])}
            print(f"       {labels[j]}: exact importance mean {np.nanmean(EX[:, j]):+.4f} over {int(np.isfinite(EX[:, j]).sum())} P2 events (coverage {cov[j]:.2f}); first-order mean {Ia[j]:+.4f}")
        r["paper_heads"] = {}
        for h in ("L39H10", "L39H29", "L39H12", "L37H6"):
            j = labels.index(h); r["paper_heads"][h] = {"intact_rank": int(np.where(oi == j)[0][0]) + 1, "cut_rank": int(np.where(oc == j)[0][0]) + 1}
            print(f"       paper P2 top-8 head {h}: intact rank {r['paper_heads'][h]['intact_rank']}, cut-graph rank {r['paper_heads'][h]['cut_rank']}")
    res[kind] = r
json.dump(res, open(D + "/artifacts/REBUTTAL/W3.4/compare_intact_vs_cut_50notes.json", "w"), indent=1)
