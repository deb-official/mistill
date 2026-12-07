"""DT-005 EURLEX Stage A: inspect the first ten screen_pool documents -- title, gold descriptors (train-frequency stratum), the
frozen retriever's top-10 (gold marked), taxonomy-close pairs among the gold (siblings = shared broader term; broader / narrower;
same microthesaurus), and the taxonomy-close NON-gold concepts in the top-50 candidates (the alternatives a coder would weigh).
Public data. CPU only.

  python -I inspect10.py --raw <raw> --taxonomy <taxonomy/eurovoc_4.24.json> --data <data/eurlex57k> --out <artifacts/DT-005/eurlex/inspect10.md>
"""
import argparse, json
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--taxonomy", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    T = json.load(open(a.taxonomy))["concepts"]
    dev = {json.loads(l)["celex_id"]: json.loads(l) for l in open(f"{a.raw}/dev.jsonl")}
    trc = Counter(c for l in open(f"{a.raw}/train.jsonl") for c in json.loads(l)["eurovoc_concepts"])
    pool = open(f"{a.data}/split_dev_v1/screen_pool.txt").read().split()[: a.n]
    ranked = {json.loads(l)["celex_id"]: json.loads(l)["ranked"] for l in open(f"{a.data}/retrieval_v1/screen_pool_top500.jsonl")}
    st = lambda c: "freq" if trc[c] >= 50 else "few" if trc[c] else "zero"
    def rel(x, y):
        tx, ty = T[x], T[y]
        if y in tx["broader"] or x in ty["broader"]:
            return "BT/NT"
        if set(tx["broader"]) & set(ty["broader"]):
            return "sibling"
        if y in tx["related"] or x in ty["related"]:
            return "RT"
        if set(tx["microthesauri"]) & set(ty["microthesauri"]):
            return "same-MT"
        return ""
    out = ["# EURLEX Stage A: ten screen_pool documents (first ten of the frozen order)\n"]
    agg = Counter()
    for cx in pool:
        r = dev[cx]; gold = r["eurovoc_concepts"]; rk = [c for c, _ in ranked[cx]]
        out.append(f"## {cx} ({r['document_type']})\n\n{r['title'].strip()}\n")
        out.append("Gold: " + "; ".join(f"{T[c]['title']} [{st(c)}; rank {rk.index(c) + 1 if c in rk else '>500'}]" for c in gold) + "\n")
        out.append("Retriever top-10: " + "; ".join(("**" + T[c]['title'] + "**") if c in gold else T[c]['title'] for c in rk[:10]) + "\n")
        pairs = [(T[x]["title"], T[y]["title"], rel(x, y)) for i, x in enumerate(gold) for y in gold[i + 1:] if rel(x, y)]
        out.append("Taxonomy-close gold pairs: " + ("; ".join(f"{p} / {q} ({k})" for p, q, k in pairs) if pairs else "none") + "\n")
        alts = []
        for g in gold:
            for c in rk[:50]:
                if c not in gold and rel(g, c) in ("BT/NT", "sibling"):
                    alts.append(f"{T[g]['title']} ~ {T[c]['title']} ({rel(g, c)}, rank {rk.index(c) + 1})")
        out.append(f"Non-gold BT/NT or sibling of a gold label in the top-50 ({len(alts)}): " + ("; ".join(alts[:8]) + (" ..." if len(alts) > 8 else "") if alts else "none") + "\n")
        agg["docs"] += 1; agg["gold"] += len(gold); agg["gold_pairs_close"] += len(pairs); agg["docs_with_close_gold_pair"] += bool(pairs)
        agg["docs_with_nongold_alt_top50"] += bool(alts); agg["nongold_alts_top50"] += len(alts)
    out.append(f"\nSummary: {dict(agg)}\n")
    open(a.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
