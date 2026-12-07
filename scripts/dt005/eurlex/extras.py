"""DT-005 EURLEX Stage A extras: (1) on ret_val, how often the GOLD set itself carries taxonomy-close pairs (co-valid related labels:
broader / narrower, siblings, same microthesaurus), with geography (domain 72) separated -- the co-validity risk for a contrastive
event rule; (2) the candidate-block cost of the frozen shortlists ("- <title>" lines) at K in {100, 150, 200} and the prompt estimate
(policy document capped at 3,000 tokens + block) on screen_pool. Public data, CPU only.

  python -I extras.py --raw <raw> --taxonomy <taxonomy/eurovoc_4.24.json> --data <data/eurlex57k> --tokenizer <tokenizer.json> --out <json>
"""
import argparse, json
import numpy as np
from tokenizers import Tokenizer

GEO = "72 GEOGRAPHY"


def pct(v):
    v = np.asarray(v); return {"p50": int(np.percentile(v, 50)), "p90": int(np.percentile(v, 90)), "p99": int(np.percentile(v, 99)), "max": int(v.max())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("raw", "taxonomy", "data", "tokenizer", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    T = json.load(open(a.taxonomy))["concepts"]; tok = Tokenizer.from_file(a.tokenizer)
    dev = {json.loads(l)["celex_id"]: json.loads(l) for l in open(f"{a.raw}/dev.jsonl")}
    rv = open(f"{a.data}/split_dev_v1/ret_val.txt").read().split(); sp = open(f"{a.data}/split_dev_v1/screen_pool.txt").read().split()
    geo = lambda c: GEO in T[c]["domains"]
    def rel(x, y):
        tx, ty = T[x], T[y]
        if y in tx["broader"] or x in ty["broader"]: return "btnt"
        if set(tx["broader"]) & set(ty["broader"]): return "sibling"
        if set(tx["microthesauri"]) & set(ty["microthesauri"]): return "same_mt"
        return ""
    cnt = {k: 0 for k in ("btnt", "sibling", "same_mt", "btnt_nongeo", "sibling_nongeo", "same_mt_nongeo")}; pairs = {k: 0 for k in cnt}
    for cx in rv:
        g = dev[cx]["eurovoc_concepts"]; seen = set()
        for i, x in enumerate(g):
            for y in g[i + 1:]:
                r = rel(x, y)
                if not r: continue
                pairs[r] += 1; seen.add(r)
                if not (geo(x) and geo(y)):
                    pairs[r + "_nongeo"] += 1; seen.add(r + "_nongeo")
        for r in seen: cnt[r] += 1
    out = {"ret_val_docs_with_gold_pair": {k: {"docs": v, "frac": round(v / len(rv), 3), "pairs": pairs[k]} for k, v in cnt.items()}}
    ranked = {json.loads(l)["celex_id"]: [c for c, _ in json.loads(l)["ranked"]] for l in open(f"{a.data}/retrieval_v1/screen_pool_top500.jsonl")}
    doc = lambda r: r["header"].strip() + "\n\n" + r["recitals"].strip() + "\n\n" + "\n".join(r["main_body"]).strip()
    dtok = [min(len(e.ids), 3000) for e in tok.encode_batch([doc(dev[c]) for c in sp], add_special_tokens=False)]
    for K in (100, 150, 200):
        blocks = ["".join(f"- {T[c]['title']}\n" for c in sorted(ranked[cx][:K], key=lambda c: T[c]["title"].casefold())) for cx in sp]
        bt = [len(e.ids) for e in tok.encode_batch(blocks, add_special_tokens=False)]
        out[f"screen_pool_block_K{K}"] = pct(bt); out[f"screen_pool_prompt_est_K{K}"] = pct([b + d for b, d in zip(bt, dtok)])
    out["screen_pool_doc_tokens_capped3000"] = pct(dtok)
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
