"""Measure the recall floor of a zero-training lexical retriever on LF-WikiSeeAlso-320K.

Design question (Gate-3): the 312k-label space needs a retrieval stage; the K we hand the
reasoning model is capped by retriever recall@K. This measures the cheapest possible
retriever (BM25 over label titles, query = article title+content) so the formal build
knows the floor and whether a dense retriever is required. Seeded, exploratory.
"""
import json, random, re
from rank_bm25 import BM25Okapi

SEED, N_QUERIES = 0, 20
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

labels, corpus = [], []
for l in open("data/wikiseealso/raw/LF-WikiSeeAlso-320K/lbl.json"):
    t = json.loads(l)["title"]
    labels.append(t); corpus.append(tok(t))
print(f"indexing {len(labels):,} titles...")
bm25 = BM25Okapi(corpus)

rng = random.Random(SEED)
pool = []
with open("data/wikiseealso/raw/LF-WikiSeeAlso-320K/tst.json") as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        if 2000 <= len(d["content"]) <= 8000 and 3 <= len(d["target_ind"]) <= 8:
            pool.append(d)
        if i >= 30_000:
            break
rng.shuffle(pool)
queries = pool[:N_QUERIES]

KS = (100, 500, 1000, 2000)
rec = {k: [] for k in KS}
for q in queries:
    scores = bm25.get_scores(tok(q["title"] + " " + q["content"])[:800])
    top = scores.argsort()[::-1][:max(KS)]
    top_set = {int(i) for i in top}
    ranks = {int(i): r for r, i in enumerate(top)}
    gold = set(q["target_ind"])
    for k in KS:
        got = sum(1 for g in gold if ranks.get(g, 10**9) < k)
        rec[k].append(got / len(gold))
print(f"\nrecall over {len(queries)} queries (mean of per-article gold recall):")
for k in KS:
    print(f"  recall@{k:>4}: {sum(rec[k])/len(rec[k]):.3f}")
