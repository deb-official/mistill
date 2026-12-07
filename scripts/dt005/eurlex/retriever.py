"""DT-005 EURLEX Stage A: the frozen development subsets and a GOLD-FREE candidate retriever trained on TRAIN only.

Subsets: the official dev split's 5,999 celex ids, sorted, shuffled with random.Random(20261027) -> `ret_val` = the first 1,000
(retriever + threshold tuning), `screen_pool` = the next 1,000 (the screen's Stage B / C inputs are drawn from here, in this
order), the remaining 3,999 unused. Test is never read.

Retriever (`retrieval_v1`): TF-IDF (word 1-2-grams, sublinear tf, min_df 3, max_df 0.5, English stop words) fitted on the train
documents' header + recitals + main body; three label scores over the dataset's full 7,201-descriptor inventory (no test
label knowledge): (1) kNN label voting -- sum of sim^p over the k most similar train documents carrying the label; (2) Rocchio
centroid cosine -- (S . Y)_c / ||sum of the label's train vectors||; (3) descriptor cosine -- the document against the label's
dataset title + EuroVoc 4.24 English altLabels (the only signal for labels absent from train). Each score is divided by its
per-document maximum and fused with weights (1, b, g); (k, p, b, g) chosen on ret_val by recall@100, ties by R-Precision.
The simple reference = the top-n of the fused ranking, n chosen on ret_val by micro-F1. A two-fold check (tune on one half,
report the other) prints the tuning optimism. Public data, CPU only.

  python -I retriever.py --raw <raw> --taxonomy <taxonomy/eurovoc_4.24.json> --data <data/eurlex57k> --out-metrics <artifacts/.../retrieval_v1_metrics.json>
"""
import argparse, hashlib, itertools, json, random, time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SEED = 20261027
KS = (20, 50, 100, 150, 200, 300, 500)
GRID = {"k": (25, 50, 100), "p": (1, 2, 3), "b": (0.0, 0.25, 0.5, 1.0), "g": (0.0, 0.1, 0.25, 0.5)}
VEC = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.5, stop_words="english", dtype=np.float32)


def doc_text(r):
    return r["header"].strip() + "\n\n" + r["recitals"].strip() + "\n\n" + "\n".join(r["main_body"]).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def components(Xq, Xtr, Y, Cnorm, D, kmax=100):
    S = (Xq @ Xtr.T).toarray()                                    # cosine (rows L2-normalised)
    top = np.argpartition(-S, kmax, axis=1)[:, :kmax]
    topS = np.take_along_axis(S, top, 1)
    order = np.argsort(-topS, axis=1)
    top, topS = np.take_along_axis(top, order, 1), np.take_along_axis(topS, order, 1)
    cent = np.asarray(S @ Y) / Cnorm[None, :]                     # (nq, L)
    desc = (Xq @ D.T).toarray()
    return top, topS, cent, desc


def knn_scores(top, topS, Ycsr, k, p, L):
    out = np.zeros((top.shape[0], L), dtype=np.float32)
    for i in range(top.shape[0]):
        w = topS[i, :k] ** p
        rows = Ycsr[top[i, :k]]
        out[i] = np.asarray(rows.T @ w).ravel()
    return out


def norm_max(M):
    m = M.max(1, keepdims=True); m[m <= 0] = 1.0
    return M / m


def evaluate(score, gold_idx, Ks=KS):
    rank = np.argsort(-score, axis=1)
    pos = np.empty_like(rank); np.put_along_axis(pos, rank, np.arange(rank.shape[1])[None, :], 1)
    n_gold = sum(len(g) for g in gold_idx)
    rec = {K: sum(int((pos[i, g] < K).sum()) for i, g in enumerate(gold_idx)) / n_gold for K in Ks}
    full = {K: float(np.mean([bool((pos[i, g] < K).all()) for i, g in enumerate(gold_idx)])) for K in Ks}
    rp = float(np.mean([(pos[i, g] < len(g)).sum() / len(g) for i, g in enumerate(gold_idx)]))
    return rec, full, rp, pos


def micro_f1_topn(pos, gold_idx, n):
    tp = sum(int((pos[i, g] < n).sum()) for i, g in enumerate(gold_idx)); npred = n * len(gold_idx); ng = sum(len(g) for g in gold_idx)
    p, r = tp / npred, tp / ng
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--taxonomy", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out-metrics", required=True)
    a = ap.parse_args()
    data = Path(a.data)
    train = [json.loads(l) for l in open(f"{a.raw}/train.jsonl")]
    dev = {json.loads(l)["celex_id"]: json.loads(l) for l in open(f"{a.raw}/dev.jsonl")}
    concepts = [json.loads(l) for l in open(f"{a.raw}/eurovoc_concepts.jsonl")]
    tax = json.load(open(a.taxonomy))["concepts"]
    # ---- frozen subsets
    order = sorted(dev); random.Random(SEED).shuffle(order)
    ret_val, screen_pool = order[:1000], order[1000:2000]
    sd = data / "split_dev_v1"; sd.mkdir(parents=True, exist_ok=True)
    (sd / "order.json").write_text(json.dumps({"seed": SEED, "rule": "sorted(dev celex_ids); random.Random(seed).shuffle", "order": order}))
    (sd / "ret_val.txt").write_text("\n".join(ret_val) + "\n"); (sd / "screen_pool.txt").write_text("\n".join(screen_pool) + "\n")
    (sd / "BUILD.txt").write_text(f"DT-005 EURLEX split_dev_v1, built {time.strftime('%Y-%m-%dT%H:%M:%S')} by retriever.py (sha256 {sha(__file__)})\n"
                                  f"source: raw/dev.jsonl md5 3638ab6b55139c5589a9fd237eac032d (5,999 docs); seed {SEED}\n"
                                  f"ret_val = order[:1000] (retriever + threshold tuning); screen_pool = order[1000:2000] (Stage B / C inputs, in order); order[2000:] unused (3,999)\n"
                                  f"test.jsonl is never read here.\n")
    (sd / "SHA256SUMS").write_text("".join(f"{sha(sd / f)}  {f}\n" for f in ("order.json", "ret_val.txt", "screen_pool.txt", "BUILD.txt")))
    log(f"subsets: ret_val {len(ret_val)}, screen_pool {len(screen_pool)}, unused {len(order) - 2000}")
    # ---- labels
    ids = [c["id"] for c in concepts]; L = len(ids); col = {c: j for j, c in enumerate(ids)}
    trc = Counter(c for r in train for c in r["eurovoc_concepts"])
    stratum = {c: ("frequent" if trc[c] >= 50 else "few" if trc[c] >= 1 else "zero") for c in ids}
    rows, cols = [], []
    for i, r in enumerate(train):
        for c in r["eurovoc_concepts"]:
            rows.append(i); cols.append(col[c])
    Y = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(train), L))
    # ---- TF-IDF
    t = time.time(); vec = TfidfVectorizer(**VEC)
    Xtr = vec.fit_transform([doc_text(r) for r in train]); log(f"tfidf fit: {Xtr.shape}, nnz {Xtr.nnz:,}, {time.time() - t:.0f}s")
    C = (Y.T @ Xtr).tocsr(); Cnorm = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); Cnorm[Cnorm <= 0] = np.inf; del C
    desc_text = [(c["title"] + " " + " ".join(tax[c["id"]]["alt_en_4_24"])).strip() for c in concepts]
    D = normalize(vec.transform(desc_text))
    sets = {"ret_val": ret_val, "screen_pool": screen_pool}
    comp, gold = {}, {}
    for name, lst in sets.items():
        Xq = vec.transform([doc_text(dev[c]) for c in lst])
        comp[name] = components(Xq, Xtr, Y, Cnorm, D)
        gold[name] = [np.array([col[c] for c in dev[x]["eurovoc_concepts"]]) for x in lst]
        log(f"components {name}: done")
    # ---- grid on ret_val
    top, topS, cent, desc = comp["ret_val"]; cent_n, desc_n = norm_max(cent), norm_max(desc)
    knn_cache = {(k, p): norm_max(knn_scores(top, topS, Y, k, p, L)) for k in GRID["k"] for p in GRID["p"]}
    def fused(kc, cn, dn, k, p, b, g):
        return kc[(k, p)] + b * cn + g * dn
    res = []
    for k, p, b, g in itertools.product(GRID["k"], GRID["p"], GRID["b"], GRID["g"]):
        rec, full, rp, _ = evaluate(fused(knn_cache, cent_n, desc_n, k, p, b, g), gold["ret_val"], Ks=(100,))
        res.append(((rec[100], rp), dict(k=k, p=p, b=b, g=g)))
    res.sort(key=lambda x: x[0], reverse=True)
    best = res[0][1]; log(f"best on ret_val: {best} recall@100 {res[0][0][0]:.4f} RP {res[0][0][1]:.4f}")
    # two-fold optimism check
    half = len(ret_val) // 2; folds = [np.arange(half), np.arange(half, len(ret_val))]
    twofold = []
    for tr_i, te_i in ((0, 1), (1, 0)):
        gi = [gold["ret_val"][j] for j in folds[tr_i]]; gj = [gold["ret_val"][j] for j in folds[te_i]]
        bb = max(itertools.product(GRID["k"], GRID["p"], GRID["b"], GRID["g"]),
                 key=lambda q: evaluate(fused(knn_cache, cent_n, desc_n, *q)[folds[tr_i]], gi, Ks=(100,))[0][100])
        r_te = evaluate(fused(knn_cache, cent_n, desc_n, *bb)[folds[te_i]], gj, Ks=(100,))[0][100]
        r_in = evaluate(fused(knn_cache, cent_n, desc_n, *bb)[folds[tr_i]], gi, Ks=(100,))[0][100]
        twofold.append({"tuned_on": tr_i, "params": dict(zip("kpbg", bb)), "recall100_in": r_in, "recall100_out": r_te})
    log(f"two-fold: {twofold}")
    # ---- metrics at the chosen setting
    score = fused(knn_cache, cent_n, desc_n, **best)
    rec, full, rp, pos = evaluate(score, gold["ret_val"])
    f1s = {n: micro_f1_topn(pos, gold["ret_val"], n) for n in range(1, 11)}
    n_best = max(f1s, key=lambda n: f1s[n][0])
    strat = {}
    for K in (100, 200):
        for s in ("frequent", "few", "zero"):
            hit = tot = 0
            for i, g in enumerate(gold["ret_val"]):
                for j in g:
                    if stratum[ids[j]] == s:
                        tot += 1; hit += int(pos[i, j] < K)
            strat[f"{s}@{K}"] = {"recall": round(hit / tot, 4) if tot else None, "n_gold": tot}
    # components alone (ablation) at the best k, p
    abl = {}
    for nm, M in (("knn_only", knn_cache[(best["k"], best["p"])]), ("centroid_only", cent_n), ("descriptor_only", desc_n)):
        r_, f_, rp_, _ = evaluate(M, gold["ret_val"], Ks=(20, 100, 200)); abl[nm] = {"recall": {str(k): round(v, 4) for k, v in r_.items()}, "rp": round(rp_, 4)}
    # ---- frozen candidate lists (top 500 with fused scores) for both subsets
    rd = data / "retrieval_v1"; rd.mkdir(parents=True, exist_ok=True)
    for name, lst in sets.items():
        top_, topS_, cent_, desc_ = comp[name]
        kc = {(best["k"], best["p"]): norm_max(knn_scores(top_, topS_, Y, best["k"], best["p"], L))}
        sc = fused(kc, norm_max(cent_), norm_max(desc_), **best)
        with open(rd / f"{name}_top500.jsonl", "w") as f:
            for i, x in enumerate(lst):
                o = np.argsort(-sc[i])[:500]
                f.write(json.dumps({"celex_id": x, "ranked": [[ids[j], round(float(sc[i, j]), 6)] for j in o]}) + "\n")
    cfg = {"retriever": "retrieval_v1", "vectorizer": {k: (str(v) if k == "dtype" else v) for k, v in VEC.items()}, "doc_text": "header + recitals + main_body",
           "label_universe": "all 7,201 ids of raw/eurovoc_concepts.jsonl", "descriptor_text": "dataset title + EuroVoc 4.24 English altLabels",
           "components": ["knn label voting (sum sim^p over top-k train docs)", "Rocchio centroid cosine", "descriptor cosine"], "fusion": "per-doc max-normalised, weights (1, b, g)",
           "chosen": best, "grid": {k: list(v) for k, v in GRID.items()}, "selection": "recall@100 on ret_val, ties by R-Precision",
           "simple_reference": {"rule": "top-n of the fused ranking", "n": n_best}, "fitted_on": "raw/train.jsonl (44,999 docs; md5 4dc7652e74754b65f3078aada2678462)",
           "script_sha256": sha(__file__), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (rd / "config.json").write_text(json.dumps(cfg, indent=1))
    (rd / "BUILD.txt").write_text(f"DT-005 EURLEX retrieval_v1: frozen top-500 candidate lists for split_dev_v1/ret_val and screen_pool; config.json holds every choice.\n")
    (rd / "SHA256SUMS").write_text("".join(f"{sha(rd / f)}  {f}\n" for f in ("config.json", "ret_val_top500.jsonl", "screen_pool_top500.jsonl", "BUILD.txt")))
    metrics = {"set": "ret_val (1,000 dev docs)", "chosen": best, "recall_micro": {str(k): round(v, 4) for k, v in rec.items()},
               "all_gold_in_topK_frac": {str(k): round(v, 4) for k, v in full.items()}, "r_precision": round(rp, 4),
               "simple_reference_topn": {str(n): {"micro_f1": round(v[0], 4), "p": round(v[1], 4), "r": round(v[2], 4)} for n, v in f1s.items()},
               "simple_reference_n": n_best, "stratified_recall": strat, "ablation": abl, "twofold_optimism": twofold,
               "grid_top5": [{"recall100": round(r[0][0], 4), "rp": round(r[0][1], 4), **r[1]} for r in res[:5]], "config_sha256": sha(rd / "config.json")}
    Path(a.out_metrics).parent.mkdir(parents=True, exist_ok=True); Path(a.out_metrics).write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
