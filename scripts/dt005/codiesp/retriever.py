"""DT-006 CodiEsp-D Stage A: the frozen development subsets and a GOLD-FREE Spanish candidate retriever (the EURLEX Stage A
retriever's design, scripts/dt005/eurlex/retriever.py, on Spanish text).

Subsets (`split_dev_v1`): `ret_val` = 100 TRAIN documents (sorted train ids, random.Random(20261027).shuffle, the first 100) held
out from the retriever's fitting for the grid, the K rule and the simple reference; `screen_pool` = the 250 official dev documents
in a seeded order (the Stage B / C inputs are drawn from here, in this order). Test is never read.

Retriever (`retrieval_v1`): TF-IDF (word 1-2-grams, sublinear tf, min_df 2, max_df 0.5, accents stripped, the bundled Spanish stop
list) fitted on the Spanish case text of the 400 train documents outside ret_val; three label scores over the task inventory
(build_inventory.py: the D codes observed in train + dev + test, with the CIE-10-ES Spanish descriptions): (1) kNN label voting
(sum of sim^p over the k most similar fitting documents carrying the code), (2) Rocchio centroid cosine, (3) description cosine
(the code's Spanish description against the document; the only signal for codes absent from the fitting documents). Each score is
divided by its per-document maximum and fused with weights (1, b, g); (k, p, b, g) chosen on ret_val by micro recall@100, ties by
macro recall@100 then R-Precision. The K rule (frozen, DT-005): the smallest K in {20, 50, 100, 150, 200, 300} with ret_val MACRO
recall >= 0.975 (none -> reported, no K chosen here). The simple reference = the top-n of the fused ranking, n chosen on ret_val by
micro-F1 over n = 1..30. Category completion (the shortlist rule, codiesp_io.shortlist) is costed at each K for several top-N. The
screen_pool lists come from the same configuration refitted on all 500 train documents; ret_val's lists from the 400-document fit.
A two-fold check (tune on one half, report the other) prints the tuning optimism. Public data, CPU only.

  python -I scripts/dt005/codiesp/retriever.py --raw data/codiesp/raw --inventory data/codiesp/stageA/inventory.json \
      --data data/codiesp/stageA --out-metrics data/codiesp/stageA/retrieval_v1_metrics.json
"""
import argparse, itertools, json, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codiesp_io import SEED, SPANISH_STOP, category_members, doc_ids, read_D, read_inventory, read_text, sha, shortlist   # noqa: E402

KS = (20, 50, 100, 150, 200, 300, 500)
K_GRID = (20, 50, 100, 150, 200, 300)
RECALL_MIN = 0.975
GRID = {"k": (10, 25, 50, 100), "p": (1, 2, 3), "b": (0.0, 0.25, 0.5, 1.0), "g": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)}
VEC = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.5, strip_accents="unicode", lowercase=True, dtype=np.float32)
COMPLETE_TOPS = (0, 20, 40, 50, 100)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def components(Xq, Xtr, Y, Cnorm, D, kmax):
    S = (Xq @ Xtr.T).toarray()
    kmax = min(kmax, S.shape[1] - 1)
    top = np.argpartition(-S, kmax, axis=1)[:, :kmax]
    topS = np.take_along_axis(S, top, 1)
    order = np.argsort(-topS, axis=1)
    top, topS = np.take_along_axis(top, order, 1), np.take_along_axis(topS, order, 1)
    cent = np.asarray(S @ Y) / Cnorm[None, :]
    desc = (Xq @ D.T).toarray()
    return top, topS, cent, desc


def knn_scores(top, topS, Ycsr, k, p, L):
    out = np.zeros((top.shape[0], L), dtype=np.float32)
    for i in range(top.shape[0]):
        w = np.clip(topS[i, :k], 0, None) ** p
        out[i] = np.asarray(Ycsr[top[i, :k]].T @ w).ravel()
    return out


def norm_max(M):
    m = M.max(1, keepdims=True); m[m <= 0] = 1.0
    return M / m


def positions(score):
    rank = np.argsort(-score, axis=1, kind="stable")
    pos = np.empty_like(rank); np.put_along_axis(pos, rank, np.arange(rank.shape[1])[None, :], 1)
    return pos


def evaluate(score, gold_idx, Ks=KS):
    pos = positions(score)
    n_gold = sum(len(g) for g in gold_idx)
    micro = {K: sum(int((pos[i, g] < K).sum()) for i, g in enumerate(gold_idx)) / n_gold for K in Ks}
    macro = {K: float(np.mean([(pos[i, g] < K).mean() for i, g in enumerate(gold_idx)])) for K in Ks}
    full = {K: float(np.mean([bool((pos[i, g] < K).all()) for i, g in enumerate(gold_idx)])) for K in Ks}
    rp = float(np.mean([(pos[i, g] < len(g)).sum() / len(g) for i, g in enumerate(gold_idx)]))
    return micro, macro, full, rp, pos


def micro_f1_topn(pos, gold_idx, n):
    tp = sum(int((pos[i, g] < n).sum()) for i, g in enumerate(gold_idx)); npred = n * len(gold_idx); ng = sum(len(g) for g in gold_idx)
    p, r = tp / npred, tp / ng
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


class Features:
    """--features word (the design: word 1-2-grams) | char (char_wb 3-5-grams) | word+char (both, stacked and re-normalised)."""

    def __init__(self, kind):
        self.kind = kind
        self.vecs = []
        if "word" in kind:
            self.vecs.append(TfidfVectorizer(stop_words=SPANISH_STOP, **VEC))
        if "char" in kind:
            self.vecs.append(TfidfVectorizer(analyzer="char_wb", **{k: v for k, v in VEC.items() if k != "ngram_range"}, ngram_range=(3, 5)))
        assert self.vecs, "--features must name word and/or char"

    def fit_transform(self, docs):
        for v in self.vecs:
            v.fit(docs)
        return self.transform(docs)

    def transform(self, docs):
        X = sp.hstack([v.transform(docs) for v in self.vecs]).tocsr() if len(self.vecs) > 1 else self.vecs[0].transform(docs)
        return normalize(X) if len(self.vecs) > 1 else X


def fit(train_ids, texts, D, ids, col, desc_text, features="word"):
    """TF-IDF on the given training documents; the label matrix, centroid norms and description vectors over the inventory."""
    L = len(ids)
    vec = Features(features)
    Xtr = vec.fit_transform([texts[i] for i in train_ids])
    rows, cols = [], []
    for r, i in enumerate(train_ids):
        for c in set(D.get(i, [])):
            if c in col:
                rows.append(r); cols.append(col[c])
    Y = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(train_ids), L))
    C = (Y.T @ Xtr).tocsr(); Cnorm = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); Cnorm[Cnorm <= 0] = np.inf
    Dm = normalize(vec.transform(desc_text))
    return vec, Xtr, Y, Cnorm, Dm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--inventory", required=True, help="stageA/inventory.json (build_inventory.py)")
    ap.add_argument("--data", required=True, help="output root: <data>/split_dev_v1, <data>/retrieval_v1"); ap.add_argument("--out-metrics", required=True)
    ap.add_argument("--features", default="word", choices=("word", "char", "word+char"),
                    help="TF-IDF features: word 1-2-grams (the design, default) | char_wb 3-5-grams | both (a scratch check 2026-10-29: macro recall@300 0.836 / 0.896 / 0.916 on ret_val)")
    a = ap.parse_args()
    data = Path(a.data)
    inv = read_inventory(a.inventory); ids = list(inv); L = len(ids); col = {c: j for j, c in enumerate(ids)}
    cat_members = category_members(ids)
    train_ids, dev_ids = doc_ids(a.raw, "train"), doc_ids(a.raw, "dev")
    Dtr, Ddev = read_D(a.raw, "train"), read_D(a.raw, "dev")
    texts = {i: read_text(a.raw, "train", i) for i in train_ids}; texts.update({i: read_text(a.raw, "dev", i) for i in dev_ids})
    # ---- frozen subsets
    order_tr = sorted(train_ids); random.Random(SEED).shuffle(order_tr)
    ret_val, fit_ids = order_tr[:100], sorted(order_tr[100:])
    order_dev = sorted(dev_ids); random.Random(SEED).shuffle(order_dev)
    screen_pool = order_dev
    sd = data / "split_dev_v1"; sd.mkdir(parents=True, exist_ok=True)
    (sd / "order.json").write_text(json.dumps({"seed": SEED, "rule": "sorted(ids); random.Random(seed).shuffle -- train: ret_val = order[:100], fit = the rest; dev: screen_pool = the whole order",
                                               "train_order": order_tr, "dev_order": order_dev}))
    (sd / "ret_val.txt").write_text("\n".join(ret_val) + "\n"); (sd / "screen_pool.txt").write_text("\n".join(screen_pool) + "\n")
    (sd / "BUILD.txt").write_text(f"DT-006 CodiEsp-D split_dev_v1, built {time.strftime('%Y-%m-%dT%H:%M:%S')} by retriever.py (sha256 {sha(__file__)})\n"
                                  f"ret_val = 100 TRAIN documents (sorted train ids, random.Random({SEED}).shuffle, order[:100]) held out from the retriever's fitting "
                                  f"(the grid, the K rule, the simple reference); the other {len(fit_ids)} train documents fit the ret_val retriever.\n"
                                  f"screen_pool = the 250 official dev documents in a seeded order (sorted dev ids, random.Random({SEED}).shuffle): the Stage B / C inputs, in this order.\n"
                                  f"test is never read here. Inventory: {a.inventory} (sha256 {sha(a.inventory)}, {L} codes).\n")
    (sd / "SHA256SUMS").write_text("".join(f"{sha(sd / f)}  {f}\n" for f in ("order.json", "ret_val.txt", "screen_pool.txt", "BUILD.txt")))
    log(f"subsets: ret_val {len(ret_val)} (train), fit {len(fit_ids)} (train), screen_pool {len(screen_pool)} (dev); inventory {L}")
    # ---- labels
    trc = Counter(c for i in fit_ids for c in set(Dtr.get(i, [])))
    stratum = {c: ("frequent" if trc[c] >= 50 else "few" if trc[c] >= 1 else "zero") for c in ids}
    desc_text = [inv[c] for c in ids]
    # ---- the ret_val retriever (400 fitting documents)
    t = time.time(); vec, Xtr, Y, Cnorm, Dm = fit(fit_ids, texts, Dtr, ids, col, desc_text, a.features)
    log(f"tfidf ({a.features}) fit on {len(fit_ids)} train docs: {Xtr.shape}, nnz {Xtr.nnz:,}, {time.time() - t:.0f}s; description vectors nnz {Dm.nnz:,}, empty {int((Dm.getnnz(1) == 0).sum())}")
    Xq = vec.transform([texts[i] for i in ret_val])
    comp_rv = components(Xq, Xtr, Y, Cnorm, Dm, max(GRID["k"]))
    gold_rv = [np.array([col[c] for c in set(Dtr[x]) if c in col]) for x in ret_val]
    top, topS, cent, desc = comp_rv; cent_n, desc_n = norm_max(cent), norm_max(desc)
    knn_cache = {(k, p): norm_max(knn_scores(top, topS, Y, k, p, L)) for k in GRID["k"] for p in GRID["p"]}
    fused = lambda kc, cn, dn, k, p, b, g: kc[(k, p)] + b * cn + g * dn
    res = []
    for k, p, b, g in itertools.product(GRID["k"], GRID["p"], GRID["b"], GRID["g"]):
        mi, ma, _, rp, _ = evaluate(fused(knn_cache, cent_n, desc_n, k, p, b, g), gold_rv, Ks=(100,))
        res.append(((mi[100], ma[100], rp), dict(k=k, p=p, b=b, g=g)))
    res.sort(key=lambda x: x[0], reverse=True)
    best = res[0][1]; log(f"best on ret_val: {best} micro recall@100 {res[0][0][0]:.4f} macro {res[0][0][1]:.4f} RP {res[0][0][2]:.4f}")
    # two-fold optimism check
    half = len(ret_val) // 2; folds = [np.arange(half), np.arange(half, len(ret_val))]
    twofold = []
    for tr_i, te_i in ((0, 1), (1, 0)):
        gi = [gold_rv[j] for j in folds[tr_i]]; gj = [gold_rv[j] for j in folds[te_i]]
        bb = max(itertools.product(GRID["k"], GRID["p"], GRID["b"], GRID["g"]),
                 key=lambda q: evaluate(fused(knn_cache, cent_n, desc_n, *q)[folds[tr_i]], gi, Ks=(100,))[0][100])
        r_te = evaluate(fused(knn_cache, cent_n, desc_n, *bb)[folds[te_i]], gj, Ks=(100,))[0][100]
        r_in = evaluate(fused(knn_cache, cent_n, desc_n, *bb)[folds[tr_i]], gi, Ks=(100,))[0][100]
        twofold.append({"tuned_on": tr_i, "params": dict(zip("kpbg", bb)), "recall100_in": round(r_in, 4), "recall100_out": round(r_te, 4)})
    log(f"two-fold: {twofold}")
    # ---- metrics at the chosen setting
    score = fused(knn_cache, cent_n, desc_n, **best)
    micro, macro, full, rp, pos = evaluate(score, gold_rv)
    f1s = {n: micro_f1_topn(pos, gold_rv, n) for n in range(1, 31)}
    n_best = max(f1s, key=lambda n: (f1s[n][0], -n))
    chosen_K = next((K for K in K_GRID if macro[K] >= RECALL_MIN), None)
    log(f"macro recall: {', '.join(f'@{K} {macro[K]:.4f}' for K in KS)}; K rule (macro >= {RECALL_MIN}): {chosen_K}")
    strat = {}
    for K in (100, 200, 300):
        for s in ("frequent", "few", "zero"):
            hit = tot = 0
            for i, g in enumerate(gold_rv):
                for j in g:
                    if stratum[ids[j]] == s:
                        tot += 1; hit += int(pos[i, j] < K)
            strat[f"{s}@{K}"] = {"recall": round(hit / tot, 4) if tot else None, "n_gold": tot}
    abl = {}
    for nm, Mx in (("knn_only", knn_cache[(best["k"], best["p"])]), ("centroid_only", cent_n), ("descriptor_only", desc_n)):
        mi_, ma_, _, rp_, _ = evaluate(Mx, gold_rv, Ks=(20, 100, 200, 300))
        abl[nm] = {"recall_micro": {str(k): round(v, 4) for k, v in mi_.items()}, "recall_macro": {str(k): round(v, 4) for k, v in ma_.items()}, "rp": round(rp_, 4)}
    # ---- category completion cost and recall per K and top-N (the shortlist rule) on ret_val
    rank_rv = np.argsort(-score, axis=1, kind="stable")
    completion = {}
    for K in K_GRID:
        for N in COMPLETE_TOPS:
            sizes, hit, tot, hit_m = [], 0, 0, []
            for i, g in enumerate(gold_rv):
                sl = {c for c, _ in shortlist([ids[j] for j in rank_rv[i, :K]], K, N, cat_members)}
                sizes.append(len(sl)); gc = {ids[j] for j in g}
                h = len(gc & sl); hit += h; tot += len(gc); hit_m.append(h / len(gc))
            completion[f"K{K}_top{N}"] = {"size_mean": round(float(np.mean(sizes)), 1), "size_p90": int(np.percentile(sizes, 90)), "size_max": int(max(sizes)),
                                          "recall_micro": round(hit / tot, 4), "recall_macro": round(float(np.mean(hit_m)), 4)}
    # ---- frozen candidate lists: ret_val from the 400-document fit; screen_pool from the SAME configuration refitted on all 500 train docs
    rd = data / "retrieval_v1"; rd.mkdir(parents=True, exist_ok=True)
    with open(rd / "ret_val_top500.jsonl", "w") as f:
        for i, x in enumerate(ret_val):
            o = rank_rv[i, :500]
            f.write(json.dumps({"doc_id": x, "ranked": [[ids[j], round(float(score[i, j]), 6)] for j in o]}) + "\n")
    t = time.time(); vec2, Xtr2, Y2, Cnorm2, Dm2 = fit(sorted(train_ids), texts, Dtr, ids, col, desc_text, a.features)
    log(f"tfidf refit on all {len(train_ids)} train docs: {Xtr2.shape}, {time.time() - t:.0f}s")
    Xq2 = vec2.transform([texts[i] for i in screen_pool])
    top2, topS2, cent2, desc2 = components(Xq2, Xtr2, Y2, Cnorm2, Dm2, max(GRID["k"]))
    kc2 = {(best["k"], best["p"]): norm_max(knn_scores(top2, topS2, Y2, best["k"], best["p"], L))}
    sc2 = fused(kc2, norm_max(cent2), norm_max(desc2), **best)
    gold_sp = [np.array([col[c] for c in set(Ddev[x]) if c in col]) for x in screen_pool]
    mi_sp, ma_sp, _, rp_sp, _ = evaluate(sc2, gold_sp)
    log(f"screen_pool (dev, 500-doc fit; descriptive, not for tuning): macro recall {', '.join(f'@{K} {ma_sp[K]:.4f}' for K in KS)}")
    with open(rd / "screen_pool_top500.jsonl", "w") as f:
        for i, x in enumerate(screen_pool):
            o = np.argsort(-sc2[i], kind="stable")[:500]
            f.write(json.dumps({"doc_id": x, "ranked": [[ids[j], round(float(sc2[i, j]), 6)] for j in o]}) + "\n")
    cfg = {"retriever": "retrieval_v1", "language": "es (the Spanish originals)", "features": a.features, "vectorizer": {k: (str(v) if k == "dtype" else v) for k, v in VEC.items()},
           "stop_words": f"bundled Spanish list ({len(SPANISH_STOP)} words, accent-stripped; codiesp_io.SPANISH_STOP)",
           "label_universe": f"the task inventory ({L} codes: {a.inventory}, sha256 {sha(a.inventory)})", "descriptor_text": "the CIE-10-ES Spanish description",
           "components": ["knn label voting (sum sim^p over top-k fitting docs)", "Rocchio centroid cosine", "description cosine"], "fusion": "per-doc max-normalised, weights (1, b, g)",
           "chosen": best, "grid": {k: list(v) for k, v in GRID.items()}, "selection": "micro recall@100 on ret_val, ties by macro recall@100 then R-Precision",
           "k_rule": {"grid": list(K_GRID), "min_macro_recall": RECALL_MIN, "chosen_K": chosen_K},
           "simple_reference": {"rule": "top-n of the fused ranking", "n": n_best, "micro_f1_ret_val": round(f1s[n_best][0], 4)},
           "fitted_on": {"ret_val_lists": f"{len(fit_ids)} train docs outside ret_val", "screen_pool_lists": f"all {len(train_ids)} train docs (same parameters)"},
           "script_sha256": sha(__file__), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (rd / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    (rd / "BUILD.txt").write_text("DT-006 CodiEsp-D retrieval_v1: frozen top-500 candidate lists for split_dev_v1/ret_val (train, held out) and screen_pool (dev); config.json holds every choice.\n")
    (rd / "SHA256SUMS").write_text("".join(f"{sha(rd / f)}  {f}\n" for f in ("config.json", "ret_val_top500.jsonl", "screen_pool_top500.jsonl", "BUILD.txt")))
    metrics = {"set": f"ret_val ({len(ret_val)} train docs held out from the {len(fit_ids)}-doc fit)", "chosen": best,
               "recall_micro": {str(k): round(v, 4) for k, v in micro.items()}, "recall_macro": {str(k): round(v, 4) for k, v in macro.items()},
               "all_gold_in_topK_frac": {str(k): round(v, 4) for k, v in full.items()}, "r_precision": round(rp, 4),
               "k_rule": {"grid": list(K_GRID), "min_macro_recall": RECALL_MIN, "chosen_K": chosen_K,
                          "note": "the smallest K in the grid with ret_val macro recall >= 0.975; null = no K in the grid meets it (the author decides)"},
               "simple_reference_topn": {str(n): {"micro_f1": round(v[0], 4), "p": round(v[1], 4), "r": round(v[2], 4)} for n, v in f1s.items()},
               "simple_reference_n": n_best, "simple_reference_micro_f1": round(f1s[n_best][0], 4),
               "stratified_recall": strat, "strata_sizes": dict(Counter(stratum.values())), "ablation": abl, "twofold_optimism": twofold,
               "category_completion_ret_val": completion,
               "screen_pool_descriptive": {"recall_micro": {str(k): round(v, 4) for k, v in mi_sp.items()}, "recall_macro": {str(k): round(v, 4) for k, v in ma_sp.items()}, "r_precision": round(rp_sp, 4),
                                           "note": "dev, from the 500-doc fit; reported for the retrieval ceiling of the screen inputs, not used for any choice"},
               "grid_top5": [{"recall100_micro": round(r[0][0], 4), "recall100_macro": round(r[0][1], 4), "rp": round(r[0][2], 4), **r[1]} for r in res[:5]],
               "config_sha256": sha(rd / "config.json")}
    Path(a.out_metrics).parent.mkdir(parents=True, exist_ok=True); Path(a.out_metrics).write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("simple_reference_topn", "category_completion_ret_val")}, indent=1))
    print(json.dumps({"category_completion_ret_val": completion}, indent=1))


if __name__ == "__main__":
    main()
