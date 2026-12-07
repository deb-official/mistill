#!/usr/bin/env python3
"""DT-006 CodiEsp pilot: HELD-OUT candidate lists for the 500 TRAIN documents (the leakage fix, written before any pilot training).

The screen's retriever (scripts/dt005/codiesp/retriever.py) fits TF-IDF + kNN label voting on train documents; ranking a TRAIN
document with a retriever fitted on all 500 train documents would vote its own gold codes into its shortlist (the kNN self-match),
so the training prompts would carry a signal no dev / conf prompt carries. Rule: five folds over the frozen `split_dev_v1/order.json`
train order -- fold 0 = `ret_val` (order[:100]; its lists are the frozen `retrieval_v1/ret_val_top500.jsonl`, reused VERBATIM, not
recomputed), folds 1-4 = order[100:200], [200:300], [300:400], [400:500]; each block is ranked by a retriever fitted on the OTHER 400
train documents with the configuration of `retrieval_v1/config.json` (`chosen` k / p / b / g, `features`), through retriever.py's own
functions (fit, components, knn_scores, norm_max, the fusion rule). No document is ranked by a fit that contains it (asserted).

Outputs (beside the frozen lists; the frozen SHA256SUMS is not rewritten): `retrieval_v1/train_heldout_top500.jsonl` (the
screen_pool_top500.jsonl row format plus `fold`, in order.json train order), `train_heldout_pool.txt` (the 500 ids in that order: the
renderer's --pool-list), `train_heldout_metrics.json` (macro recall @100 / 300 / 500 per fold and pooled -- descriptive, the retrieval
ceiling of the training prompts), `train_heldout_BUILD.txt`, `train_heldout_SHA256SUMS`. Gold is read only for the recall numbers.
Public data, CPU only (the retriever's env: sklearn).

  $D/envs/dt005_cpu/bin/python -I scripts/dt006/codiesp_pilot_rank_train.py --raw $D/data/codiesp/raw --stagea $D/data/codiesp/stageA
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp"))
from codiesp_io import read_D, read_inventory, read_ranking, read_text, sha   # noqa: E402

N_FOLDS, BLOCK, TOP = 5, 100, 500
KS = (100, 300, 500)


def fold_blocks(train_order, n_folds=N_FOLDS, block=BLOCK):
    """The frozen train order cut into n_folds consecutive blocks; block 0 is ret_val (retriever.py: order[:100])."""
    assert len(train_order) == n_folds * block, f"expected {n_folds * block} train ids, got {len(train_order)}"
    assert len(set(train_order)) == len(train_order), "duplicate ids in the train order"
    return [list(train_order[i * block:(i + 1) * block]) for i in range(n_folds)]


def rank_heldout(blocks, ret_val_rows, fit_fn, rank_fn):
    """Rows {doc_id, ranked, fold} for every train document. Fold 0 = ret_val_rows verbatim (doc_id -> ranked, the frozen file);
    fold f >= 1 = rank_fn(fit_fn(the other blocks' ids, sorted), block f). fit_fn / rank_fn are injectable so the fold logic is
    testable without sklearn; the real pair is `real_retriever`."""
    assert set(ret_val_rows) == set(blocks[0]), "fold 0 must be exactly the ret_val documents"
    rows = [{"doc_id": d, "ranked": ret_val_rows[d], "fold": 0} for d in blocks[0]]
    for f in range(1, len(blocks)):
        block = blocks[f]
        fit_ids = sorted(d for g, b in enumerate(blocks) if g != f for d in b)
        assert not set(fit_ids) & set(block), f"fold {f}: a block document inside its own fit"
        model = fit_fn(fit_ids)
        ranked = rank_fn(model, block)
        assert len(ranked) == len(block)
        rows += [{"doc_id": d, "ranked": r, "fold": f} for d, r in zip(block, ranked)]
    return rows


def macro_recall(rows, gold, ks=KS):
    """Per fold and pooled: the mean over documents of |gold in top-K| / |gold| (documents without gold in the inventory skipped)."""
    out = {}
    for name, sel in [("pooled", rows)] + [(f"fold{f}", [r for r in rows if r["fold"] == f]) for f in sorted({r["fold"] for r in rows})]:
        vals = {K: [] for K in ks}; n = 0
        for r in sel:
            g = gold.get(r["doc_id"], set())
            if not g:
                continue
            n += 1; cands = [c for c, _ in r["ranked"]]
            for K in ks:
                vals[K].append(len(g & set(cands[:K])) / len(g))
        out[name] = {"n_docs": n, **{f"macro_recall@{K}": round(float(sum(v) / len(v)), 4) if v else None for K, v in vals.items()}}
    return out


def real_retriever(raw, inventory_path, cfg):
    """fit_fn / rank_fn over retriever.py with the frozen configuration (sklearn; cluster env)."""
    import numpy as np
    sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp"))
    import retriever as R
    inv = read_inventory(inventory_path); ids = list(inv); L = len(ids); col = {c: j for j, c in enumerate(ids)}
    Dtr = read_D(raw, "train"); desc_text = [inv[c] for c in ids]
    best, feats = cfg["chosen"], cfg.get("features", "word"); texts = {}
    text = lambda i: texts.setdefault(i, read_text(raw, "train", i))

    def fit_fn(fit_ids):
        return R.fit(fit_ids, {i: text(i) for i in fit_ids}, Dtr, ids, col, desc_text, feats)

    def rank_fn(model, qids):
        vec, Xtr, Y, Cnorm, Dm = model
        Xq = vec.transform([text(i) for i in qids])
        top, topS, cent, desc = R.components(Xq, Xtr, Y, Cnorm, Dm, max(R.GRID["k"]))      # as retriever.main: kmax = the grid's max
        sc = R.norm_max(R.knn_scores(top, topS, Y, best["k"], best["p"], L)) + best["b"] * R.norm_max(cent) + best["g"] * R.norm_max(desc)
        return [[[ids[j], round(float(sc[i, j]), 6)] for j in np.argsort(-sc[i], kind="stable")[:TOP]] for i in range(len(qids))]

    gold = {d: {c for c in set(cs) if c in col} for d, cs in Dtr.items()}
    return fit_fn, rank_fn, gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--stagea", required=True, help="data/codiesp/stageA (inventory.json, split_dev_v1, retrieval_v1)")
    a = ap.parse_args()
    S = Path(a.stagea); rd = S / "retrieval_v1"; sd = S / "split_dev_v1"
    order = json.loads((sd / "order.json").read_text())["train_order"]
    cfg = json.loads((rd / "config.json").read_text())
    ret_val = read_ranking(rd / "ret_val_top500.jsonl")
    blocks = fold_blocks(order)
    assert [l.strip() for l in (sd / "ret_val.txt").read_text().splitlines() if l.strip()] == blocks[0], "ret_val.txt is not order[:100]"
    t = time.time(); fit_fn, rank_fn, gold = real_retriever(a.raw, S / "inventory.json", cfg)
    rows = rank_heldout(blocks, ret_val, fit_fn, rank_fn)
    print(f"[{time.strftime('%H:%M:%S')}] {len(rows)} train documents ranked held-out in {time.time() - t:.0f}s ({cfg.get('features')}, {cfg['chosen']})")
    with open(rd / "train_heldout_top500.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (rd / "train_heldout_pool.txt").write_text("".join(d + "\n" for d in order))
    met = {"rule": "5-fold held-out lists over split_dev_v1 train order: fold 0 = ret_val (frozen ret_val_top500.jsonl verbatim), folds 1-4 = 100-doc blocks ranked by a fit on the other 400 train docs",
           "config": {"chosen": cfg["chosen"], "features": cfg.get("features"), "config_sha256": sha(rd / "config.json")},
           "ret_val_top500_sha256": sha(rd / "ret_val_top500.jsonl"), "macro_recall": macro_recall(rows, gold),
           "script_sha256": sha(__file__), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (rd / "train_heldout_metrics.json").write_text(json.dumps(met, indent=1))
    (rd / "train_heldout_BUILD.txt").write_text(f"DT-006 CodiEsp pilot: held-out top-500 candidate lists for the 500 train documents, built {met['built_at']} by "
                                                f"scripts/dt006/codiesp_pilot_rank_train.py (sha256 {met['script_sha256']}).\n{met['rule']}; the fits use "
                                                f"retrieval_v1/config.json's chosen parameters ({cfg['chosen']}, features {cfg.get('features')}).\n"
                                                "No train document is ranked by a fit that contains it. train_heldout_pool.txt = the 500 ids in order.json train order (the renderer's --pool-list).\n")
    (rd / "train_heldout_SHA256SUMS").write_text("".join(f"{sha(rd / f)}  {f}\n" for f in ("train_heldout_top500.jsonl", "train_heldout_pool.txt", "train_heldout_metrics.json", "train_heldout_BUILD.txt")))
    print(json.dumps(met["macro_recall"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
