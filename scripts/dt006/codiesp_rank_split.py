#!/usr/bin/env python3
"""DT-006 §6b: the retriever's top-500 candidate lists for a NON-train CodiEsp split (test), from a fit on all 500 train documents with
retrieval_v1's chosen configuration -- the screen_pool rule (retriever.py: "screen_pool lists come from the same configuration refitted on
all 500 train documents"), applied to the official test split so the transfer evaluation's task read can use 250 fresh documents. No
leakage: test documents are never in any fit. Writes retrieval_v1/<split>_top500.jsonl (the screen_pool row format), <split>_pool.txt
(the ids, sorted), <split>_metrics.json (macro recall @100/300/500, descriptive), <split>_BUILD.txt, <split>_SHA256SUMS.

  $D/envs/dt005_cpu/bin/python -I scripts/dt006/codiesp_rank_split.py --raw $D/data/codiesp/raw --stagea $D/data/codiesp/stageA --split test
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp")); sys.path.insert(0, str(HERE.parent))
from codiesp_io import doc_ids, read_D, read_inventory, read_text, sha   # noqa: E402
from codiesp_pilot_rank_train import macro_recall, TOP                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--stagea", required=True); ap.add_argument("--split", default="test")
    a = ap.parse_args()
    assert a.split != "train", "train lists are the held-out ones (codiesp_pilot_rank_train.py)"
    import numpy as np
    import retriever as R
    S = Path(a.stagea); rd = S / "retrieval_v1"; cfg = json.loads((rd / "config.json").read_text())
    inv = read_inventory(S / "inventory.json"); ids = list(inv); L = len(ids); col = {c: j for j, c in enumerate(ids)}
    Dtr = read_D(a.raw, "train"); desc_text = [inv[c] for c in ids]; best, feats = cfg["chosen"], cfg.get("features", "word")
    train_ids = sorted(doc_ids(a.raw, "train")); qids = sorted(doc_ids(a.raw, a.split))
    assert not set(train_ids) & set(qids), "a query document is in the train split"
    t = time.time()
    texts = {i: read_text(a.raw, "train", i) for i in train_ids}
    vec, Xtr, Y, Cnorm, Dm = R.fit(train_ids, texts, Dtr, ids, col, desc_text, feats)
    Xq = vec.transform([read_text(a.raw, a.split, i) for i in qids])
    top, topS, cent, desc = R.components(Xq, Xtr, Y, Cnorm, Dm, max(R.GRID["k"]))
    sc = R.norm_max(R.knn_scores(top, topS, Y, best["k"], best["p"], L)) + best["b"] * R.norm_max(cent) + best["g"] * R.norm_max(desc)
    rows = [{"doc_id": d, "ranked": [[ids[j], round(float(sc[i, j]), 6)] for j in np.argsort(-sc[i], kind="stable")[:TOP]], "fold": -1} for i, d in enumerate(qids)]
    gold = {d: {c for c in set(cs) if c in col} for d, cs in read_D(a.raw, a.split).items()}
    with open(rd / f"{a.split}_top500.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"doc_id": r["doc_id"], "ranked": r["ranked"]}) + "\n")
    (rd / f"{a.split}_pool.txt").write_text("".join(d + "\n" for d in qids))
    met = {"split": a.split, "n_docs": len(qids), "fit": f"all {len(train_ids)} train documents, retrieval_v1 chosen configuration", "config": {"chosen": best, "features": feats, "config_sha256": sha(rd / "config.json")},
           "macro_recall": macro_recall(rows, gold)["pooled"], "script_sha256": sha(__file__), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (rd / f"{a.split}_metrics.json").write_text(json.dumps(met, indent=1))
    (rd / f"{a.split}_BUILD.txt").write_text(f"DT-006 §6b: top-500 candidate lists for the {a.split} split ({len(qids)} docs) from a fit on all {len(train_ids)} train docs "
                                             f"({best}, features {feats}); built {met['built_at']} by scripts/dt006/codiesp_rank_split.py (sha256 {met['script_sha256']}). No {a.split} document is in any fit.\n")
    (rd / f"{a.split}_SHA256SUMS").write_text("".join(f"{sha(rd / f)}  {f}\n" for f in (f"{a.split}_top500.jsonl", f"{a.split}_pool.txt", f"{a.split}_metrics.json", f"{a.split}_BUILD.txt")))
    print(f"[{time.strftime('%H:%M:%S')}] {len(qids)} {a.split} documents ranked in {time.time() - t:.0f}s; macro recall {met['macro_recall']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
