#!/usr/bin/env python3
"""W0.8: task-calibration reference rows -- the retriever alone as the prediction, scored with the paper's scorer.

For every test note the RT-003 retriever (linear+dense reciprocal-rank fusion, the arm that built the shortlists) is
re-run on the note text; the prediction is its top-k (k in --ks), the top-1000 and the category-completed shortlist
(the prompt's candidate block, reproduced here and checked against the stored spans.json). Each is scored exactly as
eval_student.py scores a student: mistill.metrics micro_f1 / macro_f1 / ranking_report (P@k, PSP@k with the stored
propensities) / head_tail_macro_f1. The recall of each list against gold is printed beside (the ceiling rows).

  python scripts/retriever_rows.py --data data/mimic4/dtk --retriever artifacts/RT-003/retriever \
      --encoder models/encoders/gte-large --out artifacts/REBUTTAL/W0.8/retriever_rows.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mimic_retriever import Retriever, read_note  # noqa: E402
from mistill.metrics import head_tail_macro_f1, macro_f1, micro_f1, ranking_report  # noqa: E402


def score(preds, golds, prop):
    mi, ma = micro_f1(preds, golds), macro_f1(preds, golds)
    out = {"micro_f1": mi["micro_f1"], "micro_p": mi["micro_p"], "micro_r": mi["micro_r"], "macro_f1": ma["macro_f1"],
           "mean_pred_len": float(np.mean([len(p) for p in preds]))}
    rk = ranking_report(preds, golds, prop["propensities"], ks=(8, 15))
    out.update({k: v for k, v in rk.items() if not k.startswith("per_instance")})
    out.update(head_tail_macro_f1(preds, golds, prop["train_counts"]))
    tp = sum(len(set(p) & set(g)) for p, g in zip(preds, golds)); ng = sum(len(set(g)) for g in golds)
    out["recall_pooled"] = tp / ng
    out["recall_mean"] = float(np.mean([len(set(p) & set(g)) / len(set(g)) for p, g in zip(preds, golds) if g]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--arm", default="linear+dense")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--complete-top", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    data = Path(args.data)
    rows = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    prop = json.loads((data / "propensities.json").read_text())
    retr = Retriever(Path(args.retriever), args.encoder, args.device)
    ks = [int(k) for k in args.ks.split(",")]
    lists = {f"top{k}": [] for k in ks}; lists["top%d" % args.topk] = []; lists["shortlist"] = []
    golds, n_match, n_notes, jac, ndiff = [], 0, 0, [], []
    for r in rows:
        ex = r["example_id"]
        note = read_note(data / ex)
        ranked = retr.rank(note, arms=(args.arm,))[args.arm]
        golds.append(list(r["gold"]))
        for k in ks:
            lists[f"top{k}"].append([retr.codes[int(i)] for i in ranked[:k]])
        lists["top%d" % args.topk].append([retr.codes[int(i)] for i in ranked[: args.topk]])
        short = [retr.codes[int(i)] for i in retr.shortlist(ranked, args.topk, complete=True, complete_top=args.complete_top)]
        lists["shortlist"].append(short)
        sp = json.loads((data / ex / "spans.json").read_text())
        stored = set(sp["code"].keys()) if isinstance(sp["code"], dict) else {c if isinstance(c, str) else c[0] for c in sp["code"]}
        n_match += int(stored == set(short)); n_notes += 1
        jac.append(len(stored & set(short)) / len(stored | set(short))); ndiff.append(len(stored ^ set(short)))
        if n_notes % 25 == 0:
            print(f"  {n_notes}/{len(rows)} notes", flush=True)
    print(f"{len(rows)} {args.split} notes; the re-run retriever reproduces the stored shortlist exactly on {n_match}/{n_notes} notes; "
          f"Jaccard with the stored list median {np.median(jac):.4f} (min {min(jac):.4f}); codes differing per note median {np.median(ndiff):.0f}, max {max(ndiff)}")
    res = {"split": args.split, "n": len(rows), "arm": args.arm, "shortlist_reproduced": [n_match, n_notes],
           "shortlist_jaccard": {"median": float(np.median(jac)), "min": float(min(jac))}, "codes_differing": {"median": float(np.median(ndiff)), "max": int(max(ndiff))}, "rows": {}}
    print(f"{'prediction':12s} {'len':>7s} {'micro-F1':>9s} {'micro-P':>8s} {'micro-R':>8s} {'macro-F1':>9s} {'P@8':>6s} {'P@15':>6s} {'PSP@8':>6s} {'PSP@15':>7s} {'recall':>7s}")
    for name, preds in lists.items():
        s = score(preds, golds, prop)
        res["rows"][name] = s
        print(f"{name:12s} {s['mean_pred_len']:7.1f} {s['micro_f1']:9.3f} {s['micro_p']:8.3f} {s['micro_r']:8.3f} {s['macro_f1']:9.3f} "
              f"{s.get('P@8', float('nan')):6.3f} {s.get('P@15', float('nan')):6.3f} {s.get('PSP@8', float('nan')):6.3f} {s.get('PSP@15', float('nan')):7.3f} {s['recall_pooled']:7.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
