"""DT-005 screen: apply the FROZEN K rule (record §1.2) to the Wikipedia retrieval on `ret_val` -- no model run, no screen input.
Rule: per label representation, the smallest K in GRID whose ret_val recall (per-query macro mean, the RT-002 definition) is
>= 0.975; if none, the largest K whose candidate block ("- <title>\\n" per candidate, Qwen3 tokens) costs <= 2,000 tokens at the
90th percentile over ret_val. The representation is the one with the higher recall at its K (ties -> `title`, no feature access).
Writes <data>/K_CHOICE.json and prints it.

  python scripts/dt005/wiki/choose_k.py --data $D/data/wikiseealso/screen_v1 --tok $D/models/Qwen3-14B
"""
import argparse, gzip, json
from pathlib import Path

GRID = (20, 50, 100, 150, 200, 300)
RECALL_MIN, BLOCK_P90_MAX = 0.975, 2000


def read_gz(p):
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--tok", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    data = Path(args.data)
    res = json.loads((data / "retrieval_results.json").read_text())
    title_of = {l["idx"]: l["title"] for l in read_gz(data / "labels_trnlead.jsonl.gz")}
    qs = {q["uid"]: q for q in read_gz(data / "queries_ret_val.jsonl.gz")}
    cost = {}
    choice = {}
    for rep in res["reps"]:
        rec = res["reps"][rep]["ret_val"]["recall"]
        ranked = read_gz(data / f"retrieval_{rep}_ret_val_top1000.jsonl.gz")
        blocks = {K: [] for K in GRID}
        for r in ranked:
            own = qs[r["uid"]]["title"]
            titles = [title_of[i] for i, _ in r["ranked"] if title_of[i] != own][: max(GRID)]
            ntok = [len(tok(f"- {t}\n", add_special_tokens=False).input_ids) for t in titles]
            for K in GRID:
                blocks[K].append(sum(ntok[:K]))
        p90 = {K: sorted(v)[int(0.9 * len(v))] for K, v in blocks.items()}
        cost[rep] = p90
        meet = [K for K in GRID if rec[f"@{K}"] >= RECALL_MIN]
        if meet:
            K, why = min(meet), f"smallest K with recall >= {RECALL_MIN}"
        else:
            ok = [K for K in GRID if p90[K] <= BLOCK_P90_MAX]
            K, why = (max(ok), f"no K reaches {RECALL_MIN}; largest K with block p90 <= {BLOCK_P90_MAX}") if ok else (min(GRID), "no K fits the block budget; the smallest K")
        choice[rep] = {"K": K, "recall_at_K": rec[f"@{K}"], "why": why, "block_p90_tokens": p90, "recall": {f"@{k}": rec[f"@{k}"] for k in GRID}}
    best = max(choice, key=lambda r: (choice[r]["recall_at_K"], r == "title"))
    out = {"rule": {"grid": GRID, "recall_min": RECALL_MIN, "block_p90_max": BLOCK_P90_MAX, "recall": "per-query macro mean on ret_val"},
           "per_rep": choice, "chosen": {"rep": best, "K": choice[best]["K"], "recall_at_K": choice[best]["recall_at_K"]}}
    (data / "K_CHOICE.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
