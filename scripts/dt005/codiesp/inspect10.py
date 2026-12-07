"""DT-006 CodiEsp-D Stage A: the ten-document inspection for the AUTHOR -- the first ten screen_pool documents rendered exactly as
the screen's prompts will be (the adapter's prompt: the shortlist = retriever top-K plus category completion of the top-N, the
renderer's seeded shuffle, the Spanish case text, the instructions), each followed by an inspection block: the gold codes with
their retrieval rank and shortlist membership, same-category pairs among the gold, and the non-gold shortlist codes that share a
category with a gold code (the alternatives a coder weighs). Written to --out (the prompts hold clinical case text: a file for the
author, never printed); only aggregate counts are printed and written to <out>.summary.json. Public data, CPU only.

  python -I scripts/dt005/codiesp/inspect10.py --raw data/codiesp/raw --data data/codiesp/stageA --inventory data/codiesp/stageA/inventory.json \
      --k 300 --complete-top 50 --out data/codiesp/stageA/inspect10_prompts.txt [--tokenizer <tokenizer.json>]
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[3] / "src"))
from codiesp_io import category_members, example_shuffle, read_D, read_inventory, read_ranking, read_text, shortlist   # noqa: E402
from mistill.tasks import get_task                                                                                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--data", required=True, help="stageA root (split_dev_v1, retrieval_v1)")
    ap.add_argument("--inventory", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, required=True, help="the shortlist's retrieval depth (the K rule's choice, or the author's)")
    ap.add_argument("--complete-top", type=int, required=True, help="category completion of the top-N retrieved codes (clinical: 200 of 1000)")
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--seed", type=int, default=0, help="the renderer's shuffle seed")
    ap.add_argument("--tokenizer", default="", help="a Qwen3 tokenizer.json (optional: prompt token counts)")
    a = ap.parse_args()
    task = get_task("codiesp")
    inv = read_inventory(a.inventory); cat = category_members(inv)
    gold_all = read_D(a.raw, "dev")
    pool = Path(a.data, "split_dev_v1", "screen_pool.txt").read_text().split()[: a.n]
    ranked = read_ranking(Path(a.data, "retrieval_v1", "screen_pool_top500.jsonl"))
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    rel = task.relation
    out, agg, per = [], Counter(), []
    for di in pool:
        rk = [c for c, _ in ranked[di]]; rank_of = {c: r for r, c in enumerate(rk, 1)}
        sl = shortlist(rk, a.k, a.complete_top, cat)
        cands = example_shuffle([{"surface": c, "desc": inv[c], "rank": r, "completed": r is None} for c, r in sl], di, a.seed)
        prompt, _ = task.build_prompt({"candidates": cands, "document": read_text(a.raw, "dev", di)})
        gold = sorted(set(gold_all.get(di, []))); in_sl = {c for c, _ in sl}
        g_rows = [f"  {g}  rank {rank_of.get(g, '>500')}  {'in shortlist' + (' (completed)' if g in in_sl and rank_of.get(g, 10**9) > a.k else '') if g in in_sl else 'MISSING'}  — {inv.get(g, '')}" for g in gold]
        pairs = [(x, y, rel(x, y)) for i, x in enumerate(gold) for y in gold[i + 1:] if rel(x, y)]
        alts = [(g, c, rel(g, c)) for g in gold for c in in_sl if c not in gold and rel(g, c)]
        ntok = len(tok.encode(prompt, add_special_tokens=False).ids) if tok else None
        out += [f"{'=' * 100}\nDOC {di}  shortlist {len(sl)} codes (K = {a.k}, completion of the top-{a.complete_top}; {sum(1 for _, r in sl if r is None)} completed)"
                f"{f'; prompt {ntok} tokens' if ntok else ''}; {len(prompt)} chars\n{'=' * 100}\n", prompt,
                f"\n{'-' * 100}\nINSPECTION (not part of the prompt)\nGold ({len(gold)}; {sum(g in in_sl for g in gold)} in the shortlist):\n" + "\n".join(g_rows),
                "Same-category gold pairs: " + ("; ".join(f"{x} / {y} ({r})" for x, y, r in pairs) if pairs else "none"),
                f"Non-gold shortlist codes in a gold code's category ({len(alts)}): " + ("; ".join(f"{g} ~ {c} ({r})" for g, c, r in alts[:12]) + (" ..." if len(alts) > 12 else "") if alts else "none") + "\n"]
        agg["docs"] += 1; agg["gold"] += len(gold); agg["gold_in_shortlist"] += sum(g in in_sl for g in gold); agg["gold_pairs_same_category"] += len(pairs)
        agg["docs_with_same_category_gold_pair"] += bool(pairs); agg["nongold_alternatives"] += len(alts); agg["docs_with_alternative"] += bool(alts)
        per.append({"doc_id": di, "shortlist": len(sl), "completed": sum(1 for _, r in sl if r is None), "gold": len(gold), "gold_in_shortlist": sum(g in in_sl for g in gold),
                    "prompt_chars": len(prompt), "prompt_tokens": ntok, "same_category_gold_pairs": len(pairs), "nongold_alternatives": len(alts)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out), encoding="utf-8")
    summ = {"k": a.k, "complete_top": a.complete_top, "seed": a.seed, "aggregate": dict(agg), "per_doc": per,
            "shortlist_mean": round(sum(p["shortlist"] for p in per) / len(per), 1), "prompt_chars_mean": round(sum(p["prompt_chars"] for p in per) / len(per)),
            "prompt_tokens_mean": (round(sum(p["prompt_tokens"] for p in per) / len(per)) if tok else None)}
    Path(str(a.out) + ".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_doc"}, indent=1))
    print(f"ten prompts written to {a.out} (for the author; clinical case text inside)")


if __name__ == "__main__":
    main()
