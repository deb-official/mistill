"""Build a MIMIC set with a retrieved, category-completed shortlist as the candidate block.

History. This script first built TR-005d (2026-08-30): gte-large zero-shot at K=2000, never
generated, but it left the recall curve that showed a zero-shot encoder does not reach a
usable ceiling (0.48 @500). It now serves the distillation corpus (DT-000 §0.0) from a
retriever chosen by the RT-003 bake-off (`scripts/mimic_retriever.py`).

What it guarantees:
  * the prompt format is byte-identical to the full-inventory arm (`build_prompt`), so
    `spans_from_prompt`, the event extractor and the bucket machinery apply unchanged;
  * the shortlist is a deterministic function of (retriever, arm, K, completion) and the
    note -- the same construction at train, validation and test;
  * retriever recall is recorded per example and summarised, both against all gold and
    against the gold the retriever surfaced, so the ceiling is never inferred later;
  * the line order is shuffled with a per-example seed (ontology order would be a positional
    cue), reproducible regardless of processing order.

Input set: `manifest.jsonl` + per-example `note.txt` (DT corpus) or `prompt.txt` (TR-006, the
note is cut out of the full-inventory prompt). Output: the same manifest with retrieval
fields added, `prompt.txt` + `spans.json` per example, `note.txt` carried over, the full
inventory (for scoring), and `retrieval.json`.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mistill.prompts import build_prompt  # noqa: E402
from mimic_retriever import CATEGORY_LEN, Retriever, log, read_note  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="set to derive from (manifest + note.txt or prompt.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--retriever", required=True, help="retriever dir from mimic_retriever.py train")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--arm", default="linear+dense", help="retriever arm (see mimic_retriever.ARMS)")
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--complete-top", type=int, default=200, help="add siblings of the top-N retrieved codes (0 = none, -1 = all)")
    ap.add_argument("--arm-filter", default="", help="only manifest examples of this arm (nodx/full)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    retr = Retriever(args.retriever, args.encoder, device)
    inventory = json.loads((src / "inventory.json").read_text())
    assert [c for c, _ in inventory] == retr.codes, "retriever label order != source inventory"
    manifest = [json.loads(l) for l in (src / "manifest.jsonl").read_text().splitlines()]
    if args.arm_filter:
        manifest = [m for m in manifest if m.get("arm", "nodx") == args.arm_filter]
    log(f"{len(manifest)} examples from {src}; arm {args.arm}, K={args.topk}, completion of top-{args.complete_top}")

    new_manifest, sizes = [], []
    for m in manifest:
        ex = m["example_id"]
        note = read_note(src / ex)
        ranked = retr.rank(note, arms=(args.arm,))[args.arm]
        idx = retr.shortlist(ranked, args.topk, complete=args.complete_top != 0, complete_top=None if args.complete_top < 0 else args.complete_top)
        short = [inventory[i] for i in idx]
        gold = set(m["gold"])
        got = gold & {c for c, _ in short}
        # per-example seed: reproducible whatever the processing order
        rs = random.Random(int(hashlib.sha256(f"{args.seed}:{ex}".encode()).hexdigest()[:8], 16))
        rs.shuffle(short)
        prompt, spans = build_prompt(short, note)
        d = out / ex
        d.mkdir(exist_ok=True)
        (d / "prompt.txt").write_text(prompt)
        (d / "spans.json").write_text(json.dumps(spans))
        (d / "note.txt").write_text(note)
        sizes.append(len(short))
        new_manifest.append({**m, "n_candidates": len(short), "prompt_chars": len(prompt),
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                             "gold_retrieved": sorted(got), "gold_in_shortlist": len(got),
                             "retriever_recall": round(len(got) / max(len(gold), 1), 4),
                             "shortlist_topk": args.topk, "shortlist_arm": args.arm,
                             "category_completed_top": args.complete_top,
                             "n_gold_categories": len({c[:CATEGORY_LEN] for c in gold})})
    (out / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in new_manifest))
    (out / "inventory.json").write_text(json.dumps(inventory))
    macro = sum(x["retriever_recall"] for x in new_manifest) / len(new_manifest)
    micro = sum(x["gold_in_shortlist"] for x in new_manifest) / sum(x["n_gold"] for x in new_manifest)
    meta = {"src": str(src), "retriever": str(args.retriever), "retriever_meta": retr.meta, "arm": args.arm,
            "topk": args.topk, "category_completed_top": args.complete_top, "seed": args.seed,
            "n_examples": len(new_manifest), "macro_recall": round(macro, 4), "micro_recall": round(micro, 4),
            "shortlist_size": [min(sizes), round(sum(sizes) / len(sizes), 1), max(sizes)],
            "prompt_chars": [min(x["prompt_chars"] for x in new_manifest), max(x["prompt_chars"] for x in new_manifest)],
            "by_split": {}}
    for split in sorted({x.get("split", "all") for x in new_manifest}):
        xs = [x for x in new_manifest if x.get("split", "all") == split]
        meta["by_split"][split] = {"n": len(xs),
                                   "macro_recall": round(sum(x["retriever_recall"] for x in xs) / len(xs), 4),
                                   "micro_recall": round(sum(x["gold_in_shortlist"] for x in xs) / sum(x["n_gold"] for x in xs), 4)}
    (out / "retrieval.json").write_text(json.dumps(meta, indent=2))
    log(f"built {len(new_manifest)} prompts: recall macro {macro:.3f} micro {micro:.3f}; "
        f"shortlist {meta['shortlist_size']}; prompt {meta['prompt_chars'][0]:,}-{meta['prompt_chars'][1]:,} chars "
        f"(~{meta['prompt_chars'][0] // 4:,}-{meta['prompt_chars'][1] // 4:,} tokens)")
    for s, v in meta["by_split"].items():
        log(f"  {s}: n {v['n']} recall macro {v['macro_recall']:.3f} micro {v['micro_recall']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
