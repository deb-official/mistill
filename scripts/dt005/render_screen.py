"""DT-005 screen: render a development batch of a label-set task (eurlex | wikiseealso) into the layout every consumer reads
(vllm_generate.py, attribute_heads.py, knockin_bins.py): <out>/manifest.jsonl, <out>/<example_id>/prompt.txt, <out>/candidates.json,
<out>/RENDER.json (the configuration and per-example statistics). Inputs are the frozen Stage-A products: the pool order, the
gold-free retrieval lists (top-K_MAX with scores) and, for EURLEX, the taxonomy snapshot. Candidates = the top-K of the ranking
(shown alphabetically by the adapter); the document follows the declared context policy and is truncated at --doc-tokens Qwen3
tokens at a whitespace boundary with an explicit "[... truncated]" marker -- nothing is cut silently, every cut is counted.
Gold = the example's labels as candidate surfaces (EURLEX: EuroVoc titles; Wikipedia: article titles, the article itself
excluded); gold outside the candidate list stays gold (the retrieval ceiling is reported, never hidden). Public data.

  python scripts/dt005/render_screen.py --task wikiseealso --pool $D/data/wikiseealso/screen_v1 --rep title --k 200 --doc-tokens 1500 \
      --offset 0 --n 50 --tok $D/models/Qwen3-14B --out $D/data/wikiseealso/screen/b0

DT-006 `codiesp` (CodiEsp-D): the shortlist = the retriever's top-K plus category completion of the top-N (scripts/dt005/codiesp/
codiesp_io.shortlist, the clinical rule), shuffled per example with the clinical renderer's seed; candidates carry the Spanish
description (shown as "CODE — description"); the document = the Spanish case text; gold = the D codes (uppercase) as {codes, titles};
the task inventory is copied into the batch (inventory.json: the extractor's codes and the parser's valid set).

  python scripts/dt005/render_screen.py --task codiesp --raw $D/data/codiesp/raw --source-split dev --pool-list $D/data/codiesp/stageA/split_dev_v1/screen_pool.txt \
      --ranking $D/data/codiesp/stageA/retrieval_v1/screen_pool_top500.jsonl --inventory $D/data/codiesp/stageA/inventory.json --k 500 --complete-top 50 \
      --doc-tokens 3000 --offset 0 --n 50 --tok $D/models/Qwen3-14B --out $D/data/codiesp/screen/b0
"""
import argparse, gzip, hashlib, json, re, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import get_task   # noqa: E402

TRUNC = "\n[... truncated]"


def read_jsonl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def safe_id(prefix, i, raw):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw)[:40].strip("_")
    return f"{prefix}{i:05d}_{slug}"


def truncate(tok, text, n):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) <= n:
        return text, len(enc["input_ids"]), len(enc["input_ids"]), False
    cut = enc["offset_mapping"][n - 1][1]
    sp = text.rfind(" ", 0, cut); nl = text.rfind("\n", 0, cut)
    cut = max(sp, nl) if max(sp, nl) > cut * 0.9 else cut
    return text[:cut].rstrip() + TRUNC, len(enc["input_ids"]), n, True


def eurlex_rows(args):
    raw = Path(args.raw)
    titles = {r["id"]: r["title"] for r in read_jsonl(raw / "eurovoc_concepts.jsonl")}
    docs = {r["celex_id"]: r for r in read_jsonl(raw / f"{args.source_split}.jsonl")}
    order = [l.strip() for l in Path(args.pool_list).read_text().splitlines() if l.strip()]
    rank = {r["celex_id"]: r["ranked"] for r in read_jsonl(args.ranking)}
    taxo = json.loads(Path(args.taxonomy).read_text()) if args.taxonomy else {}
    taxo = taxo.get("concepts", taxo)
    for i, cid in enumerate(order[args.offset:args.offset + args.n], start=args.offset):
        d = docs[cid]
        text = "\n".join([d["header"], d["recitals"]] + list(d["main_body"]))          # the declared policy: attachments dropped
        cands = []
        for lid, score in rank[cid][:args.k]:
            t = taxo.get(str(lid), {})
            cands.append({"surface": titles[str(lid)], "id": str(lid), "score": score, "broader": list(t.get("broader", [])),
                          "mt": sorted(t.get("microthesauri", []))})
        gold = {"ids": list(d["eurovoc_concepts"]), "titles": [titles[g] for g in d["eurovoc_concepts"]]}
        yield safe_id("eu", i, cid), {"source_id": cid, "document_type": d.get("document_type")}, text, cands, gold


def wiki_rows(args):
    pool = Path(args.pool)
    labels = read_jsonl(pool / "labels_trnlead.jsonl.gz")
    title_of = {l["idx"]: l["title"] for l in labels}
    qs = read_jsonl(pool / "queries_screen_pool.jsonl.gz")
    rank = {r["uid"]: r["ranked"] for r in read_jsonl(pool / f"retrieval_{args.rep}_screen_pool_top1000.jsonl.gz")}
    for i, q in enumerate(qs[args.offset:args.offset + args.n], start=args.offset):
        cands, seen = [], set()
        fold = (lambda x: " ".join(x.casefold().split())) if args.task == "wikiseealso_v2" else (lambda x: x)   # v2: case-variant duplicates
        for li, score in rank[q["uid"]]:
            t = title_of[li]
            if fold(t) == fold(q["title"]) or fold(t) in seen:
                continue
            seen.add(fold(t)); cands.append({"surface": t, "id": str(li), "score": score})
            if len(cands) == args.k:
                break
        gold_titles = [t for t in q["gold_titles"] if t != q["title"]]
        gold = {"ids": [str(g) for g in q["gold_ind"] if title_of[g] != q["title"]], "titles": gold_titles}
        text = f"Title: {q['title']}\n\n{q['content'].strip()}"
        yield safe_id("wk", i, q["uid"]), {"source_id": q["uid"]}, text, cands, gold


def codiesp_rows(args):
    """CodiEsp-D: --raw (data/codiesp/raw), --source-split (dev), --pool-list (split_dev_v1/screen_pool.txt), --ranking
    (retrieval_v1/screen_pool_top500.jsonl), --inventory (stageA/inventory.json), --k, --complete-top. The shortlist order is the
    clinical renderer's seeded shuffle (seed 0, per doc id); `rank` = the retrieval rank (None for a completed sibling). --lang (default
    es) picks the case text only: en reads the organisers' text_files_en; the shortlist comes from --ranking, so an English batch rendered
    from the Spanish ranking keeps identical candidates (DT-006 §6c item 3)."""
    sys.path.insert(0, str(HERE.parent / "codiesp"))
    from codiesp_io import category_members, example_shuffle, read_D, read_inventory, read_ranking, read_text, shortlist   # noqa: E402
    assert args.raw and args.pool_list and args.ranking and args.inventory and args.complete_top is not None, "codiesp needs --raw --pool-list --ranking --inventory --complete-top"
    inv = read_inventory(args.inventory); cat = category_members(inv)
    gold_all = read_D(args.raw, args.source_split)
    order = [l.strip() for l in Path(args.pool_list).read_text().splitlines() if l.strip()]
    rank = read_ranking(args.ranking); lang = getattr(args, "lang", "es") or "es"
    for i, di in enumerate(order[args.offset:args.offset + args.n], start=args.offset):
        rk = [c for c, _ in rank[di]]; score = {c: s for c, s in rank[di]}
        cands = example_shuffle([{"surface": c, "desc": inv[c], "rank": r, "score": score.get(c), "completed": r is None}
                                 for c, r in shortlist(rk, args.k, args.complete_top, cat)], di, args.seed)
        gold_codes = sorted(set(gold_all.get(di, [])))
        yield safe_id("ce", i, di), {"source_id": di, "language": lang}, read_text(args.raw, args.source_split, di, lang=lang), cands, {"codes": gold_codes, "titles": gold_codes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("eurlex", "eurlex_v2", "wikiseealso", "wikiseealso_v2", "codiesp"))
    ap.add_argument("--out", required=True); ap.add_argument("--tok", required=True)
    ap.add_argument("--k", type=int, required=True); ap.add_argument("--doc-tokens", type=int, required=True)
    ap.add_argument("--offset", type=int, default=0); ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--split-label", default="dev", help="the manifest split field (vllm_generate --split)")
    ap.add_argument("--prompt-version", default="", help="a registered instruction version (default: the task's)")
    # eurlex (and codiesp: --raw --source-split --pool-list --ranking)
    ap.add_argument("--raw", default=""); ap.add_argument("--source-split", default="dev"); ap.add_argument("--pool-list", default="")
    ap.add_argument("--ranking", default=""); ap.add_argument("--taxonomy", default="")
    # wikiseealso
    ap.add_argument("--pool", default=""); ap.add_argument("--rep", default="title")
    # codiesp
    ap.add_argument("--inventory", default="", help="codiesp: stageA/inventory.json (copied into the batch)")
    ap.add_argument("--complete-top", type=int, default=None, help="codiesp: category completion of the top-N retrieved codes (0 = none)")
    ap.add_argument("--seed", type=int, default=0, help="codiesp: the per-example shortlist shuffle seed (the clinical renderer's)")
    ap.add_argument("--lang", default="es", choices=("es", "en"), help="codiesp: the case text's language (en = text_files_en, the organisers' translation; the shortlist is --ranking's either way)")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    task = get_task(args.task)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = eurlex_rows(args) if args.task.startswith("eurlex") else codiesp_rows(args) if args.task == "codiesp" else wiki_rows(args)
    if args.task == "codiesp":
        shutil.copyfile(args.inventory, out / "inventory.json")
    man, store, stats = [], {}, []
    for ex, meta, text, cands, gold in rows:
        doc, n_doc, n_kept, cut = truncate(tok, text, args.doc_tokens)
        shown = cands if args.task == "codiesp" else [c["surface"] for c in cands]           # codiesp: dicts (code + description)
        prompt, spans = task.build_prompt({"candidates": shown, "document": doc, "prompt_version": args.prompt_version or None})
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        n_prompt = len(tok(chat, add_special_tokens=False).input_ids)
        (out / ex).mkdir(exist_ok=True); (out / ex / "prompt.txt").write_text(prompt)
        store[ex] = cands
        surf = {c["surface"].casefold() for c in cands}
        g_in = sum(1 for t in gold["titles"] if t.casefold() in surf)
        man.append({"example_id": ex, "split": args.split_label, "set": out.name, "gold": gold, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), **meta})
        stats.append({"example_id": ex, "n_prompt_tokens": n_prompt, "n_doc_tokens": n_doc, "n_doc_kept": n_kept, "truncated": cut,
                      "n_candidates": len(cands), "n_gold": len(gold["titles"]), "gold_in_candidates": g_in})
    (out / "manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in man))
    (out / "candidates.json").write_text(json.dumps({"version": f"{args.task}-render-v1", "examples": store}, ensure_ascii=False))
    pt = sorted(s["n_prompt_tokens"] for s in stats)
    summ = {"task": args.task, "config": {k: v for k, v in vars(args).items()}, **({"lang": args.lang} if args.task == "codiesp" else {}), "n": len(stats), "prompt_version": args.prompt_version or task.cfg.prompt_version,
            "adapter": task.cfg.adapter, "prompt_tokens_p50": pt[len(pt) // 2], "prompt_tokens_max": pt[-1],
            "truncated": sum(s["truncated"] for s in stats), "gold_total": sum(s["n_gold"] for s in stats),
            "gold_in_candidates": sum(s["gold_in_candidates"] for s in stats), "per_example": stats}
    (out / "RENDER.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_example"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
