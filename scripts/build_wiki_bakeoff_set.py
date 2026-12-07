"""Build the Pilot-B input set: Wikipedia See-Also retriever bake-off.

Pilot B decides whether the Wiki arm is viable at all. The chosen presentation is
dense-retriever -> top-K in context, but the retriever was never selected: the measured
lexical floor is BM25-over-titles recall@2000 = 0.21. If no encoder clears
recall@1000 >= 0.95, the Wiki Phase-1 claim must be rescoped or the dataset demoted.

A confound this build removes: `lbl.json` ships every label with `content: ""`, so a
titles-only corpus is not a property of the task, it is a property of the file. Labels
are themselves Wikipedia articles, so their text is recoverable from trn/tst. Both
label representations are emitted and the bake-off scores each:

  title      the bare title string          (what BM25 saw)
  enriched   title + article lead paragraph (recovered here)

CPU-only, streaming, deterministic. Only the built subset is staged to the cluster.
"""
import argparse, gzip, json, random
from pathlib import Path

SEED = 0
N_QUERIES = 2000
LEAD_CHARS = 240        # label-side lead paragraph
QUERY_CHARS = 2000      # query-side article text


def demojibake(s: str) -> str:
    """These files are UTF-8 that was decoded as latin-1 somewhere upstream."""
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def as_list(v):
    """`target_ind` is a list in these files, but a repr string in some releases."""
    return v if isinstance(v, list) else json.loads(v)


def stream(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="LF-WikiSeeAlso-320K directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # --- label inventory: line order defines target_ind ---
    labels = [{"idx": i, "uid": r["uid"], "title": demojibake(r["title"])}
              for i, r in enumerate(stream(raw / "lbl.json"))]
    by_uid = {l["uid"]: l for l in labels}
    print(f"labels: {len(labels):,}")

    # --- recover label text from the article corpora ---
    for split in ("trn.json", "tst.json"):
        for rec in stream(raw / split):
            lab = by_uid.get(rec["uid"])
            if lab is not None and "lead" not in lab:
                lead = demojibake(rec.get("content", "")).strip()
                if lead:
                    lab["lead"] = " ".join(lead[:LEAD_CHARS].split())
    n_enriched = sum("lead" in l for l in labels)
    print(f"label text recovered: {n_enriched:,}/{len(labels):,} "
          f"({n_enriched / len(labels) * 100:.1f}%)")

    # --- test queries with at least one gold label ---
    pool = [r for r in stream(raw / "tst.json") if as_list(r["target_ind"])]
    print(f"test articles with >=1 gold: {len(pool):,}")
    picks = rng.sample(pool, min(N_QUERIES, len(pool)))

    with gzip.open(out / "queries.jsonl.gz", "wt", encoding="utf-8") as fh:
        n_gold = []
        for r in picks:
            gold = as_list(r["target_ind"])
            n_gold.append(len(gold))
            fh.write(json.dumps({
                "uid": r["uid"],
                "title": demojibake(r["title"]),
                "content": " ".join(demojibake(r["content"])[:QUERY_CHARS].split()),
                "gold_ind": gold,
            }) + "\n")

    with gzip.open(out / "labels.jsonl.gz", "wt", encoding="utf-8") as fh:
        for l in labels:
            fh.write(json.dumps({"idx": l["idx"], "uid": l["uid"],
                                 "title": l["title"], "lead": l.get("lead", "")}) + "\n")

    meta = {"seed": SEED, "n_labels": len(labels), "n_queries": len(picks),
            "n_labels_enriched": n_enriched, "lead_chars": LEAD_CHARS,
            "query_chars": QUERY_CHARS,
            "gold_per_query": {"min": min(n_gold), "max": max(n_gold),
                               "mean": round(sum(n_gold) / len(n_gold), 2)}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {len(picks):,} queries, {len(labels):,} labels to {out}")
    print(f"  gold/query: {meta['gold_per_query']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
