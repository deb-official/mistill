"""DT-005 EURLEX Stage A: the data card and the Qwen3 token costs. Split sizes, labels / document, observed label counts per
split (test: counts only, never scored), the frequency strata (train counts: frequent > 50, few 1..50, zero 0 -- the paper's
746 / 3,362 / 163), document_type mix, descriptor uniqueness / length; per-field token percentiles (dev, all; train, a seeded
2,000 sample), the placeholder frequency, truncation counts for the declared context policy at N in {2k, 3k, 4k}, and the
full-inventory cost ("- <title>" per line). Public data, CPU only.

  python -I data_card.py --raw <eurlex57k/raw> --tokenizer <models/Qwen3-14B/tokenizer.json> --out <artifacts/DT-005/eurlex/data_card.json>
"""
import argparse, json, random, re
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

SEED = 20261027
PLACEHOLDER = re.compile(r">[A-Z][A-Z0-9 =._-]*>")


def pct(v):
    v = np.asarray(v)
    return {"p50": int(np.percentile(v, 50)), "p90": int(np.percentile(v, 90)), "p99": int(np.percentile(v, 99)), "max": int(v.max()), "mean": round(float(v.mean()), 1)}


def fields(r):
    return {"title": r["title"].strip(), "header": r["header"], "recitals": r["recitals"], "main_body": "\n".join(r["main_body"]), "attachments": r["attachments"]}


def policy_text(r):
    """The proposed context: header, recitals, main body in document order (title duplicates the header; attachments = the
    signature block, footnotes and annexes, dropped)."""
    f = fields(r)
    return f["header"].strip() + "\n\n" + f["recitals"].strip() + "\n\n" + f["main_body"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    ntok = lambda texts: [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]
    rows = {s: [json.loads(l) for l in open(f"{a.raw}/{s}.jsonl")] for s in ("train", "dev", "test")}
    concepts = [json.loads(l) for l in open(f"{a.raw}/eurovoc_concepts.jsonl")]
    title = {c["id"]: c["title"] for c in concepts}
    card = {"splits": {}, "strata": {}, "descriptors": {}, "tokens": {}, "placeholders": {}, "policy": {}}
    tr = Counter(c for r in rows["train"] for c in r["eurovoc_concepts"])
    for s, rs in rows.items():
        nl = [len(r["eurovoc_concepts"]) for r in rs]
        card["splits"][s] = {"n_docs": len(rs), "labels_per_doc": {"mean": round(float(np.mean(nl)), 3), "median": float(np.median(nl)), "min": min(nl), "max": max(nl)},
                             "n_observed_labels": len({c for r in rs for c in r["eurovoc_concepts"]}),
                             "document_type": dict(Counter(r["document_type"] for r in rs).most_common()),
                             "n_unique_celex": len({r["celex_id"] for r in rs})}
    observed = {c for rs in rows.values() for r in rs for c in r["eurovoc_concepts"]}
    for rule, f in (("gt50", lambda n: n > 50), ("ge50", lambda n: n >= 50)):
        freq = {c for c in observed if f(tr[c])}; zero = {c for c in observed if tr[c] == 0}
        card["strata"][rule] = {"frequent": len(freq), "few": len(observed - freq - zero), "zero": len(zero), "observed": len(observed)}
    # cross-split overlap of documents (celex ids)
    ids = {s: {r["celex_id"] for r in rs} for s, rs in rows.items()}
    card["splits"]["celex_overlap"] = {"train_dev": len(ids["train"] & ids["dev"]), "train_test": len(ids["train"] & ids["test"]), "dev_test": len(ids["dev"] & ids["test"])}
    # descriptors
    for name, pool in (("all_7201", [c["id"] for c in concepts]), ("observed", sorted(observed))):
        ts = [title[i] for i in pool]
        cf = Counter(t.casefold().strip() for t in ts); ex = Counter(ts)
        words = [len(t.split()) for t in ts]
        card["descriptors"][name] = {"n": len(ts), "exact_duplicate_titles": sum(v - 1 for v in ex.values() if v > 1),
                                     "casefold_duplicate_titles": sum(v - 1 for v in cf.values() if v > 1),
                                     "casefold_duplicate_examples": [k for k, v in cf.items() if v > 1][:10],
                                     "words": pct(words), "tokens_bare": pct(ntok(ts))}
        inv = "".join(f"- {t}\n" for t in ts)
        card["descriptors"][name]["inventory_tokens_dash_lines"] = len(tok.encode(inv, add_special_tokens=False).ids)
    # tokens per field: dev all, train sample
    rng = random.Random(SEED); samp = rng.sample(rows["train"], 2000)
    for s, rs in (("dev", rows["dev"]), ("train_sample2000", samp)):
        F = [fields(r) for r in rs]
        card["tokens"][s] = {k: pct(ntok([f[k] for f in F])) for k in ("title", "header", "recitals", "main_body", "attachments")}
        pol = ntok([policy_text(r) for r in rs])
        card["tokens"][s]["policy_header_recitals_main"] = pct(pol)
        card["tokens"][s]["all_fields"] = pct(ntok(["\n".join(f.values()) for f in F]))
        if s == "dev":
            card["policy"] = {"text": "header + recitals + main_body (document order; title dropped as a duplicate of the header; attachments dropped); tail truncation at N tokens, the cut recorded",
                              **{f"truncated_at_{n}": {"n_docs": int(sum(x > n for x in pol)), "frac": round(float(np.mean([x > n for x in pol])), 4),
                                                       "tokens_dropped_mean_over_truncated": round(float(np.mean([x - n for x in pol if x > n])), 1) if any(x > n for x in pol) else 0}
                                 for n in (2000, 3000, 4000, 6000, 8000)}}
            # where would a tail cut land: share of truncated docs whose cut falls inside the main body (recitals kept whole)
            hr = ntok([fields(r)["header"].strip() + "\n\n" + fields(r)["recitals"].strip() for r in rs])
            card["policy"]["header_plus_recitals_tokens"] = pct(hr)
            for n in (2000, 3000, 4000):
                card["policy"][f"cut_inside_recitals_at_{n}"] = int(sum(h > n for h in hr))
    # placeholders (dev, train sample)
    for s, rs in (("dev", rows["dev"]), ("train_sample2000", samp)):
        occ = Counter(); docs = Counter()
        for r in rs:
            t = "\n".join(fields(r).values()); found = PLACEHOLDER.findall(t)
            occ.update(found); docs.update(set(found))
        card["placeholders"][s] = {"top": occ.most_common(12), "docs_with": dict(docs.most_common(12)), "n_docs": len(rs)}
    json.dump(card, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: card[k] for k in ("splits", "strata")}, indent=1)[:4000])
    print(json.dumps(card["descriptors"], indent=1)[:2500])
    print(json.dumps(card["tokens"], indent=1)[:3500])
    print(json.dumps(card["policy"], indent=1))
    print(json.dumps(card["placeholders"], indent=1)[:1500])


if __name__ == "__main__":
    main()
