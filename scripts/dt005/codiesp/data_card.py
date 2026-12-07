"""DT-006 CodiEsp-D Stage A: the data card. Per split: documents, D rows, codes per document (mean / median / min / max, documents
without a code), unique codes, duplicate (doc, code) rows, document length in characters and words (Spanish originals and the
English translation) and in Qwen3 tokens when a tokenizer.json is given, the X-track coverage (D codes with an evidence row), the
case check (lowercase / uppercase codes in the TSVs), the codes absent from the CIE-10-ES codes file, cross-split document overlap,
the inventory's size and the train-frequency strata. Public data, CPU only. No document text is written.

  python -I scripts/dt005/codiesp/data_card.py --raw data/codiesp/raw --out data/codiesp/stageA/data_card.json [--tokenizer <tokenizer.json>]
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codiesp_io import CODE_RE, SPLITS, doc_ids, read_D, read_X, read_codes_file, read_text, sha   # noqa: E402

_LOWER = re.compile(r"[a-z]")


def pct(v):
    v = np.asarray(v)
    return {"p50": int(np.percentile(v, 50)), "p90": int(np.percentile(v, 90)), "p99": int(np.percentile(v, 99)), "max": int(v.max()),
            "min": int(v.min()), "mean": round(float(v.mean()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--codes", default="", help="codiesp-D_codes.tsv (default: <raw>/codiesp_codes/codiesp-D_codes.tsv)")
    ap.add_argument("--tokenizer", default="", help="a Qwen3 tokenizer.json (optional: token counts)")
    a = ap.parse_args()
    codes_path = Path(a.codes) if a.codes else Path(a.raw) / "codiesp_codes" / "codiesp-D_codes.tsv"
    desc, skipped = read_codes_file(codes_path)
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    card = {"source": {"raw": str(Path(a.raw).resolve()), "codes_file": str(codes_path), "codes_file_sha256": sha(codes_path),
                       "codes_file_n_codes": len(desc), "codes_file_skipped_lines": skipped,
                       "codes_without_english_description": sum(1 for v in desc.values() if not v[1])},
            "splits": {}, "case_check": {}, "x_coverage": {}, "tokens": {}, "inventory": {}}
    all_ids, observed = {}, {}
    raw_rows = {}
    for s in SPLITS:
        ids = doc_ids(a.raw, s); all_ids[s] = set(ids)
        D = read_D(a.raw, s)
        raw_lines = [l for l in (Path(a.raw) / "final_dataset_v4_to_publish" / s / f"{s}D.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_rows[s] = [l.split("\t")[1] for l in raw_lines]
        n = [len(D.get(i, [])) for i in ids]
        uniq = {c for v in D.values() for c in v}; observed[s] = uniq
        dup = sum(len(v) - len(set(v)) for v in D.values())
        es = [read_text(a.raw, s, i) for i in ids]; en = [read_text(a.raw, s, i, "en") for i in ids]
        card["splits"][s] = {"n_docs": len(ids), "n_D_rows": len(raw_lines), "docs_with_codes": sum(1 for x in n if x), "docs_without_codes": sum(1 for x in n if not x),
                             "ids_in_D_not_in_text_files": len(set(D) - set(ids)),
                             "codes_per_doc": {"mean": round(float(np.mean(n)), 2), "median": float(np.median(n)), "min": min(n), "max": max(n)},
                             "unique_codes": len(uniq), "duplicate_doc_code_rows": dup, "no_dot_codes": sum("." not in c for c in uniq),
                             "chars_es": pct([len(t) for t in es]), "words_es": pct([len(t.split()) for t in es]),
                             "chars_en": pct([len(t) for t in en]), "words_en": pct([len(t.split()) for t in en]),
                             "codes_absent_from_codes_file": sorted(c for c in uniq if c not in desc)}
        X = read_X(a.raw, s)
        xd = {(r[0], r[2]) for r in X if r[1] == "DIAGNOSTICO"}
        pairs = {(i, c) for i, v in D.items() for c in v}
        docs_full = sum(1 for i, v in D.items() if all((i, c) in xd for c in set(v)))
        card["x_coverage"][s] = {"n_X_rows": len(X), "by_label": dict(Counter(r[1] for r in X)), "D_pairs": len(pairs), "D_pairs_with_evidence": len(pairs & xd),
                                 "docs_all_codes_covered": docs_full, "X_diag_pairs_not_in_D": len(xd - pairs),
                                 "evidence_terms_per_D_pair_mean": round(sum(1 for r in X if r[1] == "DIAGNOSTICO" and (r[0], r[2]) in pairs) / max(len(pairs), 1), 3)}
        card["case_check"][s] = {"rows": len(raw_rows[s]), "lowercase_rows": sum(bool(_LOWER.search(c)) for c in raw_rows[s]),
                                 "uppercase_rows": sum(c == c.upper() for c in raw_rows[s]),
                                 "rows_matching_CODE_RE_after_upper": sum(bool(CODE_RE.fullmatch(c.upper())) for c in raw_rows[s])}
        if tok is not None:
            card["tokens"][s] = {"es": pct([len(e.ids) for e in tok.encode_batch(es, add_special_tokens=False)]),
                                 "en": pct([len(e.ids) for e in tok.encode_batch(en, add_special_tokens=False)])}
    card["splits"]["doc_overlap"] = {"train_dev": len(all_ids["train"] & all_ids["dev"]), "train_test": len(all_ids["train"] & all_ids["test"]), "dev_test": len(all_ids["dev"] & all_ids["test"])}
    union = set().union(*observed.values())
    tr = Counter(c for v in read_D(a.raw, "train").values() for c in v)
    card["inventory"] = {"union_codes": len(union), "train_only": len(observed["train"] - observed["dev"] - observed["test"]),
                         "dev_codes_absent_from_train": len(observed["dev"] - observed["train"]), "test_codes_absent_from_train": len(observed["test"] - observed["train"]),
                         "dev_gold_rows_with_code_absent_from_train": sum(1 for v in read_D(a.raw, "dev").values() for c in v if tr[c] == 0),
                         "strata_train_count": {"frequent_ge50": sum(1 for c in union if tr[c] >= 50), "few_1_49": sum(1 for c in union if 1 <= tr[c] < 50), "zero": sum(1 for c in union if tr[c] == 0)},
                         "categories_3char": len({c[:3] for c in union}), "chapters": sorted({c[0] for c in union}),
                         "inventory_tokens_code_desc_lines": (len(tok.encode("".join(f"{c} — {desc.get(c, ('', ''))[0]}\n" for c in sorted(union)), add_special_tokens=False).ids) if tok is not None else None)}
    if tok is None:
        card["tokens"] = {"note": "no --tokenizer given: token counts not computed (chars / words only)"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(card, indent=1, ensure_ascii=False))
    print(json.dumps({k: card[k] for k in ("splits", "case_check", "x_coverage", "inventory", "tokens")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
