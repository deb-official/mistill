#!/usr/bin/env python3
"""DT-004 EF-MQ-dev: export candidate BASE questions for drafting bridge edits -- two-hop development questions (a prefix of
mq_train's frozen order), optionally restricted to those the teacher answered correctly on the original (from a packed run),
with the question, gold answer + aliases, the decomposition and the two supporting passages (title + text), as JSON for the
drafting step. Public text.

  python scripts/dt004/ef_mq_bases_export.py --split $D/data/musique/split_v1/mq_train/examples.jsonl --run $A/TR-011-dev --n 40 --out $A/REBUTTAL/B2/ef_mq_dev_bases.json
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--run", default=""); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--hops", type=int, default=2); ap.add_argument("--out", required=True); ap.add_argument("--require-teacher-em", action="store_true")
    a = ap.parse_args()
    out = []
    for l in Path(a.split).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r["n_hops"] != a.hops:
            continue
        rec = None
        if a.run:
            p = Path(a.run) / "examples" / r["id"] / "record.json"
            if p.exists():
                rec = json.loads(p.read_text())
            elif a.require_teacher_em:
                continue
        if a.require_teacher_em and (not rec or not rec["score"]["em"]):
            continue
        sup = [p for p in r["paragraphs"] if p["is_supporting"]]
        out.append({"base_id": r["id"], "order": r["order"], "group_id": r["group_id"], "question": r["question"], "answer": r["answer"], "answer_aliases": r["answer_aliases"],
                    "decomposition": [{"question": d["question"], "answer": d["answer"], "paragraph_support_idx": d["paragraph_support_idx"]} for d in r["question_decomposition"]],
                    "supporting": [{"idx": p["idx"], "title": p["title"], "text": p["paragraph_text"]} for p in sup],
                    "other_titles": [(p["idx"], p["title"]) for p in r["paragraphs"] if not p["is_supporting"]],
                    "teacher": ({"pred": rec["pred"], "em": rec["score"]["em"], "f1": rec["score"]["f1"], "n_gen_tokens": rec["n_gen_tokens"]} if rec else None)})
        if len(out) >= a.n:
            break
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(out)} {a.hops}-hop bases -> {a.out}" + (f" (teacher EM required)" if a.require_teacher_em else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
