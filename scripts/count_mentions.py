"""CS-004 Step 0: how many distinct in-inventory codes does each trace name, and where?

`coarse_score.py` scores the run-up to each code's FIRST occurrence in the trace. Through
CS-003 that was capped at 8 mentions, which caps the paired test at 8 units -- a Wilcoxon
floor of 1/2^8 = 0.0039 against the ~6e-5 that BH over 1,588 heads needs. CS-004 lifts the
cap, so the ceiling is whatever the traces contain. This replays the scan uncapped, CPU only,
and reports the ceiling, the gold/wrong and fresh-region/sibling split, and the GPU budget
the per-position loop implies (it scales with positions; the forward pass does not).
"""
import argparse, bisect, json, re, sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.prompts import spans_from_prompt  # noqa: E402

CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")
CS003_MIN_PER_MENTION = 40.0 / 8      # CS-003: 100 notes x 8 mentions in 40 GPU-minutes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", default="", help="tokenizer path; omit for char offsets only")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    data, run = Path(args.data), Path(args.run_dir)
    tok = None
    if args.model:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)

    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    recs = []
    for m in manifest:
        ex = m["example_id"]
        tf = run / "examples" / ex / "trace.txt"
        if not tf.exists():
            continue
        prompt = (data / ex / "prompt.txt").read_text()
        trace = tf.read_text()
        desc = spans_from_prompt(prompt)["desc"]
        gold = set(m["gold"])
        tstarts = None
        if tok is not None:
            off = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
            tstarts = [o[0] for o in off["offset_mapping"]]
        seen, seen_cat, ments = set(), set(), []
        for mt in CODE_RE.finditer(trace):
            c = mt.group(1)
            if c not in desc or c in seen:
                continue
            cat = c.split(".")[0]
            ments.append({"code": c, "char": mt.start(),
                          "tok": (max(bisect.bisect_right(tstarts, mt.start()) - 1, 0)
                                  if tstarts else None),
                          "is_gold": c in gold, "is_sibling_of_prior": cat in seen_cat})
            seen.add(c); seen_cat.add(cat)
        recs.append({"example_id": ex, "n_mentions": len(ments), "n_gold": len(gold),
                     "n_gold_mentioned": sum(x["is_gold"] for x in ments),
                     "n_sibling": sum(x["is_sibling_of_prior"] for x in ments),
                     "trace_chars": len(trace), "trace_toks": len(tstarts) if tstarts else None,
                     "last_mention_char": ments[-1]["char"] if ments else None,
                     "last_mention_tok": ments[-1]["tok"] if ments else None,
                     "mentions": ments})

    n = [r["n_mentions"] for r in recs]
    n_sorted = sorted(n)
    print(f"{len(recs)} traces\n")
    print(f"distinct in-inventory codes per trace:")
    print(f"  min {n_sorted[0]}  p25 {n_sorted[len(n)//4]}  median {median(n):.0f}  "
          f"p75 {n_sorted[3*len(n)//4]}  max {n_sorted[-1]}  total {sum(n)}")
    print(f"  traces with >= 8: {sum(x >= 8 for x in n)}   >= 16: {sum(x >= 16 for x in n)}"
          f"   >= 24: {sum(x >= 24 for x in n)}   >= 32: {sum(x >= 32 for x in n)}")
    g = sum(r["n_gold_mentioned"] for r in recs); s = sum(r["n_sibling"] for r in recs)
    print(f"\nmention kinds (pooled): gold {g}/{sum(n)} = {g/max(sum(n),1):.2f}   "
          f"wrong {sum(n)-g}/{sum(n)}   sibling-of-prior {s}/{sum(n)} = {s/max(sum(n),1):.2f}")
    per_sib = [r["n_sibling"] for r in recs]
    print(f"  sibling mentions per trace: median {median(per_sib):.0f}, "
          f"traces with >= 4: {sum(x >= 4 for x in per_sib)}")
    if tstarts:
        lm = [r["last_mention_tok"] for r in recs if r["last_mention_tok"] is not None]
        tt = [r["trace_toks"] for r in recs]
        print(f"\nlast first-mention at trace token: median {median(lm):.0f} "
              f"(trace median {median(tt):.0f} tokens) -- the forward pass runs to here")
    est = CS003_MIN_PER_MENTION * median(n)
    print(f"\nGPU budget: CS-003 was 40 min for 8 mentions x 100 notes; at median "
          f"{median(n):.0f} mentions expect ~{est:.0f} min for 100 notes, "
          f"~{est/60:.1f} h -- size --stop-after and the array length from this")
    if args.out:
        Path(args.out).write_text(json.dumps(recs, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
