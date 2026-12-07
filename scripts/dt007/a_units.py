#!/usr/bin/env python3
"""DT-007 Stage A (PLAN/DT-007-EXPLAIN.md §3, pre-registered 2026-11-01 before any output): per-unit records of the frozen
evidence-follow rule (DT-006 §3) and of each emitted code's traceability to the reasoning, for one packed run. Codes and flags only;
no text leaves this script.

The frozen reader (scripts/dt005/codiesp/evidence_follow.py) keeps pooled counts only; the paired contrasts need per-input values. Its
functions are imported unchanged and its loop is replicated in the SAME order (manifest order, sorted codes, one random.Random(0) for
the chance control), so the pooled counts written here must equal the frozen reader's own output on the same run -- a_read.py refuses
otherwise (playbook rule 59). Units per valid input (record answer_valid; missing and invalid inputs counted as the frozen reader
counts them):
  emitted_gold            a gold D code with an X row that the final answer emits -> quoted / paraphrased / neither
  unemitted_gold          a gold D code with an X row that the answer does not emit (control 1)
  emitted_nongold_chance  an emitted non-gold code against a random other document's evidence of the same code (control 2)
  emitted                 every emitted code -> gold flag, named = the code occurs in the reasoning (the trace before </think>),
                          matched by the adapter's CODE_RE (mistill.events) over the uppercased reasoning

  python scripts/dt007/a_units.py --raw $D/data/codiesp/raw --split dev --data $D/data/codiesp/screen/conf \
      --run $A/DT-006/codiesp/transfer/<arm>/GEN-conf --out $A/DT-007/A/<arm>/units_conf
writes <out>.jsonl (one unit per line) and <out>.summary.json (the pooled counts, for the self-check).
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp")); sys.path.insert(0, str(HERE.parents[2] / "src"))
import evidence_follow as EF                                               # noqa: E402  (the frozen rule's functions, unchanged)
from codiesp_io import norm_code                                           # noqa: E402
from mistill.events import CODE_RE                                         # noqa: E402  (the adapter's code pattern)

GROUPS = ("emitted_gold", "unemitted_gold", "emitted_nongold_chance")


def named_codes(reasoning):
    return set(CODE_RE.findall(reasoning.upper()))


def units(raw, split, data, run):
    """(rows, summary): the frozen reader's loop, unit by unit."""
    ev = EF.evidence_index(raw, split)
    by_code = defaultdict(list)
    for (doc, code) in ev:
        by_code[code].append(doc)
    man = [json.loads(l) for l in (Path(data) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rng = random.Random(EF.SEED)
    rows, counts = [], {g: defaultdict(int) for g in GROUPS}
    n_used = n_invalid = n_missing = 0
    for m in man:
        ex = m["example_id"]; d = Path(run) / "examples" / ex
        if not (d / "record.json").exists() or not (d / "trace.txt").exists():
            n_missing += 1; continue
        rec = json.loads((d / "record.json").read_text()); doc = rec.get("source_id") or m.get("source_id") or ex.split("_", 1)[1]
        if not rec.get("answer_valid"):
            n_invalid += 1; continue
        n_used += 1
        reasoning = EF.reasoning_of((d / "trace.txt").read_text())
        rn = EF.norm(reasoning); rt = EF.content_tokens(rn)
        gold = {norm_code(c) for c in (rec["gold"].get("codes") if isinstance(rec.get("gold"), dict) else rec.get("gold") or [])}
        pred = {norm_code(c) for c in rec.get("pred") or []}
        for code in sorted(gold):
            if (doc, code) not in ev:
                continue
            c = EF.classify(ev[(doc, code)], rn, rt)
            g = "emitted_gold" if code in pred else "unemitted_gold"
            rows.append({"ex": ex, "doc": doc, "group": g, "code": code, "cls": c}); counts[g][c] += 1; counts[g]["n"] += 1
        for code in sorted(pred - gold):
            others = [o for o in by_code.get(code, []) if o != doc]
            if not others:
                continue
            c = EF.classify(ev[(rng.choice(others), code)], rn, rt)
            rows.append({"ex": ex, "doc": doc, "group": "emitted_nongold_chance", "code": code, "cls": c})
            counts["emitted_nongold_chance"][c] += 1; counts["emitted_nongold_chance"]["n"] += 1
        names = named_codes(reasoning)
        for code in sorted(pred):
            rows.append({"ex": ex, "doc": doc, "group": "emitted", "code": code, "gold": code in gold, "named": code in names})
    summary = {"run": str(run), "data": str(data), "split": split, "rule": "PLAN/DT-007-EXPLAIN.md §3 (the DT-006 §3 rule, frozen 2026-10-30)",
               "n_inputs": len(man), "n_used": n_used, "n_invalid_answer": n_invalid, "n_missing": n_missing,
               "counts": {g: {k: int(counts[g][k]) for k in ("quoted", "paraphrased", "neither", "n")} for g in GROUPS},
               "emitted": {"n": sum(1 for r in rows if r["group"] == "emitted"), "named": sum(1 for r in rows if r["group"] == "emitted" and r["named"])}}
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--split", default="dev")
    ap.add_argument("--data", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if Path(f"{a.out}.jsonl").exists() or Path(f"{a.out}.summary.json").exists():
        print(f"exists, not overwritten: {a.out}"); return 0
    rows, summary = units(a.raw, a.split, a.data, a.run)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{a.out}.jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows)); tmp.replace(f"{a.out}.jsonl")
    Path(f"{a.out}.summary.json").write_text(json.dumps(summary, indent=1))
    c = summary["counts"]["emitted_gold"]; e = summary["emitted"]
    print(f"{a.run}: used {summary['n_used']} / invalid {summary['n_invalid_answer']} / missing {summary['n_missing']}; emitted gold {c['n']} "
          f"(quoted {c['quoted']}, paraphrased {c['paraphrased']}); emitted {e['n']}, named {e['named']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
