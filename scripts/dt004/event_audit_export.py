#!/usr/bin/env python3
"""DT-004 Stage 3 — the event audit export (PLAN §6 Stage 3; adapter spec v1.1 §6 / §9; the user's decisions of 2026-10-23): a
stratified sample of the adapter's proposed events on REAL development traces, one row per event, with everything the auditor
needs to judge answer-role validity and the decision itself, and empty label columns. Strata = site (final / trace) × kind
(P2 / P2C), `--per-stratum` rows each, drawn seeded across questions (at most `--per-question` per question per stratum) so the
sample spans questions and sites. Whole-question coverage rows (no event, parse failure) are listed in a second CSV. Public
text; the gold answer is shown for the auditor's reference only (the events never used it).

Label columns (fill y / n / unsure; `unsure` is never counted as validated):
  answer_role      the candidate is in ANSWER ROLE at this point of the trace (an answer or a candidate answer to the question,
                   not a copied fact, a bridge entity or an unrelated mention)
  alt_competing    (P2C only) the alternative was a genuine competing answer of the same role that the trace considered
  decision_here    the model commits to this candidate at this token (the event is an actual decision point)
  notes            free text

  python scripts/dt004/event_audit_export.py --data $D/data/musique/mq_dev/mq_train --run $D/artifacts/TR-011-dev --model $D/models/Qwen3-14B --out $A/REBUTTAL/B2/event_audit --per-stratum 25
"""
import argparse, csv, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve(); sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.events import encode_with_offsets          # noqa: E402
from mistill.tasks import musique as mq                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--run", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-stratum", type=int, default=25); ap.add_argument("--per-question", type=int, default=2); ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--context", type=int, default=160, help="characters of trace excerpt on each side of the event")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    data, run, out = Path(a.data), Path(a.run), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    store = mq.CandidateStore(data / "candidates.json", tok)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    pool, coverage = {("final", "P2"): [], ("final", "P2C"): [], ("trace", "P2"): [], ("trace", "P2C"): []}, []
    for m in man:
        ex = m["example_id"]; rp = run / "examples" / ex / "record.json"
        if not rp.exists():
            coverage.append({"example_id": ex, "status": "no_trace"}); continue
        rec = json.loads(rp.read_text()); trace = (run / "examples" / ex / "trace.txt").read_text()
        prompt = (data / ex / "prompt.txt").read_text(); sp = mq.spans_from_prompt(prompt)
        q0, q1 = sp["question"]; question = prompt[q0:q1]
        cs = store.for_example(ex)
        ev, su = mq.extract_events(trace, tok, cs, m["gold"], seed=0, example_id=ex)
        ids, offs = encode_with_offsets(tok, trace)
        cov = {"example_id": ex, "n_hops": m.get("n_hops"), "status": "ok" if rec["answer_valid"] else "parse_invalid", "answer": su["answer"], "gold": m["gold"]["answer"],
               "em": rec["score"]["em"], "f1": round(rec["score"]["f1"], 3), "question_type": mq.question_type(question), "answer_type": mq.cand_type({"surface": su["answer"] or "", "kind": "A"}),
               **{k: su[k] for k in ("P2", "P2C", "P2_final", "P2C_final", "answer_in_passage_candidates", "answer_in_trace_candidates", "n_trace_candidates", "n_passage_candidates", "type_mismatch_pairs", "prefix_pairs", "n_bad_tokenization")}}
        coverage.append(cov)
        per_q = {k: 0 for k in pool}
        rng = random.Random(f"{a.seed}:{ex}")
        order = list(range(len(ev))); rng.shuffle(order)
        for i in order:
            e = ev[i]
            if e.kind not in ("P2", "P2C"):
                continue
            key = (e.site or "trace", e.kind)
            if per_q[key] >= a.per_question:
                continue
            per_q[key] += 1
            c0 = offs[e.q][1]; lo, hi = max(0, c0 - a.context), min(len(trace), c0 + a.context)
            excerpt = trace[lo:c0] + "⟦" + trace[c0:hi] + "⟧"
            pool[key].append({"example_id": ex, "n_hops": m.get("n_hops"), "question": question, "gold": m["gold"]["answer"], "parsed_answer": su["answer"],
                              "kind": e.kind, "site": e.site, "candidate": e.code, "candidate_type": mq.cand_type({"surface": e.code, "kind": "A"}), "alternative": e.sibling,
                              "alternative_type": mq.cand_type({"surface": e.sibling, "kind": "A"}) if e.sibling else "", "char_index": e.char_index, "prefix": e.prefix,
                              "n_competitors": len(e.competitor_ids), "repeat": e.repeat, "has_S": bool(e.S_positions), "question_type": mq.question_type(question),
                              "passages_mentioning": ",".join(str(c["passages"]) for c in cs if c["surface"] == e.code)[:60], "trace_excerpt": excerpt.replace("\n", " ⏎ "),
                              "answer_role": "", "alt_competing": "" if e.kind == "P2C" else "n/a", "decision_here": "", "notes": ""})
    rng = random.Random(a.seed); rows = []
    for key, items in pool.items():
        rng.shuffle(items); rows += items[: a.per_stratum]
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["row_id"] = f"ev{i:04d}"
    cols = ["row_id", "example_id", "n_hops", "question", "question_type", "gold", "parsed_answer", "kind", "site", "candidate", "candidate_type", "alternative", "alternative_type",
            "char_index", "prefix", "n_competitors", "repeat", "has_S", "passages_mentioning", "trace_excerpt", "answer_role", "alt_competing", "decision_here", "notes"]
    with open(out / "event_audit_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    ccols = sorted({k for c in coverage for k in c}, key=lambda k: (k != "example_id", k))
    with open(out / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ccols); w.writeheader(); w.writerows(coverage)
    strata = {f"{k[0]}/{k[1]}": (len(v), min(len(v), a.per_stratum)) for k, v in pool.items()}
    (out / "export_meta.json").write_text(json.dumps({"data": str(data), "run": str(run), "model": a.model, "seed": a.seed, "per_stratum": a.per_stratum, "per_question": a.per_question,
                                                      "n_questions": len(man), "n_rows": len(rows), "strata_available_vs_sampled": strata, "prompt_version": mq.PROMPT_VERSION,
                                                      "label_rules": {"answer_role": "y/n/unsure", "alt_competing": "y/n/unsure (P2C only)", "decision_here": "y/n/unsure"}}, indent=1))
    print(f"{len(rows)} audit rows -> {out / 'event_audit_sheet.csv'}; strata available/sampled {strata}; coverage rows {len(coverage)} -> {out / 'coverage.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
