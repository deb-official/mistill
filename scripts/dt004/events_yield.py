#!/usr/bin/env python3
"""DT-004: event yields of the MuSiQue adapter on a rendered set -- per question P2 / P2C / NULL counts, answer-in-candidates,
trace-role candidates, bad tokenization, extraction time -- from the real packed traces of --run, or (--fabricate) from a
synthetic trace that names the first passage candidate and then the gold answer (a mechanics check only, never a result).
Writes a JSON list and prints the summary. Public data; the summary carries counts only.

  python scripts/dt004/events_yield.py --data $D/data/musique/_smoke/mq_train --run $S/TR-011-smoke --model $D/models/Qwen3-14B --out $S/events_smoke.json
"""
import argparse, json, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import musique as mq   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--run", default=""); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--fabricate", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    data = Path(a.data); run = Path(a.run) if a.run else None
    store = mq.CandidateStore(data / "candidates.json", tok)
    rows = []
    for m in map(json.loads, (data / "manifest.jsonl").read_text().splitlines()):
        ex = m["example_id"]; cs = store.for_example(ex)
        if a.fabricate:
            g = m["gold"]["answer"]; alt = cs[0]["surface"] if cs else "nothing"
            trace = f"<think>\nLooking at the passages, the answer could be {alt}. But the passages say {g}. So the answer is {g}.\n</think>\nAnswer: {g}"
            rec = {"answer_valid": True, "think_closed": True, "hit_token_cap": False, "n_gen_tokens": 0, "score": {"em": 1, "f1": 1.0}}
        else:
            try:
                rec = json.loads((run / "examples" / ex / "record.json").read_text()); trace = (run / "examples" / ex / "trace.txt").read_text()
            except FileNotFoundError:
                continue
        t0 = time.time(); ev, su = mq.extract_events(trace, tok, cs, m["gold"], seed=0, example_id=ex); dt = time.time() - t0
        su = {k: v for k, v in su.items() if k != "surfaces"}
        rows.append({"example_id": ex, "n_hops": m.get("n_hops"), "n_candidates": len(cs), "answer_valid": rec["answer_valid"], "think_closed": rec["think_closed"],
                     "hit_cap": rec["hit_token_cap"], "n_gen_tokens": rec["n_gen_tokens"], "em": rec["score"]["em"], "f1": rec["score"]["f1"], "extract_s": round(dt, 2),
                     "p2_competitors_max": max((len(e.competitor_ids) for e in ev if e.kind == "P2"), default=0), **su})
        if a.limit and len(rows) >= a.limit:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rows, indent=1))
    n = len(rows)
    if n:
        med = lambda k: statistics.median(r[k] for r in rows)
        print(f"events on {n} {'FABRICATED' if a.fabricate else 'real'} traces: valid {sum(r['answer_valid'] for r in rows)}, cap {sum(r['hit_cap'] for r in rows)}, "
              f"EM {sum(r['em'] for r in rows) / n:.2f} F1 {sum(r['f1'] for r in rows) / n:.2f}; candidates median {med('n_candidates')}; P2/trace median {med('P2')} "
              f"(>=1: {sum(r['P2'] > 0 for r in rows)}), P2C>0 {sum(r['P2C'] > 0 for r in rows)}, NULL median {med('NULL')}, answer in candidates {sum(r['answer_in_candidates'] for r in rows)}, "
              f"trace candidates median {med('n_trace_candidates')}, bad tokenization {sum(r['n_bad_tokenization'] for r in rows)}, prefix pairs {sum(r['prefix_pairs'] for r in rows)}, "
              f"max P2 competitors median {med('p2_competitors_max')}, extract s median {med('extract_s')}, gen tokens median {med('n_gen_tokens')}")
    else:
        print("no traces found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
