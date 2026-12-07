#!/usr/bin/env python3
"""TR-009 readout (PLAN/DT-002-QWQ.md §6.2 Stage 1b exit; the D3 cap gate). From examples/*/record.json: closure, cap
hits, degenerate, answer-valid and trainable counts (train split: answer_valid & think_closed & not degenerate, the
filter load_corpus applies), generated-length p50 / p90 / max, the retained-token share (generated tokens of the
trainable train notes over all train notes'), minutes per note from the vLLM chunk timings, the teacher's test-split
micro-F1 (sum tp / sum pred / sum gold over the test notes, invalid traces as empty predictions -- the convention of
DT-000's 0.227 for TR-008; the per-note mean and the valid-only micro-F1 beside it), and the decision events per phase
against the Qwen3-14B reference traces on the same notes (the paper's extractor, char mode, as
scripts/rebuttal/s2c_smoke_events.py). Writes READOUT.json.

The D3 gate (--gate-first N, default 50): over the first N manifest rows that have a record, the cap-hit share; > 20%
prints PAUSE (the pre-registered rule keeps the cap and reports n_train and the retained share) and the projected
n_train = 500 x trainable share of the train rows among them; projected n_train < 400 prints ESCALATE and exits 3.

  python scripts/dt002/tr009_read.py --run $D/artifacts/TR-009 --data $D/data/mimic4/dtk --reference $D/artifacts/TR-008 \\
      --model $D/models/QwQ-32B-dt002 --events-limit 24 [--gate-first 50]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
KEYS = ("n_tokens", "n_occurrences", "P1", "P2", "P2C", "n_P2C_with_S")


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs); i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def micro(records, all_notes):
    tp = npred = ngold = 0; per = []
    for r in records:
        gold = set(r.get("gold", [])); pred = set(r.get("pred", [])) if r.get("answer_valid") else set()
        if not r.get("answer_valid") and not all_notes:
            continue
        t = len(gold & pred); tp += t; npred += len(pred); ngold += len(gold)
        p = t / len(pred) if pred else 0.0; q = t / len(gold) if gold else 0.0
        per.append(2 * p * q / (p + q) if p + q else 0.0)
    P = tp / npred if npred else 0.0; R = tp / ngold if ngold else 0.0
    return {"micro_f1": 2 * P * R / (P + R) if P + R else 0.0, "micro_p": P, "micro_r": R, "n": len(per), "mean_f1": (sum(per) / len(per)) if per else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--reference", default="", help="Qwen3-14B teacher run on the same notes (TR-008 for dtk, TR-007 for tr006k)")
    ap.add_argument("--model", default="", help="tokenizer for the event extractor (QwQ-32B-dt002; same ids as the student's)")
    ap.add_argument("--events-limit", type=int, default=0, help="examples to extract events on (0 = none)")
    ap.add_argument("--gate-first", type=int, default=0, help="D3 gate over the first N manifest rows with a record")
    ap.add_argument("--n-train-total", type=int, default=500); ap.add_argument("--out", default="")
    args = ap.parse_args()
    run, data = Path(args.run), Path(args.data)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    recs = {}
    for m in man:
        f = run / "examples" / m["example_id"] / "record.json"
        if f.exists():
            recs[m["example_id"]] = json.loads(f.read_text())
    rows = [recs[m["example_id"]] for m in man if m["example_id"] in recs]
    split_of = {m["example_id"]: m.get("split", "") for m in man}
    tr = [r for r in rows if split_of[r["example_id"]] == "train"]; te = [r for r in rows if split_of[r["example_id"]] == "test"]
    trainable = lambda r: bool(r.get("answer_valid") and r.get("think_closed") and not r.get("degenerate"))
    lens = [r.get("n_gen_tokens") or 0 for r in rows]
    chunks = {}
    for r in rows:
        if r.get("chunk_wall_s") is not None:
            chunks[(r.get("chunk_wall_s"), r.get("chunk_n"), r.get("packed_at"))] = (r["chunk_wall_s"], r["chunk_n"])
    wall = sum(c[0] for c in chunks.values()); nchunk = sum(c[1] for c in chunks.values())
    out = {"run": run.name, "n_manifest": len(man), "n_done": len(rows), "n_train_rows": len(tr), "n_test_rows": len(te),
           "think_closed": sum(bool(r.get("think_closed")) for r in rows), "hit_cap": sum(bool(r.get("hit_token_cap")) for r in rows),
           "degenerate": sum(bool(r.get("degenerate")) for r in rows), "answer_valid": sum(bool(r.get("answer_valid")) for r in rows),
           "trainable_all": sum(trainable(r) for r in rows), "n_train": sum(trainable(r) for r in tr), "n_test_valid": sum(bool(r.get("answer_valid")) for r in te),
           "gen_tokens": {"p50": pct(lens, 0.5), "p90": pct(lens, 0.9), "max": max(lens) if lens else None, "mean": (sum(lens) / len(lens)) if lens else None, "sum": sum(lens)},
           "think_tokens_p50": pct([r["think_tokens"] for r in rows if r.get("think_tokens") is not None], 0.5),
           "retained_token_share_train": (sum(r.get("n_gen_tokens") or 0 for r in tr if trainable(r)) / max(sum(r.get("n_gen_tokens") or 0 for r in tr), 1)) if tr else None,
           "min_per_note": (wall / 60 / nchunk) if nchunk else None, "gen_tok_per_s": (sum(lens) / wall) if wall and len(chunks) and nchunk == len(rows) else None,
           "teacher_test": micro(te, all_notes=True), "teacher_test_valid_only": micro(te, all_notes=False),
           "normalized": (run / "NORMALIZED.json").exists(), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if args.events_limit and args.model:
        from transformers import AutoTokenizer
        from mistill.events import Inventory, extract_events
        tok = AutoTokenizer.from_pretrained(args.model)
        inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok, mode="char")
        gold = {m["example_id"]: m.get("gold", []) for m in man}
        ev = []
        for r in rows[: args.events_limit]:
            ex = r["example_id"]
            _, s = extract_events((run / "examples" / ex / "trace.txt").read_text(), tok, inv, gold[ex], seed=0)
            row = {"example_id": ex, "candidate": {k: s.get(k) for k in KEYS}}
            ref = Path(args.reference, "examples", ex, "trace.txt") if args.reference else None
            if ref and ref.exists():
                _, s2 = extract_events(ref.read_text(), tok, inv, gold[ex], seed=0)
                row["reference"] = {k: s2.get(k) for k in KEYS}
            ev.append(row)
        mean = lambda key, side: statistics.mean([e[side][key] or 0 for e in ev if side in e]) if any(side in e for e in ev) else None
        out["events"] = {"n": len(ev), "candidate_mean": {k: mean(k, "candidate") for k in KEYS}, "reference_mean": {k: mean(k, "reference") for k in KEYS}, "rows": ev}
    if args.gate_first:
        first = [recs[m["example_id"]] for m in man[: args.gate_first] if m["example_id"] in recs]
        ftr = [r for r in first if split_of[r["example_id"]] == "train"]
        cap = sum(bool(r.get("hit_token_cap")) for r in first) / max(len(first), 1)
        share = sum(trainable(r) for r in ftr) / max(len(ftr), 1)
        proj = args.n_train_total * share
        verdict = "PASS" if cap <= 0.20 else ("ESCALATE" if proj < 400 else "PAUSE_KEEP_CAP")
        out["gate"] = {"first_n": args.gate_first, "n_with_record": len(first), "cap_hit_share": cap, "train_rows": len(ftr), "trainable_share_train": share,
                       "projected_n_train": proj, "verdict": verdict}
    o = Path(args.out) if args.out else run / "READOUT.json"
    o.write_text(json.dumps(out, indent=1))
    g = out.get("gate")
    print(f"readout {run.name}: {out['n_done']}/{out['n_manifest']} done; closed {out['think_closed']}, cap {out['hit_cap']}, degenerate {out['degenerate']}, "
          f"valid {out['answer_valid']}; n_train {out['n_train']}/{len(tr)}; gen tokens p50/p90/max {out['gen_tokens']['p50']}/{out['gen_tokens']['p90']}/{out['gen_tokens']['max']}; "
          f"retained share {out['retained_token_share_train']}; min/note {out['min_per_note']}; teacher test micro-F1 {out['teacher_test']['micro_f1']:.3f} (n={out['teacher_test']['n']})"
          + (f"; events cand {out['events']['candidate_mean']} ref {out['events']['reference_mean']}" if "events" in out else "")
          + (f"\nGATE first {g['first_n']}: cap-hit {g['cap_hit_share']:.2f}, trainable share {g['trainable_share_train']:.2f}, projected n_train {g['projected_n_train']:.0f} -> {g['verdict']}" if g else ""), flush=True)
    if g and g["verdict"] == "ESCALATE":
        sys.exit(3)


if __name__ == "__main__":
    main()
