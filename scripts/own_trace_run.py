#!/usr/bin/env python3
"""W3.5 (CPU half): build a trace run from a student's OWN generations and count its decision events.

eval/<arm>/generations/<ex>.txt has the same layout as a teacher trace (<think> ... </think> + the answer), so the
instrument's passes can read it as a run: <out>/<arm>/examples/<ex>/{trace.txt, record.json}. Events are extracted
with the student's tokenizer (char mode for Qwen, token mode for SmolLM3) exactly as the knock-in pass will, and
summarised per arm: valid traces, P1 / P2 / P2C events (P2C with an earlier mention of the code, S), bad
tokenizations, trace length -- the coverage every own-trace read must be stated with.

  python scripts/own_trace_run.py --eval-root artifacts/DT-001/eval --arms Qwen3-4B__mech__s0,... --tokenizer models/Qwen3-4B \
      --mode char --data data/mimic4/dtk --out artifacts/REBUTTAL/W3.5/own
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.events import Inventory, extract_events  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--mode", choices=("char", "token"), default="char")
    ap.add_argument("--data", required=True, help="dtk data dir (inventory.json, manifest.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-think", type=int, default=50, help="generations with fewer characters of thinking are not traces")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    inv = Inventory([c for c, _ in json.loads((Path(args.data) / "inventory.json").read_text())], tok, mode=args.mode)
    man = {m["example_id"]: m for m in map(json.loads, (Path(args.data) / "manifest.jsonl").read_text().splitlines())}
    summary = {}
    for arm in args.arms.split(","):
        ev_dir = Path(args.eval_root) / arm
        gens = sorted((ev_dir / "generations").glob("*.txt"))
        preds = {r["example_id"]: r for r in map(json.loads, (ev_dir / "predictions.jsonl").read_text().splitlines())}
        out = Path(args.out) / arm / "examples"
        tot = Counter(); lens = []; n_valid = n_think = 0; per_note = []
        for g in gens:
            ex = g.stem; text = g.read_text()
            m = re.search(r"<think>(.*?)</think>", text, re.S)
            think = m.group(1) if m else ""
            if len(think) < args.min_think:
                continue
            n_think += 1
            rec = preds.get(ex, {})
            n_valid += int(bool(rec.get("answer_valid")))
            d = out / ex; d.mkdir(parents=True, exist_ok=True)
            (d / "trace.txt").write_text(text)
            (d / "record.json").write_text(json.dumps({"example_id": ex, "gold": man[ex]["gold"], "pred": rec.get("pred", []),
                                                       "answer_valid": bool(rec.get("answer_valid")), "think_closed": bool(m),
                                                       "source_eval": str(ev_dir), "split": man[ex].get("split")}, indent=1))
            events, s = extract_events(text, tok, inv, man[ex]["gold"], seed=0)
            c = {k: s[k] for k in ("P1", "P2", "P2C", "NULL")}; c["P2C_with_S"] = s["n_P2C_with_S"]; c["bad"] = s["n_bad_tokenization"]
            tot.update(c); lens.append(s["n_tokens"]); per_note.append({"example_id": ex, **c, "n_tokens": s["n_tokens"]})
        summary[arm] = {"n_generations": len(gens), "n_traces": n_think, "n_answer_valid": n_valid, "events": dict(tot),
                        "trace_tokens_median": float(np.median(lens)) if lens else None,
                        "per_note_P2C_median": float(np.median([p["P2C"] for p in per_note])) if per_note else None,
                        "notes_with_P2C": sum(1 for p in per_note if p["P2C"]), "per_note": per_note}
        r = summary[arm]
        print(f"{arm:36s} traces {n_think:3d}/{len(gens)} valid {n_valid:3d}  P1 {tot['P1']:6d} P2 {tot['P2']:6d} P2C {tot['P2C']:6d} (with S {tot['P2C_with_S']:5d}) "
              f"NULL {tot['NULL']:5d} bad {tot['bad']:4d}  tokens median {r['trace_tokens_median']:.0f}  notes w/ P2C {r['notes_with_P2C']}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {Path(args.out) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
