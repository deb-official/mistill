#!/usr/bin/env python3
"""S2-C: decision-event counts of a candidate second teacher's traces against the Qwen3-14B teacher's trace on the
same notes (TR-006), using the paper's extractor unchanged (char mode, the 5,651-code inventory, the note's gold).
This is the choice rule's input: the teacher whose P1 / P2 / P2C counts per trace are closest to Qwen3-14B's.

  python scripts/rebuttal/s2c_smoke_events.py --model models/QwQ-32B --run-dir artifacts/REBUTTAL/S2-C/TR-QWQ-smoke \
      --reference artifacts/TR-006 --data data/mimic4/tr006
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from transformers import AutoTokenizer  # noqa: E402
from mistill.events import Inventory, extract_events  # noqa: E402

KEYS = ("n_tokens", "n_occurrences", "P1", "P2", "P2C", "n_P2C_with_S", "n_bad_tokenization")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the candidate teacher (its tokenizer is used for both traces)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--reference", default="artifacts/TR-006")
    ap.add_argument("--data", default="data/mimic4/tr006")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    inv = Inventory([c for c, _ in json.loads(Path(args.data, "inventory.json").read_text())], tok, mode="char")
    man = {m["example_id"]: m for m in map(json.loads, Path(args.data, "manifest.jsonl").read_text().splitlines())}
    rows = []
    for exd in sorted(Path(args.run_dir, "examples").iterdir()):
        ex = exd.name
        if not (exd / "trace.txt").exists():
            continue
        rec = json.loads((exd / "record.json").read_text()) if (exd / "record.json").exists() else {}
        _, s = extract_events((exd / "trace.txt").read_text(), tok, inv, man[ex]["gold"], seed=0)
        ref = Path(args.reference, "examples", ex, "trace.txt")
        _, s2 = extract_events(ref.read_text(), tok, inv, man[ex]["gold"], seed=0) if ref.exists() else (None, {})
        row = {"example": ex, "gen_tokens": rec.get("n_gen_tokens"), "think_tokens": rec.get("think_tokens"),
               "hit_cap": rec.get("hit_token_cap"), "micro_f1": rec.get("micro_f1"),
               "candidate": {k: s.get(k) for k in KEYS}, "qwen3_14b": {k: s2.get(k) for k in KEYS}}
        rows.append(row)
        print(f"{ex}: gen {row['gen_tokens']} (think {row['think_tokens']}, cap {row['hit_cap']})")
        print(f"   candidate  {row['candidate']}")
        print(f"   Qwen3-14B  {row['qwen3_14b']}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
