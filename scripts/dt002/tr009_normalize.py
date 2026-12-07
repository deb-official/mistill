#!/usr/bin/env python3
"""TR-009 normalization (PLAN/DT-002-QWQ.md D8). QwQ-32B's chat template ends the generation prompt with "<think>\\n",
so its generated text starts with the reasoning and carries only "</think>"; every teacher-side pass tokenizes
[prompt ; trace] with the trace as one string, and the LAS simulator's `rationale_of` needs the opener. This script
rewrites every examples/<ex>/trace.txt that lacks the opener as "<think>\\n" + text (the raw text kept as
trace.raw.txt), idempotently, and checks the token identity that makes the move invisible to the model:

    tok("<think>\\n" + raw) == tok("<think>\\n") + tok(raw)         (= [151667, 198] + tok(raw) for Qwen tokenizers)

so that tok(trimmed_prompt) + tok(normalized_trace) == tok(original_prompt) + tok(raw_trace): the stream the
teacher-side passes see through models/QwQ-32B-dt002 (template without the tag) is the stream at generation time.
Writes NORMALIZED.json (counts + the examples failing the identity); downstream launchers gate on that file.

  python scripts/dt002/tr009_normalize.py --run $D/artifacts/TR-009 --tokenizer $D/models/QwQ-32B
"""
import argparse, json, time
from pathlib import Path

OPENER = "<think>\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--no-check", action="store_true", help="skip the token-identity check")
    args = ap.parse_args()
    run = Path(args.run)
    tok = None if args.no_check else __import__("transformers").AutoTokenizer.from_pretrained(args.tokenizer)
    ids_open = tok(OPENER, add_special_tokens=False).input_ids if tok else None
    n_now = n_already = 0; fails = []; checked = 0
    exs = sorted(p for p in (run / "examples").iterdir() if (p / "trace.txt").exists())
    for d in exs:
        t = (d / "trace.txt").read_text()
        if t.startswith("<think>"):
            n_already += 1
            raw = (d / "trace.raw.txt").read_text() if (d / "trace.raw.txt").exists() else t[len(OPENER):]
        else:
            raw = t
            if not (d / "trace.raw.txt").exists():
                (d / "trace.raw.txt").write_text(raw)
            (d / "trace.txt").write_text(OPENER + raw)
            n_now += 1
        if tok:
            a = tok(OPENER + raw, add_special_tokens=False).input_ids
            b = ids_open + tok(raw, add_special_tokens=False).input_ids
            checked += 1
            if a != b:
                fails.append({"example_id": d.name, "head_norm": a[:4], "head_sep": b[:4], "raw_head": repr(raw[:12])})
    out = {"run": str(run), "n_examples": len(exs), "n_normalized_now": n_now, "n_already": n_already, "opener": OPENER,
           "opener_ids": ids_open, "tokenizer": args.tokenizer, "n_checked": checked, "n_identity_ok": checked - len(fails),
           "identity_fail": fails, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run / "NORMALIZED.json").write_text(json.dumps(out, indent=1))
    print(f"normalize {run.name}: {len(exs)} traces, {n_now} normalized now, {n_already} already; token identity "
          f"{checked - len(fails)}/{checked} ok" + (f"; FAILS: {[f['example_id'] for f in fails][:10]}" if fails else ""), flush=True)


if __name__ == "__main__":
    main()
