#!/usr/bin/env python3
"""TR-009 pack (PLAN/DT-002-QWQ.md Stage 1b): vLLM generations -> the teacher-run layout every downstream consumer
reads (train_student.load_corpus, precompute_targets, eval_student, las_simulator.teacher_answer, the knock-in donors,
read_dt --teacher-f1): examples/<ex>/trace.txt (the generated text, verbatim) + record.json with the validity fields
computed by pilot_teacher_mimic.py's own parse functions (parse_answer / degeneracy / prf), so the filter
`answer_valid & think_closed & not degenerate` means exactly what it meant for TR-008.

  python scripts/dt002/tr009_pack.py --data $D/data/mimic4/dtk --run $D/artifacts/TR-009 --model $D/models/QwQ-32B

Idempotent: an example with a record.json is skipped unless --force. Writes trace.txt only when absent (the normalizer
rewrites it with the opener, PLAN D8, and this script must not undo that). think_tokens counts the tokens before
`</think>` in the RAW text (QwQ's generations carry no opener: the count excludes the `<think>\\n` the normalizer adds).
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                      # scripts/: pilot_teacher_mimic
sys.path.insert(0, str(HERE.parents[2] / "src"))
from pilot_teacher_mimic import parse_answer, degeneracy, prf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="set dir (manifest.jsonl + inventory.json)")
    ap.add_argument("--run", required=True, help="run dir holding generations/ + gen_meta.jsonl; examples/ is written here")
    ap.add_argument("--model", required=True, help="the generating model dir (recorded; its tokenizer counts think tokens)")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--force", action="store_true"); ap.add_argument("--no-tokens", action="store_true", help="skip think_tokens (no tokenizer load)")
    args = ap.parse_args()
    data, run = Path(args.data), Path(args.run)
    run_id = args.run_id or run.name
    man = {m["example_id"]: m for m in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
    valid = {c for c, _ in json.loads((data / "inventory.json").read_text())}
    meta = {}
    if (run / "gen_meta.jsonl").exists():
        for l in (run / "gen_meta.jsonl").read_text().splitlines():
            if l.strip():
                g = json.loads(l); meta[g["example_id"]] = g                  # last row wins (a chunk re-run after a kill)
    tok = None
    if not args.no_tokens:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
    gens = sorted((run / "generations").glob("*.txt")) if (run / "generations").exists() else []
    n_new = n_skip = n_unknown = 0
    for g in gens:
        ex = g.stem
        if ex not in man:
            n_unknown += 1; continue
        d = run / "examples" / ex
        if (d / "record.json").exists() and not args.force:
            n_skip += 1; continue
        text = g.read_text(); m = man[ex]; gm = meta.get(ex, {})
        n_gen = int(gm.get("n_gen_tokens", 0)) or (len(tok(text, add_special_tokens=False).input_ids) if tok else 0)
        # parse the trace in its NORMALIZED form ("<think>\n" + text): parse_answer treats a text with no opener as a
        # direct answer and accepts a JSON list anywhere in it, so a raw QwQ generation cut off mid-reasoning (no closer)
        # could be judged answer_valid from a list inside the reasoning (2 of the first 24, 2026-10-12); with the opener
        # an unclosed block is invalid, exactly as for TR-008
        pred, answer_valid = parse_answer(text if text.startswith("<think>") else "<think>\n" + text, valid)
        degen = degeneracy(pred, n_gen, args.max_new_tokens)
        closed = "</think>" in text
        think_text = text.split("</think>", 1)[0] if closed else text
        rec = {"example_id": ex, "split": m.get("split"), "arm": m.get("arm"), "note_id": m.get("note_id"), "gold": m.get("gold", []),
               "n_gold": len(m.get("gold", [])), "n_candidates": m.get("n_candidates"), "prompt_sha256": m.get("prompt_sha256"),
               "run_id": run_id, "sampler": "vllm", "model": args.model, "n_prompt_tokens": gm.get("n_prompt_tokens"),
               "n_gen_tokens": n_gen, "finish": gm.get("finish"), "think_closed": closed, "answer_valid": answer_valid,
               "degenerate": degen["degenerate"], "degeneracy": degen, "hit_token_cap": bool(n_gen >= args.max_new_tokens),
               "max_new_tokens": args.max_new_tokens, "gen_chars": len(text), "think_chars": len(think_text),
               "think_tokens": (len(tok(think_text, add_special_tokens=False).input_ids) if tok else None),
               "pred": pred, "score": prf(pred, m.get("gold", [])),
               "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": gm.get("seed")},
               "chunk_wall_s": gm.get("chunk_wall_s"), "chunk_n": gm.get("chunk_n"), "tensor_parallel": gm.get("tensor_parallel"),
               "packed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "trace.txt").exists():
            (d / "trace.txt").write_text(text)
        (d / "record.json").write_text(json.dumps(rec, indent=2))
        n_new += 1
    print(f"pack {run_id}: {len(gens)} generations, {n_new} packed, {n_skip} already had record.json, {n_unknown} not in manifest; "
          f"{len(man)} in manifest", flush=True)


if __name__ == "__main__":
    main()
