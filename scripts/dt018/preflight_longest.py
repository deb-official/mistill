#!/usr/bin/env python3
"""Run one A-attn step on the longest eligible training note without exposing its identity."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from train_student import chat_prefix, load_corpus  # noqa: E402
from mistill.rope import max_len  # noqa: E402


def longest_note(items, tok, thinking=False):
    measured = []
    for item in items:
        n_prompt = len(tok(chat_prefix(tok, item["prompt"].read_text(), thinking), add_special_tokens=False).input_ids)
        n_trace = len(tok(item["trace"].read_text(), add_special_tokens=False).input_ids)
        measured.append((n_prompt + n_trace, item))
    return max(measured, key=lambda pair: pair[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--mech-targets", required=True)
    ap.add_argument("--pool-file", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--run-name", default="SmolLM3-3B__dt018_longest_aattn_fp32_l0.03__s0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"result exists: {out}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.student)
    items = load_corpus(args.data, args.traces, args.targets, "train", mech_targets=args.mech_targets)
    if len(items) != 493:
        raise ValueError(f"longest-note preflight requires all 493 training notes, got {len(items)}")
    n_tokens, selected = longest_note(items, tok)
    window = max_len(args.student, 1.0)
    if n_tokens > window:
        raise ValueError(f"longest training note exceeds the student window: {n_tokens} > {window}")
    env = {**os.environ, "ARM": "aattn", "LAMBDA": "0.03", "SEED": "0", "SMOKE": "1",
           "SMOKE_RUN_NAME": args.run_name, "ONLY": selected["example_id"],
           "AATTN_TARGETS": args.mech_targets, "AATTN_POOL": args.pool_file, "DT018_LOCK": args.lock}
    subprocess.run(["bash", str(ROOT / "scripts/dt018/cell.sh")], env=env, check=True)
    run = Path(env["MISTILL_DURABLE"]) / "artifacts/DT-018/runs" / args.run_name
    config = json.loads((run / "config.json").read_text())
    done = json.loads((run / "done").read_text())
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    checks = {"one_note": config["n_examples"] == 1, "one_optimizer_step": done["steps"] == 1,
              "corrected_target_key": config["target_key"] == "nearmiss",
              "aattn": (config["heads"] == "attn_mass" and config["terms"] == "attn"
                        and not config["student_head_sets"] and not config["student_locus_sets"]),
              "finite_losses": all(math.isfinite(row.get(key, 0.0)) for row in rows
                                   for key in ("loss", "ce", "kl", "P1", "P2")),
              "fp32_master": config["bf16_params"] is False}
    result = {"format": "dt018_longest_preflight_v1", "n_training_notes_screened": len(items),
              "selected_note_tokens": n_tokens, "seconds": done["seconds"],
              "peak_gib": max(row["peak_gib"] for row in rows), "checks": checks, "PASS": all(checks.values())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return 0 if result["PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
