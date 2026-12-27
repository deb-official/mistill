#!/usr/bin/env python3
"""DT-018 attention-mass rankings on shared, realized validation decisions."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/dt012"))
from attribute_heads import load_model  # noqa: E402
from mistill import aattn as AA  # noqa: E402
from mistill.buckets import token_bucket  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.tasks import get_task  # noqa: E402
from precompute_targets import encode_sequence  # noqa: E402
import build_t_targets as BT  # noqa: E402
import t_teacher_pass as TP  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def note_plan(task, prompt, trace, gold, tok_t, tok_s, inv_t, inv_s, thinking_t, thinking_s, seed, ex, window):
    ids_t, np_t, off_t, text_t = encode_sequence(tok_t, prompt, trace, thinking_t)
    ids_s, np_s, off_s, text_s = encode_sequence(tok_s, prompt, trace, thinking_s)
    coff_t = TG.canonical_offsets(off_t, np_t, text_t, prompt)
    coff_s = TG.canonical_offsets(off_s, np_s, text_s, prompt)
    events_t = AA.extract_events(task, tok_t, inv_t, prompt, trace, gold, seed, ex)
    events_s = AA.extract_events(task, tok_s, inv_s, prompt, trace, [], seed, ex)
    plan_t, plan_s, matched = AA.shared_plans(events_t, events_s, coff_t, coff_s, np_t, np_s,
                                               prompt + trace, window, task.spec)
    buckets = task.build_buckets(prompt, trace)
    side_t = (ids_t, coff_t, torch.tensor(token_bucket(coff_t, buckets)), plan_t)
    side_s = (ids_s, coff_s, torch.tensor(token_bucket(coff_s, buckets)), plan_s)
    return side_t, side_s, matched


def event_rows(plan):
    return [(row.pos, row.pool, row.ev) for phase in plan.rows.values() for row in phase if row.w == 0]


def select_notes(data, traces, split="", limit=0, shard=""):
    data, traces = Path(data), Path(traces)
    rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines() if line.strip()]
    selected = [row for row in rows if (not split or row.get("split") == split)
                and (traces / "examples" / row["example_id"] / "trace.txt").is_file()]
    if limit:
        selected = selected[:limit]
    if shard:
        index, count = (int(x) for x in shard.split("/"))
        selected = selected[index::count]
    if not selected:
        raise ValueError("no validation traces selected; use an empty --split for an already split manifest")
    return selected


def cmd_rank(args):
    task = get_task(args.task)
    data, traces = Path(args.data), Path(args.traces)
    from transformers import AutoTokenizer
    tok_t = AutoTokenizer.from_pretrained(args.teacher_tokenizer)
    tok_s = AutoTokenizer.from_pretrained(args.student_tokenizer)
    inv_t = task.load_inventory(data, tok_t, mode="char")
    inv_s = task.load_inventory(data, tok_s, mode="token")
    selected = select_notes(data, traces, args.split, args.limit, args.shard)
    side = args.side
    model_path = args.teacher_model if side == "teacher" else args.student_model
    model, _ = load_model(model_path, args.teacher_yarn if side == "teacher" else args.student_yarn)
    n_layers, n_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    sums = {kind: torch.zeros(n_layers, n_heads, dtype=torch.float64) for kind in BT.EVENT_KINDS}
    counts = {kind: 0 for kind in BT.EVENT_KINDS}
    used = skipped = matched_total = 0
    start = time.time()
    for row in selected:
        ex = row["example_id"]
        prompt = (data / ex / "prompt.txt").read_text()
        trace = (traces / "examples" / ex / "trace.txt").read_text()
        teacher, student, matched = note_plan(task, prompt, trace, row.get("gold", []), tok_t, tok_s, inv_t, inv_s,
                                               args.teacher_thinking, args.student_thinking, args.seed, ex, args.window)
        ids, offsets, base_tb, plan = teacher if side == "teacher" else student
        erows = event_rows(plan)
        if not erows:
            skipped += 1
            continue
        maps = BT.event_maps(base_tb, offsets, plan.events, len(task.build_buckets(prompt, trace)),
                             [ev for _, _, ev in erows])
        part, count = TP.rank_note(model, list(range(n_layers)), ids, erows, maps, n_heads, n_layers)
        for kind in BT.EVENT_KINDS:
            sums[kind] += part[kind]
            counts[kind] += count[kind]
        matched_total += matched
        used += 1
        if used % 5 == 0 or used == len(selected) - skipped:
            print(f"{side}: {used} ranked notes, {skipped} without events, {time.time() - start:.0f}s", flush=True)
    if not used:
        raise ValueError("no notes with shared realized events")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {"format": "dt018_attention_rank_part_v1", "side": side, "task": args.task,
              "model": str(model_path), "model_config_sha256": sha256(Path(model_path) / "config.json"),
              "teacher_tokenizer": str(args.teacher_tokenizer), "student_tokenizer": str(args.student_tokenizer),
              "data": str(data), "manifest_sha256": sha256(data / "manifest.jsonl"), "traces": str(traces),
              "split": args.split, "teacher_thinking": args.teacher_thinking, "student_thinking": args.student_thinking,
              "seed": args.seed, "window": args.window, "limit": args.limit, "shard": args.shard,
              "notes": used, "empty_notes": skipped, "matched_events": matched_total, "counts": counts,
              "n_layers": n_layers, "n_heads": n_heads, "seconds": time.time() - start,
              "rule": "mean attention mass on decision-region buckets at shared realized event rows; ties by layer,head",
              "sums": {kind: value.tolist() for kind, value in sums.items()}}
    out.write_text(json.dumps(record, indent=1))
    print(f"RANK_PART_OK {side} notes={used} rows={sum(counts.values())} seconds={record['seconds']:.1f}")
    return 0


def merge_parts(parts):
    if not parts:
        raise ValueError("no ranking parts")
    fixed = ("format", "side", "task", "model", "model_config_sha256", "teacher_tokenizer", "student_tokenizer",
             "data", "manifest_sha256", "traces", "split", "teacher_thinking", "student_thinking", "seed", "window",
             "limit", "n_layers", "n_heads", "rule")
    for key in fixed:
        if any(part.get(key) != parts[0].get(key) for part in parts[1:]):
            raise ValueError(f"ranking parts differ on {key}")
    shards = sorted(part["shard"] for part in parts)
    n = int(shards[0].split("/")[1]) if shards[0] else 1
    if shards != sorted(f"{i}/{n}" for i in range(n)) and shards != [""]:
        raise ValueError("incomplete ranking shards")
    merged = {key: parts[0][key] for key in fixed}
    merged.update({key: sum(part[key] for part in parts) for key in ("notes", "empty_notes", "matched_events", "seconds")})
    merged["counts"] = {kind: sum(part["counts"][kind] for part in parts) for kind in BT.EVENT_KINDS}
    sums = {kind: sum(torch.tensor(part["sums"][kind], dtype=torch.float64) for part in parts) for kind in BT.EVENT_KINDS}
    if not merged["notes"] or any(not merged["counts"][kind] for kind in BT.EVENT_KINDS):
        raise ValueError("ranking parts have no notes or an empty event kind")
    merged["ranking"] = BT.ranking_from_sums(sums, merged["counts"], parts[0]["n_layers"], parts[0]["n_heads"])
    merged["mean_region_mass"] = {kind: (sums[kind] / max(merged["counts"][kind], 1)).tolist() for kind in BT.EVENT_KINDS}
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rank = sub.add_parser("rank")
    rank.add_argument("--side", choices=["teacher", "student"], required=True)
    rank.add_argument("--teacher-model", required=True)
    rank.add_argument("--student-model", required=True)
    rank.add_argument("--teacher-tokenizer", required=True)
    rank.add_argument("--student-tokenizer", required=True)
    rank.add_argument("--teacher-yarn", type=float, default=4.0)
    rank.add_argument("--student-yarn", type=float, default=1.0)
    rank.add_argument("--data", required=True)
    rank.add_argument("--traces", required=True)
    rank.add_argument("--split", default="", help="optional manifest split; empty for an already split dataset")
    rank.add_argument("--task", default="icd")
    rank.add_argument("--seed", type=int, default=0)
    rank.add_argument("--window", type=int, default=8)
    rank.add_argument("--teacher-thinking", action="store_true")
    rank.add_argument("--student-thinking", action="store_true")
    rank.add_argument("--limit", type=int, default=0)
    rank.add_argument("--shard", default="")
    rank.add_argument("--out", required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--parts", nargs="+", required=True)
    merge.add_argument("--out", required=True)
    pools = sub.add_parser("pools")
    pools.add_argument("--ranking", required=True)
    pools.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "rank":
        return cmd_rank(args)
    if args.cmd == "merge":
        merged = merge_parts([json.loads(Path(path).read_text()) for path in args.parts])
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merged, indent=1))
        print(f"RANKING_OK {merged['side']} notes={merged['notes']} rows={sum(merged['counts'].values())}")
        return 0
    ranking_path = Path(args.ranking)
    record = AA.pool_file(json.loads(ranking_path.read_text())["ranking"], sha256(ranking_path))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    print(f"POOLS_OK {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
