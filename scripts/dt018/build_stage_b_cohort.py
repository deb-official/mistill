#!/usr/bin/env python3
"""Build and finalize the protected DT-018 Stage B fresh-patient cohort on AICR."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE_B_DEPS = ROOT.parent / "stage_b_deps"
if STAGE_B_DEPS.is_dir():
    sys.path.insert(0, str(STAGE_B_DEPS))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/dt018"))
from build_mimic_trace_set_v2 import SEED, block_of, build_inventory, build_pool, select_diverse, strip_dx  # noqa: E402
from stage_b import N_CANDIDATES, N_NOTES, read_json, sha256, write_json  # noqa: E402
from train_student import load_corpus  # noqa: E402


def manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in (Path(path) / "manifest.jsonl").read_text().splitlines() if line.strip()]


def write_manifest(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"protected manifest exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def subject_mapping(csv_path: Path) -> dict[str, int]:
    frame = pd.read_csv(csv_path, usecols=["note_id", "subject_id"])
    return {str(row.note_id): int(row.subject_id) for row in frame.itertuples()}


def prior_exclusions(dtk: Path, validation: Path, targets: Path, traces: Path,
                     subject_by_note: dict[str, int] | None = None) -> dict:
    dtk_rows = manifest(dtk)
    validation_rows = manifest(validation)
    train_rows = [row for row in dtk_rows if row.get("split") == "train"]
    test_rows = [row for row in dtk_rows if row.get("split") == "test"]
    by_id = {row["example_id"]: row for row in dtk_rows}
    actual = load_corpus(dtk, traces, targets, "train")
    train_ids = [row["example_id"] for row in actual]
    if len(train_rows) != 500 or len(test_rows) != N_NOTES or len(validation_rows) != 100 or len(train_ids) != 493:
        raise ValueError("prior partition sizes differ from 500/150/100 and the actual 493 training examples")
    selected = {
        "training": train_ids,
        "validation": [row["example_id"] for row in validation_rows],
        "current_test": [row["example_id"] for row in test_rows],
    }
    def subject(row):
        if "subject_id" in row:
            return int(row["subject_id"])
        if subject_by_note is None or str(row.get("note_id")) not in subject_by_note:
            raise ValueError("a prior manifest row lacks a resolvable subject_id")
        return int(subject_by_note[str(row["note_id"])])

    subjects = {
        "training": {subject(by_id[example]) for example in selected["training"]},
        "validation": {subject(row) for row in validation_rows},
        "current_test": {subject(row) for row in test_rows},
    }
    all_subjects = set().union(*subjects.values())
    all_notes = set().union(*(set(examples) for examples in selected.values()))
    return {
        "dtk_rows": dtk_rows,
        "validation_rows": validation_rows,
        "train_ids": train_ids,
        "selected": selected,
        "subjects": subjects,
        "all_subjects": all_subjects,
        "all_notes": all_notes,
        "counts": {key: len(examples) for key, examples in selected.items()},
        "excluded_patients": len(all_subjects),
    }


def write_hash_manifest(paths, out: Path) -> None:
    paths = sorted({str(Path(path).resolve()) for path in paths})
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"hash-manifest inputs missing: {len(missing)}")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"hash manifest exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{sha256(Path(path))}  {path}\n" for path in paths))


def verify_hash_manifest(path: Path) -> int:
    count = 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        target = Path(name)
        if not target.is_file() or sha256(target) != expected:
            raise ValueError("protected input hash verification failed")
        count += 1
    if not count:
        raise ValueError("empty protected input hash manifest")
    return count


def example_files(data: Path, rows: list[dict], names=("note.txt",)) -> list[Path]:
    paths = []
    for row in rows:
        for name in names:
            paths.append(Path(data) / row["example_id"] / name)
    return paths


def build_candidates(args) -> dict:
    dtk = Path(args.dtk)
    validation = Path(args.validation)
    targets = Path(args.targets)
    traces = Path(args.traces)
    out = Path(args.out)
    prior = prior_exclusions(dtk, validation, targets, traces, subject_mapping(Path(args.csv)))
    df = pd.read_csv(args.csv)
    df["dx"] = df.icd10_diag.fillna("[]").apply(lambda value: re.findall(r"'([^']+)'", value))
    inventory, desc = build_inventory(df)
    for old in (dtk, validation):
        if read_json(old / "inventory.json") != [list(item) for item in inventory]:
            raise ValueError(f"inventory drifted from {old.name}")
    test_rows = df[df["split"] == "test"]
    word_rows = test_rows[test_rows.num_words.between(800, 2500)].copy()
    word_rows["n_dx"] = word_rows.dx.apply(lambda codes: sum(1 for code in codes if code in desc))
    label_rows = word_rows[word_rows.n_dx.between(5, 25)]
    pool = build_pool(df, desc)
    if len(pool) != len(label_rows):
        raise ValueError("inclusion-count reconstruction differs from the corpus builder")
    pool["gold"] = pool.dx.apply(lambda codes: [code for code in codes if code in desc])
    available = pool[~pool.note_id.isin(prior["all_notes"]) & ~pool.subject_id.isin(prior["all_subjects"])]
    excluded_rows = prior["dtk_rows"] + prior["validation_rows"]
    seen_blocks = {block for row in excluded_rows for code in row["gold"]
                   if (block := block_of(code))}
    picks = select_diverse(available, args.candidates, seen_blocks, random.Random(SEED))
    if len(picks) != args.candidates:
        raise ValueError(f"only {len(picks)} fresh candidates are available")
    if len({int(row["subject_id"]) for row in picks}) != args.candidates:
        raise ValueError("candidate cohort is not one note per patient")
    if {int(row["subject_id"]) for row in picks} & prior["all_subjects"]:
        raise ValueError("candidate cohort overlaps a prior patient")
    rows = []
    for index, row in enumerate(sorted(picks, key=lambda item: item["note_id"])):
        example = f"{args.id_prefix}_test_{index:03d}_nodx"
        note, removed = strip_dx(str(row["text"]))
        directory = out / example
        if directory.exists():
            raise FileExistsError(f"candidate output exists: {directory}")
        directory.mkdir(parents=True)
        (directory / "note.txt").write_text(note)
        rows.append({
            "example_id": example,
            "split": "test",
            "arm": "nodx",
            "note_id": row["note_id"],
            "subject_id": int(row["subject_id"]),
            "gold": row["gold"],
            "n_gold": len(row["gold"]),
            "stratum": int(row["stratum"]),
            "dx_section_removed": bool(removed),
            "note_chars": len(note),
            "note_sha256": hashlib.sha256(note.encode()).hexdigest()[:16],
        })
    write_manifest(out / "manifest.jsonl", rows)
    (out / "inventory.json").write_text(json.dumps(inventory))
    subjects = sorted(prior["all_subjects"] | {row["subject_id"] for row in rows})
    (out / "subjects.json").write_text(json.dumps(subjects))
    exclusion_paths = [dtk / "manifest.jsonl", validation / "manifest.jsonl", validation / "inventory.json"]
    for example in prior["train_ids"]:
        exclusion_paths.extend([targets / f"{example}.pt", traces / "examples" / example / "record.json"])
    write_hash_manifest(exclusion_paths, out / "exclusion_inputs.sha256")
    write_hash_manifest([out / "manifest.jsonl", out / "inventory.json", out / "subjects.json",
                         *example_files(out, rows), out / "exclusion_inputs.sha256"], out / "cohort_base_inputs.sha256")
    result = {
        "format": "dt018_stage_b_cohort_candidates_v1",
        "PASS": True,
        "selection_seed": SEED,
        "candidate_notes": len(rows),
        "final_target_notes": args.final_notes,
        "candidate_distinct_patients": len({row["subject_id"] for row in rows}),
        "patient_disjoint_from_prior_partitions": True,
        "screen": {
            "raw_rows": len(df),
            "test_split_rows": len(test_rows),
            "word_inclusion_excluded": len(test_rows) - len(word_rows),
            "label_inclusion_excluded": len(word_rows) - len(label_rows),
            "eligible_pool_rows": len(pool),
            "excluded_prior_patient_rows": len(pool) - len(available),
            "available_rows": len(available),
            "available_patients": int(available.subject_id.nunique()),
        },
        "prior_exclusions": {
            "counts": prior["counts"],
            "excluded_patients": prior["excluded_patients"],
            "training_source": "train_student.load_corpus with the frozen CoT targets and TR-008 quality filters",
        },
        "exclusion_counts": {
            "not_test_split": len(df) - len(test_rows),
            "outside_word_range": len(test_rows) - len(word_rows),
            "outside_label_range": len(word_rows) - len(label_rows),
            "prior_patient_or_note": len(pool) - len(available),
        },
        "strata": dict(sorted(Counter(row["stratum"] for row in rows).items())),
        "note_chars": {
            "min": min(row["note_chars"] for row in rows),
            "max": max(row["note_chars"] for row in rows),
            "median": sorted(row["note_chars"] for row in rows)[len(rows) // 2],
        },
        "hashes": {
            "raw_csv_sha256": sha256(Path(args.csv)),
            "candidate_manifest_sha256": sha256(out / "manifest.jsonl"),
            "inventory_sha256": sha256(out / "inventory.json"),
            "exclusion_inputs_sha256": sha256(out / "exclusion_inputs.sha256"),
        },
        "quality_rule": "after all candidates receive teacher traces, take the first final_target_notes in manifest order passing answer_valid && think_closed && !degenerate",
    }
    write_json(Path(args.screen), result)
    print(f"STAGE_B_CANDIDATES PASS candidates={len(rows)} eligible_pool={len(pool)} available={len(available)} "
          f"prior_training={prior['counts']['training']} prior_validation={prior['counts']['validation']} "
          f"prior_test={prior['counts']['current_test']} patient_disjoint=true")
    return result


def seal_candidates(args) -> None:
    candidate = Path(args.candidate)
    source = Path(args.source)
    rows = manifest(candidate)
    if len(rows) != args.candidates:
        raise ValueError("candidate count changed before sealing")
    for row in rows:
        prompt = candidate / row["example_id"] / "prompt.txt"
        if not prompt.is_file() or hashlib.sha256(prompt.read_bytes()).hexdigest()[:16] != row["prompt_sha256"][:16]:
            raise ValueError("candidate prompt hash mismatch")
    verify_hash_manifest(source / "exclusion_inputs.sha256")
    shutil.copy2(source / "exclusion_inputs.sha256", candidate / "exclusion_inputs.sha256")
    paths = [candidate / "manifest.jsonl", candidate / "inventory.json", candidate / "retrieval.json",
             candidate / "exclusion_inputs.sha256"]
    paths.extend(example_files(candidate, rows, ("note.txt", "prompt.txt", "spans.json")))
    write_hash_manifest(paths, candidate / "cohort_inputs.sha256")
    screen_path = Path(args.screen)
    result = read_json(screen_path)
    result["sealed"] = True
    result["hashes"]["candidate_manifest_sha256"] = sha256(candidate / "manifest.jsonl")
    result["hashes"]["retrieval_sha256"] = sha256(candidate / "retrieval.json")
    result["hashes"]["cohort_inputs_sha256"] = sha256(candidate / "cohort_inputs.sha256")
    write_json(screen_path, result, overwrite=True)
    print(f"STAGE_B_COHORT_SEALED candidates={len(rows)} prompt_hashes={len(rows)}")


def quality_selection(rows: list[dict], records: dict[str, dict], final_notes: int) -> tuple[list[dict], dict]:
    selected = []
    excluded = 0
    for row in rows:
        record = records.get(row["example_id"], {})
        good = record.get("answer_valid") and record.get("think_closed") and not record.get("degenerate")
        if good and len(selected) < final_notes:
            selected.append(row)
        elif not good:
            excluded += 1
    passing = sum(bool(record.get("answer_valid") and record.get("think_closed") and not record.get("degenerate"))
                  for record in records.values())
    counts = {
        "screened_teacher_traces": len(records),
        "quality_excluded": excluded,
        "quality_passing": passing,
        "quality_passing_not_selected": passing - len(selected),
        "answer_invalid": sum(not record.get("answer_valid") for record in records.values()),
        "think_unclosed": sum(not record.get("think_closed") for record in records.values()),
        "degenerate": sum(bool(record.get("degenerate")) for record in records.values()),
        "selected": len(selected),
    }
    return selected, counts


def finalize_cohort(args) -> dict:
    candidate = Path(args.candidate)
    traces = Path(args.traces)
    out = Path(args.out)
    rows = manifest(candidate)
    candidate_meta = read_json(args.candidate_screen)
    if len(rows) != candidate_meta["candidate_notes"] or sha256(candidate / "manifest.jsonl") != candidate_meta["hashes"]["candidate_manifest_sha256"]:
        raise ValueError("candidate manifest differs from the locked cohort screen")
    verify_hash_manifest(candidate / "cohort_inputs.sha256")
    records = {}
    teacher_paths = []
    for row in rows:
        example = row["example_id"]
        record_path = traces / "examples" / example / "record.json"
        trace_path = traces / "examples" / example / "trace.txt"
        if not record_path.is_file() or not trace_path.is_file():
            raise ValueError("all 180 teacher candidates must be generated before cohort finalization")
        records[example] = read_json(record_path)
        teacher_paths.extend([record_path, trace_path])
    selected, quality = quality_selection(rows, records, args.final_notes)
    if len(selected) != args.final_notes:
        failure = {"format": "dt018_stage_b_cohort_v1", "PASS": False, "candidate_screen": candidate_meta,
                   "trace_quality": quality, "final_notes": len(selected),
                   "selection_rule": "no additional patients or outcome-based replacement"}
        write_json(Path(args.out_screen), failure)
        raise ValueError(f"only {len(selected)} candidates passed trace quality; {args.final_notes} required")
    if len({row["subject_id"] for row in selected}) != len(selected):
        raise ValueError("final cohort is not one note per patient")
    prior = prior_exclusions(Path(args.dtk), Path(args.validation), Path(args.targets), Path(args.prior_traces),
                             subject_mapping(Path(args.csv)))
    if {int(row["subject_id"]) for row in selected} & prior["all_subjects"]:
        raise ValueError("final cohort overlaps a prior patient")
    write_manifest(out / "manifest.jsonl", selected)
    shutil.copy2(candidate / "inventory.json", out / "inventory.json")
    propensities = Path(args.dtk) / "propensities.json"
    if propensities.is_file():
        shutil.copy2(propensities, out / "propensities.json")
    subjects = sorted(prior["all_subjects"] | {row["subject_id"] for row in selected})
    (out / "subjects.json").write_text(json.dumps(subjects))
    for row in selected:
        source = candidate / row["example_id"]
        destination = out / row["example_id"]
        destination.mkdir(parents=True, exist_ok=False)
        for name in ("note.txt", "prompt.txt", "spans.json"):
            shutil.copy2(source / name, destination / name)
    retrieval = read_json(candidate / "retrieval.json")
    final_retrieval = {key: value for key, value in retrieval.items()
                       if key in ("retriever_meta", "arm", "topk", "category_completed_top", "seed")}
    final_retrieval.update({
        "n_examples": len(selected),
        "macro_recall": round(sum(row["retriever_recall"] for row in selected) / len(selected), 4),
        "micro_recall": round(sum(row["gold_in_shortlist"] for row in selected) / sum(row["n_gold"] for row in selected), 4),
        "shortlist_size": [min(row["n_candidates"] for row in selected),
                           round(sum(row["n_candidates"] for row in selected) / len(selected), 1),
                           max(row["n_candidates"] for row in selected)],
        "prompt_chars": [min(row["prompt_chars"] for row in selected), max(row["prompt_chars"] for row in selected)],
        "by_split": {"test": {
            "n": len(selected),
            "macro_recall": round(sum(row["retriever_recall"] for row in selected) / len(selected), 4),
            "micro_recall": round(sum(row["gold_in_shortlist"] for row in selected) / sum(row["n_gold"] for row in selected), 4),
        }},
    })
    (out / "retrieval.json").write_text(json.dumps(final_retrieval, indent=2) + "\n")
    final_paths = [out / "manifest.jsonl", out / "inventory.json", out / "subjects.json", out / "retrieval.json",
                   *example_files(out, selected, ("note.txt", "prompt.txt", "spans.json"))]
    if propensities.is_file():
        final_paths.append(out / "propensities.json")
    write_hash_manifest(final_paths, out / "final_inputs.sha256")
    write_hash_manifest(teacher_paths, traces / "teacher_inputs.sha256")
    result = {
        "format": "dt018_stage_b_cohort_v1",
        "PASS": True,
        "candidate_screen": candidate_meta,
        "trace_quality": quality,
        "final_notes": len(selected),
        "final_distinct_patients": len({row["subject_id"] for row in selected}),
        "patient_disjoint_from_prior_partitions": True,
        "prior_partition_counts": prior["counts"],
        "selection_rule": "first 150 trace-quality-passing candidates in locked manifest order; no outcome-based replacement",
        "hashes": {
            "candidate_manifest_sha256": sha256(candidate / "manifest.jsonl"),
            "final_manifest_sha256": sha256(out / "manifest.jsonl"),
            "final_inputs_sha256": sha256(out / "final_inputs.sha256"),
            "teacher_inputs_sha256": sha256(traces / "teacher_inputs.sha256"),
        },
    }
    write_json(Path(args.out_screen), result)
    print(f"STAGE_B_COHORT PASS final={len(selected)} quality_excluded={quality['quality_excluded']} "
          f"distinct_patients={result['final_distinct_patients']} patient_disjoint=true")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--csv", required=True)
    build.add_argument("--dtk", required=True)
    build.add_argument("--validation", required=True)
    build.add_argument("--targets", required=True)
    build.add_argument("--traces", required=True)
    build.add_argument("--out", required=True)
    build.add_argument("--screen", required=True)
    build.add_argument("--candidates", type=int, default=N_CANDIDATES)
    build.add_argument("--final-notes", type=int, default=N_NOTES)
    build.add_argument("--id-prefix", default="dt018b")
    seal = sub.add_parser("seal")
    seal.add_argument("--candidate", required=True)
    seal.add_argument("--source", required=True)
    seal.add_argument("--candidates", type=int, default=N_CANDIDATES)
    seal.add_argument("--screen", required=True)
    final = sub.add_parser("finalize")
    final.add_argument("--candidate", required=True)
    final.add_argument("--candidate-screen", required=True)
    final.add_argument("--traces", required=True)
    final.add_argument("--out", required=True)
    final.add_argument("--out-screen", required=True)
    final.add_argument("--dtk", required=True)
    final.add_argument("--validation", required=True)
    final.add_argument("--targets", required=True)
    final.add_argument("--prior-traces", required=True)
    final.add_argument("--csv", required=True)
    final.add_argument("--final-notes", type=int, default=N_NOTES)
    args = parser.parse_args(argv)
    if args.command == "build":
        build_candidates(args)
    elif args.command == "seal":
        seal_candidates(args)
    elif args.command == "finalize":
        finalize_cohort(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
