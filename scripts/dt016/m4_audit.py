#!/usr/bin/env python3
"""DT-016 Stage A: aggregate M4 gate, raw-margin, and event-composition audit.

Reads stored M6 events.jsonl and patch2.jsonl files and writes only aggregate statistics. No note, trace, generation, or audit-sheet
text is printed or stored. See PLAN/DT-016-M4-VALIDATION.md for the binding estimands and readings.

  PYTHONPATH=src python scripts/dt016/m4_audit.py --artifacts "$A" \
    --audit "$A/REBUTTAL/W3.1/audit" --out "$A/DT-016/M4_AUDIT.json"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import m4_paired  # noqa: E402

PLAN = ROOT / "PLAN" / "DT-016-M4-VALIDATION.md"
IDENTITY = ("kind", "code", "sibling", "mention_index", "char_index", "q", "target_id", "competitor_ids", "N_positions")
METRICS = (
    "normalized", "raw_ki_gain", "ratio_of_sums", "level_clean", "level_corr", "level_all", "level_ki",
    "level_range", "donor_negative", "ki_positive", "all_positive", "flip_from_donor",
)
H = (
    ("SmolLM3-3B", "mech", "vanilla_bf16"),
    ("SmolLM3-3B", "mech_fp32_l0.001", "vanilla"),
    ("Qwen3-4B", "mech", "vanilla_bf16"),
    ("Qwen3-4B", "mech_fp32_l0.01", "vanilla"),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identities(events: list[dict]) -> list[tuple]:
    return [tuple(json.dumps(e.get(k), sort_keys=True) for k in IDENTITY) for e in events]


def load_note(nd: Path) -> tuple[list[dict], dict[int, dict]]:
    events = [json.loads(line) for line in (nd / "events.jsonl").read_text().splitlines() if line.strip()]
    records: dict[int, dict] = defaultdict(lambda: {"ki": {}})
    for line in (nd / "patch2.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = records[row["event"]]
        rec["kind"] = row["kind"]
        if "k" in row:
            if row["config"] == "ki_global":
                rec["ki"][int(row["k"])] = float(row["margin"])
        elif row["config"] in ("clean", "corr", "all"):
            rec[row["config"]] = float(row["margin"])
    return events, dict(records)


def complete(rec: dict, k: int) -> bool:
    return {"clean", "corr", "all"} <= set(rec) and k in rec["ki"]


def usable(rec: dict, min_range: float) -> bool:
    return rec["all"] - rec["corr"] > min_range


def normalized(rec: dict, k: int) -> float:
    return (rec["ki"][k] - rec["corr"]) / (rec["all"] - rec["corr"])


def read_audit_labels(audit: Path | None) -> dict[str, dict[int, str]]:
    if audit is None:
        return {}
    key = {
        row["item_id"]: row
        for row in (json.loads(line) for line in (audit / "audit_key.jsonl").read_text().splitlines() if line.strip())
    }
    out: dict[str, dict[int, str]] = defaultdict(dict)
    with (audit / "audit_labels.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            item = key.get(row.get("item_id", ""))
            label = (row.get("type") or "").strip().lower().replace("/", "-").replace("_", "-")
            if item is None or not label:
                continue
            group = "audit_rejected" if label.startswith("rejec") else "audit_other"
            out[item["note"]][int(item["event"])] = group
    return dict(out)


def empty_series() -> dict:
    return defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))


def add_metric(series: dict, k: int, population: str, metric: str, note: str, a: float, b: float) -> None:
    if math.isfinite(a) and math.isfinite(b):
        series[k][population][metric][note] = (float(a), float(b))


def event_stats(records: list[dict], weights: list[float], k: int) -> dict[str, float]:
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    if not records or total <= 0:
        return {}
    corr = np.asarray([r["corr"] for r in records])
    allm = np.asarray([r["all"] for r in records])
    ki = np.asarray([r["ki"][k] for r in records])
    clean = np.asarray([r["clean"] for r in records])
    ranges = allm - corr
    gains = ki - corr
    mean = lambda x: float(np.dot(w, x) / total)
    return {
        "normalized": mean(gains / ranges),
        "raw_ki_gain": mean(gains),
        "ratio_of_sums": float(np.dot(w, gains) / np.dot(w, ranges)),
        "level_clean": mean(clean),
        "level_corr": mean(corr),
        "level_all": mean(allm),
        "level_ki": mean(ki),
        "level_range": mean(ranges),
        "donor_negative": mean(corr <= 0),
        "ki_positive": mean(ki > 0),
        "all_positive": mean(allm > 0),
        "flip_from_donor": mean((corr <= 0) & (ki > 0)),
    }


def distribution(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    x = np.asarray(values, dtype=float)
    return {
        "n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
        "min": int(x.min()), "max": int(x.max()),
    }


def point_summary(values: dict[str, tuple[float, float]]) -> dict:
    if not values:
        return {"n_notes": 0}
    a = np.asarray([x[0] for x in values.values()])
    b = np.asarray([x[1] for x in values.values()])
    d = a - b
    return {
        "n_notes": len(values), "mean_A": float(a.mean()), "mean_B": float(b.mean()),
        "mean": float(d.mean()), "median": float(np.median(d)),
        "higher": int((d > 0).sum()), "lower": int((d < 0).sum()),
    }


def pair_read(
    art: Path,
    student: str,
    arm: str,
    ref: str,
    seed: int,
    ks: tuple[int, ...],
    min_range: float,
    audit_labels: dict[str, dict[int, str]],
    cell_a: str = "",
    cell_b: str = "",
    path_a: str = "",
    path_b: str = "",
) -> tuple[dict, dict]:
    """Return public pair aggregates and private per-note series used by the clustered read."""
    a_name = cell_a or f"{student}__{arm}__s{seed}"
    b_name = cell_b or f"{student}__{ref}__s{seed}"
    da = Path(path_a) if path_a else art / f"M6-{a_name}"
    db = Path(path_b) if path_b else art / f"M6-{b_name}"
    for path in (da, db):
        if not path.is_dir():
            raise SystemExit(f"missing cell {path}")
    done_a = {p.name for p in da.iterdir() if (p / "pass2.done").exists()}
    done_b = {p.name for p in db.iterdir() if (p / "pass2.done").exists()}
    series = empty_series()
    public = {
        "seed": seed, "arm": a_name, "reference": b_name,
        "notes_A": len(done_a), "notes_B": len(done_b), "notes_joint": len(done_a & done_b),
        "ks": {},
    }
    gate_counts = {k: Counter() for k in ks}
    gate_note_counts = {k: defaultdict(list) for k in ks}
    population_counts = {k: defaultdict(Counter) for k in ks}
    points = {k: defaultdict(dict) for k in ks}
    excluded = {k: 0 for k in ks}
    for note in sorted(done_a & done_b):
        ea, ra = load_note(da / note)
        eb, rb = load_note(db / note)
        same_events = identities(ea) == identities(eb)
        for k in ks:
            if not same_events:
                excluded[k] += 1
                continue
            ids = sorted(
                i for i in set(ra) & set(rb)
                if ra[i].get("kind") == "P2C" and rb[i].get("kind") == "P2C"
                and complete(ra[i], k) and complete(rb[i], k)
            )
            gate_counts[k]["aligned"] += len(ids)
            own_a = [i for i in ids if usable(ra[i], min_range)]
            own_b = [i for i in ids if usable(rb[i], min_range)]
            set_a, set_b = set(own_a), set(own_b)
            common = sorted(set_a & set_b)
            gate_counts[k]["gate_A"] += len(own_a)
            gate_counts[k]["gate_B"] += len(own_b)
            gate_counts[k]["both"] += len(common)
            gate_counts[k]["A_only"] += len(set_a - set_b)
            gate_counts[k]["B_only"] += len(set_b - set_a)
            gate_counts[k]["neither"] += len(ids) - len(set_a | set_b)
            gate_note_counts[k]["A"].append(len(own_a))
            gate_note_counts[k]["B"].append(len(own_b))
            gate_note_counts[k]["both"].append(len(common))
            if own_a and own_b:
                stats_a = event_stats([ra[i] for i in own_a], [1.0] * len(own_a), k)
                stats_b = event_stats([rb[i] for i in own_b], [1.0] * len(own_b), k)
                add_metric(series, k, "per_arm_gate", "normalized", note,
                           stats_a["normalized"], stats_b["normalized"])
            populations: dict[str, tuple[list[int], list[float]]] = {
                "common": (common, [1.0] * len(common)),
            }
            if k == 40 and common:
                q_counts = Counter(ea[i]["q"] for i in common)
                populations["unique_query"] = (common, [1.0 / q_counts[ea[i]["q"]] for i in common])
                first = [i for i in common if int(ea[i]["mention_index"]) == 0]
                repeat = [i for i in common if int(ea[i]["mention_index"]) > 0]
                populations["first_mention"] = (first, [1.0] * len(first))
                populations["repeat_mention"] = (repeat, [1.0] * len(repeat))
                if student == "Qwen3-4B":
                    labels = audit_labels.get(note, {})
                    for group in ("audit_rejected", "audit_other"):
                        selected = [i for i in common if labels.get(i) == group]
                        if selected:
                            populations[group] = (selected, [1.0] * len(selected))
            for population, (selected, weights) in populations.items():
                population_counts[k][population]["events"] += len(selected)
                population_counts[k][population]["effective_events"] += float(sum(weights))
                if not selected:
                    continue
                stats_a = event_stats([ra[i] for i in selected], weights, k)
                stats_b = event_stats([rb[i] for i in selected], weights, k)
                population_counts[k][population]["notes"] += 1
                for metric in METRICS:
                    add_metric(series, k, population, metric, note, stats_a[metric], stats_b[metric])
    for k in ks:
        public["ks"][str(k)] = {
            "notes_excluded_event_mismatch": excluded[k],
            "events": dict(gate_counts[k]),
            "per_note_event_counts": {name: distribution(vals) for name, vals in gate_note_counts[k].items()},
            "populations": {name: dict(counts) for name, counts in population_counts[k].items()},
            "points": {},
        }
        for population in set(series[k]) | set(population_counts[k]):
            public["ks"][str(k)]["points"][population] = {
                metric: point_summary(values) for metric, values in series[k].get(population, {}).items()
            }
    return public, series


def boot1(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def t_interval(pair_means: list[float]) -> dict | None:
    if len(pair_means) < 2:
        return None
    from scipy import stats
    x = np.asarray(pair_means, dtype=float)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    q = float(stats.t.ppf(0.975, len(x) - 1))
    return {"mean": mean, "lo": mean - q * se, "hi": mean + q * se, "n": len(x), "per_pair": pair_means}


def two_level(per_pair: list[dict[str, float]], rng: np.random.Generator, n_boot: int) -> dict | None:
    """Resample seed pairs and one shared note vector, with pairs aligned by note id."""
    if len(per_pair) < 2:
        return None
    ids = sorted(set().union(*per_pair))
    if not ids:
        return None
    matrix = np.full((len(per_pair), len(ids)), np.nan)
    for j, values in enumerate(per_pair):
        for i, note in enumerate(ids):
            if note in values:
                matrix[j, i] = values[note]
    draws = np.full(n_boot, np.nan)
    for b in range(n_boot):
        chosen = rng.integers(0, len(per_pair), len(per_pair))
        idx = rng.integers(0, len(ids), len(ids))
        sampled = matrix[chosen][:, idx]
        counts = np.isfinite(sampled).sum(axis=1)
        means = np.full(len(chosen), np.nan)
        np.divide(np.nansum(sampled, axis=1), counts, out=means, where=counts > 0)
        if np.isfinite(means).all():
            draws[b] = float(np.mean(means))
    valid = np.isfinite(draws)
    pair_means = [math.fsum(x.values()) / len(x) for x in per_pair]
    return {
        "mean": float(np.mean(pair_means)),
        "lo": float(np.percentile(draws[valid], 2.5)) if valid.any() else None,
        "hi": float(np.percentile(draws[valid], 97.5)) if valid.any() else None,
        "n_valid": int(valid.sum()),
    }


def clustered(pair_series: list[dict], n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    by_note: dict[str, list[tuple[float, float]]] = defaultdict(list)
    per_pair = []
    for values in pair_series:
        if not values:
            continue
        notes = sorted(values)
        per_pair.append({n: values[n][0] - values[n][1] for n in notes})
        for note in notes:
            by_note[note].append(values[note])
    notes = sorted(by_note)
    if not notes:
        return {
            "n_notes": 0, "mean_A": None, "mean_B": None, "mean": None, "lo": None, "hi": None,
            "median": None, "higher": 0, "lower": 0, "seed_level": None, "two_level": None,
        }
    a = np.asarray([np.mean([v[0] for v in by_note[n]]) for n in notes])
    b = np.asarray([np.mean([v[1] for v in by_note[n]]) for n in notes])
    d = a - b
    mean, lo, hi = boot1(d, rng, n_boot)
    pair_means = [math.fsum(x.values()) / len(x) for x in per_pair]
    out = {
        "n_notes": len(notes), "mean_A": float(a.mean()) if len(a) else None,
        "mean_B": float(b.mean()) if len(b) else None, "mean": mean, "lo": lo, "hi": hi,
        "median": float(np.median(d)) if len(d) else None,
        "higher": int((d > 0).sum()), "lower": int((d < 0).sum()),
        "seed_level": t_interval(pair_means), "two_level": two_level(per_pair, rng, n_boot),
    }
    return out


def reading(results: dict) -> dict:
    if any(results.get(p, {}).get("normalized", {}).get("n_notes", 0) == 0 for p in ("per_arm_gate", "common")):
        return {"status": "not_computable"}
    stored = results["per_arm_gate"]["normalized"]
    common = results["common"]["normalized"]
    detection = lambda x: 1 if x["lo"] > 0 else (-1 if x["hi"] < 0 else 0)
    sign = lambda x: (x["mean"] > 0) - (x["mean"] < 0)
    return {
        "gate_robust": sign(stored) == sign(common) and detection(stored) == detection(common),
        "raw_supported": len({sign(results["common"][m]) for m in ("normalized", "raw_ki_gain", "ratio_of_sums")}) == 1,
    }


def lock_for(out: Path, args: argparse.Namespace) -> dict:
    payload = {
        "base_commit": (ROOT / "COMMIT").read_text().strip() if (ROOT / "COMMIT").is_file() else "",
        "reader_sha256": sha(Path(__file__)), "plan_sha256": sha(PLAN),
        "paired_reader_sha256": sha(ROOT / "scripts" / "m4_paired.py"),
        "artifacts": str(Path(args.artifacts).resolve()), "audit": str(Path(args.audit).resolve()) if args.audit else None,
        "min_range": args.min_range, "n_boot": args.n_boot, "seed": args.seed, "only": args.only,
    }
    lock_path = out.with_suffix(".lock.json")
    if lock_path.exists():
        if json.loads(lock_path.read_text()) != payload:
            raise SystemExit(f"lock mismatch: {lock_path}")
        return payload
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(payload, indent=1, sort_keys=True))
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--audit", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-range", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="optional zero-based contrast index, for a smoke read")
    ap.add_argument("--test-no-lock", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"result exists, never overwritten: {out}")
    if args.only and args.only not in {str(i) for i in range(len(H))}:
        raise SystemExit(f"--only must be one of 0..{len(H) - 1}")
    lock = None if args.test_no_lock else lock_for(out, args)
    labels = read_audit_labels(Path(args.audit) if args.audit else None)
    selected = [int(args.only)] if args.only else list(range(len(H)))
    result = {"lock": lock, "min_range": args.min_range, "n_boot": args.n_boot, "seed": args.seed, "contrasts": {}}
    for index in selected:
        student, arm, ref = H[index]
        key = f"{student}|{arm}|{ref}"
        pairs, pair_series = [], []
        for seed in range(3):
            public, series = pair_read(Path(args.artifacts), student, arm, ref, seed, (40, 8), args.min_range, labels)
            for k in (40, 8):
                expected_a = m4_paired.per_note(Path(args.artifacts) / f"M6-{student}__{arm}__s{seed}", "P2C", k, "global", args.min_range)
                expected_b = m4_paired.per_note(Path(args.artifacts) / f"M6-{student}__{ref}__s{seed}", "P2C", k, "global", args.min_range)
                got = series[k]["per_arm_gate"]["normalized"]
                for note, (a, b) in got.items():
                    if note not in expected_a or note not in expected_b:
                        raise SystemExit(f"per-arm mirror coverage mismatch: {key} seed {seed} k {k}")
                    if abs(a - expected_a[note]) > 1e-12 or abs(b - expected_b[note]) > 1e-12:
                        raise SystemExit(f"per-arm mirror value mismatch: {key} seed {seed} k {k}")
                expected_joint = set(expected_a) & set(expected_b)
                if set(got) - expected_joint:
                    raise SystemExit(f"per-arm mirror coverage mismatch: {key} seed {seed} k {k}")
                public["ks"][str(k)]["mirror_notes_without_complete_raw_records"] = len(expected_joint - set(got))
            pairs.append(public)
            pair_series.append(series)
        block = {"pairs": pairs, "ks": {}}
        for k in (40, 8):
            populations = sorted(set().union(*(s[k].keys() for s in pair_series)))
            k_block = {"populations": {}}
            for population in populations:
                metrics = sorted(set().union(*(s[k][population].keys() for s in pair_series)))
                summaries = {
                    metric: clustered([s[k][population][metric] for s in pair_series], args.n_boot, args.seed)
                    for metric in metrics
                }
                k_block["populations"][population] = {"metrics": summaries}
            if "common" in k_block["populations"] and "per_arm_gate" in k_block["populations"]:
                flat = {p: v["metrics"] for p, v in k_block["populations"].items()}
                k_block["reading"] = reading(flat)
            block["ks"][str(k)] = k_block
        result["contrasts"][key] = block
        print(f"read {key}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
