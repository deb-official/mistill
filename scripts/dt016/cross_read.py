#!/usr/bin/env python3
"""DT-016 B1: read the fixed-ranking by checkpoint crossing on SmolLM3-3B bf16.

  PYTHONPATH=src python scripts/dt016/cross_read.py --artifacts "$A" \
    --cross-artifacts /scratch/.../tree/artifacts --out /scratch/.../B1_RESULT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import m4_audit as M
from cross_manifest import STUDENT, cells

ROOT = Path(__file__).resolve().parents[2]


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_paths(shared: Path, cross: Path, seed: int, ranking: str):
    cot = f"{STUDENT}__vanilla_bf16__s{seed}"
    mistill = f"{STUDENT}__mech__s{seed}"
    if ranking == "base":
        return cross / f"M6X-{mistill}__rank-base", cross / f"M6X-{cot}__rank-base"
    if ranking == "cot":
        return cross / f"M6X-{mistill}__rank-cot", shared / f"M6-{cot}"
    if ranking == "mistill":
        return shared / f"M6-{mistill}", cross / f"M6X-{cot}__rank-mistill"
    raise ValueError(ranking)


def mirror(path_a, path_b, got, key, k):
    expected_a = M.m4_paired.per_note(path_a, "P2C", k, "global", 1.0)
    expected_b = M.m4_paired.per_note(path_b, "P2C", k, "global", 1.0)
    expected_joint = set(expected_a) & set(expected_b)
    for note in list(expected_joint):
        events_a = [json.loads(line) for line in (path_a / note / "events.jsonl").read_text().splitlines() if line.strip()]
        events_b = [json.loads(line) for line in (path_b / note / "events.jsonl").read_text().splitlines() if line.strip()]
        if M.identities(events_a) != M.identities(events_b):
            expected_joint.remove(note)
    if set(got) != expected_joint:
        raise SystemExit(f"cross mirror coverage mismatch: {key}")
    for note, (a, b) in got.items():
        if abs(a - expected_a[note]) > 1e-12 or abs(b - expected_b[note]) > 1e-12:
            raise SystemExit(f"cross mirror value mismatch: {key}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--cross-artifacts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    shared, cross, out = Path(args.artifacts), Path(args.cross_artifacts), Path(args.out)
    if out.exists():
        raise SystemExit(f"result exists: {out}")
    lock = {
        "base_commit": (ROOT / "COMMIT").read_text().strip(),
        "reader_sha256": sha(Path(__file__)), "audit_reader_sha256": sha(ROOT / "scripts/dt016/m4_audit.py"),
        "plan_sha256": sha(ROOT / "PLAN/DT-016-M4-VALIDATION.md"),
        "n_boot": args.n_boot, "seed": args.seed,
    }
    rankings = ("base", "cot", "mistill")
    per_ranking, pair_blocks = {}, {rank: [] for rank in rankings}
    for ranking in rankings:
        series = []
        for seed in range(3):
            path_a, path_b = pair_paths(shared, cross, seed, ranking)
            public, values = M.pair_read(
                shared, STUDENT, "mech", "vanilla_bf16", seed, (40,), 1.0, {},
                cell_a=path_a.name, cell_b=path_b.name, path_a=str(path_a), path_b=str(path_b),
            )
            mirror(path_a, path_b, values[40]["per_arm_gate"]["normalized"], f"{ranking}|s{seed}", 40)
            public["ranking"] = ranking
            pair_blocks[ranking].append(public)
            series.append(values)
        metrics = {}
        for population in ("per_arm_gate", "common", "unique_query", "first_mention", "repeat_mention"):
            if not any(population in values[40] for values in series):
                continue
            metrics[population] = {
                metric: M.clustered([values[40][population][metric] for values in series], args.n_boot, args.seed)
                for metric in M.METRICS if any(metric in values[40][population] for values in series)
            }
        per_ranking[ranking] = {"metrics": metrics}
        print(f"read {ranking}: {metrics['common']['normalized']['mean']:+.4f}")
    reading = {}
    for ranking in rankings:
        common = per_ranking[ranking]["metrics"]["common"]
        n, raw, ros = common["normalized"], common["raw_ki_gain"], common["ratio_of_sums"]
        pair_means = [p["ks"]["40"]["points"]["common"]["normalized"]["mean"] for p in pair_blocks[ranking]]
        signs = {(n["mean"] > 0) - (n["mean"] < 0), (raw["mean"] > 0) - (raw["mean"] < 0),
                 (ros["mean"] > 0) - (ros["mean"] < 0)}
        reading[ranking] = {
            "positive": n["lo"] > 0 and all(x > 0 for x in pair_means),
            "large": n["mean"] >= 0.10,
            "raw_supported": len(signs) == 1,
            "per_pair_means": pair_means,
        }
    reading["ranking_robust"] = all(row["positive"] for row in list(reading.values())[:3])
    means = [per_ranking[rank]["metrics"]["common"]["normalized"]["mean"] for rank in rankings]
    reading["ranking_source_range"] = max(means) - min(means)
    overlaps = {}
    for seed in range(3):
        rankings_json = {}
        for row in cells():
            if row["seed"] == seed:
                rankings_json[row["ranking"]] = json.loads((shared / row["sets"]).read_text())["P2C"]["ranking_contrast"][:40]
        overlaps[str(seed)] = {
            a: {b: len(set(rankings_json[a]) & set(rankings_json[b])) for b in rankings if b != a}
            for a in rankings
        }
    result = {
        "lock": lock, "student": STUDENT, "kind": "P2C", "k": 40, "rankings": per_ranking,
        "pairs": pair_blocks, "reading": reading, "top40_overlaps": overlaps,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"wrote {out}; ranking_robust={reading['ranking_robust']}; base_large={reading['base']['large']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
