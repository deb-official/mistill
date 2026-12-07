#!/usr/bin/env python3
"""DT-004 primary step 2, the task gate (memo B2 §1b §8): MISTILL(pick) − CoT-KD official answer macro-F1 on `mq_eval`, every question in the
denominator (invalid outputs scored 0 by the evaluator), paired per question within each seed pair, averaged per question over the three
seed pairs, mean over questions; 95 % percentile bootstrap over base-question groups (10,000 draws, seed 0). Noninferiority: the lower bound
exceeds −margin (0.02, an explicit tolerated loss). Reports the observed difference and interval, per-seed estimates and validity.

  python scripts/dt004/task_gate_read.py --data $D/data/musique/mq_eval --pairs <M_s0 eval dir>:<C_s0 eval dir>,... --out gate.json --md gate.md
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dt004_stats import group_boot, mean_over_pairs   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--pairs", required=True)
    ap.add_argument("--margin", type=float, default=0.02); ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    man = [json.loads(l) for l in (Path(a.data) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if m.get("split", a.split) == a.split]
    ids = [m["example_id"] for m in man]; grp = {m["example_id"]: m["group_id"] for m in man}
    def load(d):
        m = json.loads((Path(d) / "metrics.json").read_text()); f1 = m["per_instance"]["answer_f1"]
        if len(f1) != len(ids):
            raise SystemExit(f"{d}: {len(f1)} per-instance rows vs {len(ids)} questions -- every question must be in the denominator")
        return dict(zip(ids, map(float, f1))), m
    diffs, per_seed, arms = [], [], {}
    for pair in a.pairs.split(","):
        dm, dc = pair.split(":"); fm, mm = load(dm); fc, mc = load(dc)
        d = {q: fm[q] - fc[q] for q in ids}; diffs.append(d)
        per_seed.append({"mistill": dm, "cotkd": dc, "diff": sum(d.values()) / len(d), "f1_mistill": mm["answer_f1"], "f1_cotkd": mc["answer_f1"],
                         "valid_mistill": mm.get("answer_valid_rate"), "valid_cotkd": mc.get("answer_valid_rate")})
    per_q = mean_over_pairs(diffs)
    mean, lo, hi, nq, ng = group_boot(per_q, grp)
    res = {"estimand": "MISTILL(pick) - CoT-KD answer macro-F1 on mq_eval, paired per question, mean over seed pairs", "n_questions": nq, "n_groups": ng,
           "n_seed_pairs": len(diffs), "mean": mean, "ci95": [lo, hi], "margin": a.margin, "noninferior": bool(lo > -a.margin), "per_seed": per_seed,
           "bootstrap": {"unit": "base-question group", "draws": 10000, "seed": 0}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    txt = (f"# Task gate (memo B2 §1b step 2)\n\nMISTILL − CoT-KD answer F1: **{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]** ({nq} questions, {ng} groups, "
           f"{len(diffs)} seed pairs); tolerated loss {a.margin} → noninferiority **{'established' if lo > -a.margin else 'not established'}** "
           f"(a pass permits a loss smaller than the margin; it does not establish unchanged performance).\n\n| seed pair | Δ F1 | F1 MISTILL / CoT-KD | valid |\n|---|---|---|---|\n"
           + "".join(f"| {Path(p['mistill']).name} − {Path(p['cotkd']).name} | {p['diff']:+.4f} | {p['f1_mistill']:.4f} / {p['f1_cotkd']:.4f} | {p['valid_mistill']} / {p['valid_cotkd']} |\n" for p in per_seed))
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)


if __name__ == "__main__":
    main()
