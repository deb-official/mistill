#!/usr/bin/env python3
"""DT-005 programming pilot (record §6.5) -- scripts/dt004/dt004_pools.py for any registry task: serialise the student head pools
BEFORE any training, with the trainer's own code (`train_student.student_pools`), in the `--pool-file` format the trainer reads back
and enforces: the MISTILL pool (`--heads hd`) and the matched random-head pool 0 (`--heads random --pool-seed 0`: the MISTILL pool's
weight profile on heads drawn once from the student's whole ranking; one pool, frozen across seeds -- a configuration comparison,
not superiority over random pools in general), both from the UNTRAINED student's own ranking at the pilot's site (the r1
first-mention ranking: `head_sets_contrast_trace.json`), k 40, tau_scale 1.0. Writes <out>/{mistill_hd,randheads_pool0}.json.

  python scripts/dt005/pilot_pools.py --task bigcodebench_tci_r1 --head-sets $A/DT-005/pilot/HD-S-Qwen3-4B-r1/head_sets_contrast_trace.json \
      --model $D/models/Qwen3-4B --out $A/DT-005/pilot/pools
"""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[2] / "src"))
from train_student import student_pools          # noqa: E402
from mistill.tasks import TASK_NAMES, get_task   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASK_NAMES); ap.add_argument("--head-sets", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=40); ap.add_argument("--tau-scale", type=float, default=1.0)
    a = ap.parse_args()
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    nl, nh = int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); task = get_task(a.task)
    for name, mode, seed in (("mistill_hd", "hd", 0), ("randheads_pool0", "random", 0)):
        raw = student_pools(a.head_sets, "", a.k, a.tau_scale, mode, seed, nl, nh, task=task)
        meta = {"task": a.task, "heads_mode": mode, "pool_seed": seed, "k": a.k, "tau_scale": a.tau_scale, "head_sets": a.head_sets,
                "locus_sets": "", "n_layers": nl, "n_heads": nh, "written_by": "scripts/dt005/pilot_pools.py (before training)",
                "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out / f"{name}.json").write_text(json.dumps({"meta": meta, "pools": raw}, indent=1))
        print(name, {k: len(w) for k, w in raw.items()}, {k: max(w.items(), key=lambda kv: kv[1]) for k, w in raw.items() if w})
    return 0


if __name__ == "__main__":
    sys.exit(main())
