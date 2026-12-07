#!/usr/bin/env python3
"""DT-004 Stage 5 (memo B2 §1b §4): serialise the student head pools BEFORE any training, with the trainer's own code
(`train_student.student_pools`), in the `--pool-file` format the trainer reads back and enforces: the MISTILL pool (`--heads hd`) and
RandHeads pool 0 (`--heads random --pool-seed 0`), both from `HD-MQ-base`'s final-line ranking (k 40, tau_scale 1.0, the student's
layer / head counts from its config). Writes DT-004/pools/{mistill_hd,randheads_pool0}.json.

  python scripts/dt004/dt004_pools.py --head-sets $A/HD-MQ-base/head_sets_contrast_final.json --model $D/models/Qwen3-4B --out $A/DT-004/pools
"""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[2] / "src"))
from train_student import student_pools          # noqa: E402
from mistill.tasks import get_task               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-sets", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=40); ap.add_argument("--tau-scale", type=float, default=1.0)
    a = ap.parse_args()
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    nl, nh = int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); task = get_task("musique")
    for name, mode, seed in (("mistill_hd", "hd", 0), ("randheads_pool0", "random", 0)):
        raw = student_pools(a.head_sets, "", a.k, a.tau_scale, mode, seed, nl, nh, task=task)
        meta = {"heads_mode": mode, "pool_seed": seed, "k": a.k, "tau_scale": a.tau_scale, "head_sets": a.head_sets, "locus_sets": "", "n_layers": nl,
                "n_heads": nh, "written_by": "scripts/dt004/dt004_pools.py (DT-004 Stage 5, before training)", "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out / f"{name}.json").write_text(json.dumps({"meta": meta, "pools": raw}, indent=1))
        print(name, {k: len(w) for k, w in raw.items()}, "top P2:", max(raw["P2"].items(), key=lambda kv: kv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
