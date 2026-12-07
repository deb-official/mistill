#!/usr/bin/env python3
"""DT-004 precision parity (memo B2 §1b §5; playbook rule 41): the `config.json` of every compared pair must be identical outside the keys
that define the arm, the seed and the paths; the recipe keys must take the locked values everywhere; a mech cell's recorded pool must equal
its frozen pool file. Exit 1 on any difference. Counts and keys only.

  python scripts/dt004/config_parity.py --runs $A/DT-004/runs --pools $A/DT-004/pools \\
      --pairs mech_mq_l0.01__s0:vanilla_mq__s0 mech_mq_l0.01__s1:vanilla_mq__s1 mech_mq_l0.01__s2:vanilla_mq__s2 \\
              mech_mq_l0.01__s0:mech_mq_randheads_pool0_l0.01__s0 mech_mq_randheads_pool0_l0.01__s1:vanilla_mq__s1 ...
"""
import argparse, hashlib, json, sys
from pathlib import Path

ARM_KEYS = {"arm", "heads", "lambda_p1", "lambda_p2", "mech_targets", "student_head_sets", "student_locus_sets", "pool_file", "pool_source",
            "pool_matches_draw", "pools", "student_pools", "pool_seed", "pool_seed_effective", "terms", "write_norm", "phases", "k"}
RUN_KEYS = {"seed", "out", "stop_after", "started", "n_examples"}
LOCKED = {"bf16_params": True, "student_devices": 1, "global_batch": 8, "lr": 1e-05, "warmup": 0.05, "epochs": 2, "weight_decay": 0.0,
          "yarn_factor": 1.0, "thinking": True, "task": "musique"}


def sha(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--pools", required=True); ap.add_argument("--student", default="Qwen3-4B")
    ap.add_argument("--pairs", nargs="+", required=True, help="<arm_a__sX>:<arm_b__sY> (run names without the student prefix)")
    a = ap.parse_args(); R = Path(a.runs); bad = 0
    cfg = {}
    def load(n):
        if n not in cfg:
            cfg[n] = json.loads((R / f"{a.student}__{n}" / "config.json").read_text())
        return cfg[n]
    for pr in a.pairs:
        x, y = pr.split(":"); cx, cy = load(x), load(y)
        d = {k: (cx.get(k), cy.get(k)) for k in set(cx) | set(cy) if cx.get(k) != cy.get(k) and k not in ARM_KEYS | RUN_KEYS}
        print(f"{x} vs {y}: {'PARITY' if not d else 'DIFF ' + json.dumps(d)}"); bad += bool(d)
    for n, c in cfg.items():
        off = {k: c.get(k) for k, v in LOCKED.items() if c.get(k) != v}
        if off:
            print(f"{n}: recipe keys off the lock {off}"); bad += 1
        if c.get("arm") == "mech":
            pf = Path(c["pool_file"]); rec = c.get("pools") or c.get("student_pools")
            frozen = json.loads((Path(a.pools) / pf.name).read_text())["pools"]
            same = sha(rec) == sha(frozen)
            print(f"{n}: pool {sha(rec)} {'==' if same else '!='} {pf.name} {sha(frozen)}; pool_matches_draw {c.get('pool_matches_draw')}"); bad += not same
    print("PARITY OK" if not bad else f"PARITY FAIL ({bad})"); return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
