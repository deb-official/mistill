#!/usr/bin/env python3
"""Loss-trajectory health of training runs (user rule 2026-09-21: read every lane's TRAJECTORY, not its step counter).
For each run dir: the logged records of metrics.jsonl (every --log-every steps; the checkpoint's trainer state is not
needed), first -> last ce / kl and, for the mech arm, P1 / P2 and their attn / inter parts, step time, peak memory,
and WARN flags: any non-finite value; ce rising over the last 4 records; P1 or P2 rising over the last 4. One line per run.

  python scripts/dt002/health.py $D/artifacts/DT-002/runs/Qwen3-4B__mech_qwq__s0 $D/artifacts/DT-002/runs/Qwen3-4B__vanilla_bf16_qwq__s0
"""
import json, math, sys
from pathlib import Path


def rising(xs):
    return len(xs) >= 4 and all(b > a for a, b in zip(xs[-4:], xs[-3:]))


def main():
    for d in map(Path, sys.argv[1:]):
        f = d / "metrics.jsonl"
        if not f.exists():
            print(f"{d.name}: no metrics yet"); continue
        r = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if not r:
            print(f"{d.name}: metrics.jsonl empty"); continue
        keys = [k for k in ("loss", "ce", "kl", "P1", "P2", "P1_attn", "P1_inter", "P2_attn", "P2_inter") if k in r[0]]
        warn = []
        if any(isinstance(x.get(k), float) and not math.isfinite(x[k]) for x in r for k in keys):
            warn.append("NON-FINITE")
        for k in ("ce", "P1", "P2"):
            if k in r[0] and rising([x[k] for x in r]):
                warn.append(f"{k} rising x4")
        # step time from consecutive records of the SAME array task: `elapsed` restarts when a task resumes the run
        per = sorted((b["elapsed"] - a["elapsed"]) / (b["step"] - a["step"]) for a, b in zip(r, r[1:]) if b["elapsed"] > a["elapsed"] and b["step"] > a["step"])
        dt = per[len(per) // 2] if per else r[0]["elapsed"] / max(r[0]["step"], 1)
        traj = " ".join(f"{k} {r[0][k]:.3f}->{r[-1][k]:.3f}" for k in keys)
        done = (d / "done").exists()
        print(f"{d.name}: {'DONE ' if done else ''}step {r[-1]['step']} ({len(r)} records, {dt:.0f} s/step, peak {max(x.get('peak_gib', 0) for x in r):.1f} GiB) "
              f"{traj} -> {'WARN ' + ', '.join(warn) if warn else 'OK'}")


if __name__ == "__main__":
    main()
