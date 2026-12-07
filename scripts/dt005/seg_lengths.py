#!/usr/bin/env python3
"""DT-005 gate 3 (record §6.5): the pilot's exact-resume segment lengths on the measured device, from pilot_reliability.sh's outputs --
both RESUME_CHECK verdicts, then per attention arm the median s / step over the throughput run's logged intervals, the peak-memory growth
per step, the start peak (the larger of the throughput run's first peak and the longest items' peaks), the steps that fit in 85% of the
device's memory (at least 10, at most 120) and SEG = 0.9 x steps x s / step seconds. Writes <reliability>/SEG.json and prints
"SEGJSON {...}"; exit 1 unless both verdicts are PASS (moved here from gates_waiter.sh's inline heredoc, which failed once on 2026-10-28
05:28 for a reason the logged line did not show).
  python scripts/dt005/seg_lengths.py --reliability $A/DT-005/pilot/reliability/NVIDIA_H200
"""
import argparse, json, statistics as st, sys
from pathlib import Path

MEM_GIB = {"NVIDIA_H200": 141, "NVIDIA_H100_80GB_HBM3": 80, "NVIDIA_H100_PCIe": 80}


def rows(p, key):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if f'"{key}"' in l]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reliability", required=True); a = ap.parse_args()
    R = Path(a.reliability); budget = MEM_GIB.get(R.name, 80) * 0.85
    v = {arm: json.loads((R / f"RESUME_CHECK_{arm}.json").read_text())["verdict"] for arm in ("mech", "randheads")}
    out = {"device": R.name, "budget_gib": budget, "verdicts": v}
    for arm in ("mech", "randheads"):
        m = rows(R / f"metrics_tput_{arm}.jsonl", "elapsed"); lg = rows(R / f"metrics_long_{arm}.jsonl", "peak_gib")
        sps = st.median([(b["elapsed"] - x["elapsed"]) / (b["step"] - x["step"]) for x, b in zip(m, m[1:])])
        slope = (m[-1]["peak_gib"] - m[0]["peak_gib"]) / (m[-1]["step"] - m[0]["step"])
        start = max([m[0]["peak_gib"]] + [x["peak_gib"] for x in lg])
        steps = max(10, min(120, int((budget - start) / max(slope, 1e-6))))
        out[arm] = {"s_per_step": round(sps, 2), "gib_per_step": round(slope, 3), "start_peak_gib": round(start, 1), "seg_steps": steps,
                    "SEG": int(steps * sps * 0.9)}
    (R / "SEG.json").write_text(json.dumps(out, indent=1)); print("SEGJSON " + json.dumps(out))
    return 0 if all(x == "PASS" for x in v.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
