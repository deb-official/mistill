#!/usr/bin/env python3
"""DT-005 pilot: training health per run (record §6.5; the rule: read every lane's loss TRAJECTORY, not only its step count).
Reads copies of <run>/metrics.jsonl pulled to the laptop -- training losses and the generation probe only, no pilot outcome.
Per run: the last logged step / total, s/step and ETA over the last 25 logged points (each the trainer's mean over --log-every
steps, default 5), CE / KL / P2 (attention, interaction) as the mean of the first 10 and the last 25 points with min / max, non-finite values, steps logged twice (a replay after a resume) or missing,
the peak GPU memory, and the probes (new tokens, has_code, code lines). Flags: NONFINITE, CE_RISING / P2_RISING (last-25 mean
> 1.25 x the first-10 mean), PROBE_COLLAPSE (new tokens < 50% of the first probe), GAP (missing points on the logging grid).
  ssh explorer 'cd $P/runs && tar cf - *__s[01]/metrics.jsonl' | tar xf - -C <dir>
  python scripts/dt005/pilot_health.py --runs <dir> [--total 500]
"""
import argparse, json, math
from pathlib import Path


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--total", type=int, default=500)
    a = ap.parse_args(); bad = 0
    for m in sorted(Path(a.runs).glob("*/metrics.jsonl")):
        steps, probes, seen, dup, nonfinite = {}, [], set(), 0, 0
        for line in m.read_text().splitlines():
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if r.get("kind") == "probe":
                probes.append(r); continue
            if "step" not in r: continue
            s = r["step"]; dup += s in seen; seen.add(s); steps[s] = r
            nonfinite += any(isinstance(x, float) and not math.isfinite(x) for x in r.values())
        if not steps:
            print(f"{m.parent.name}: no steps logged"); continue
        order = sorted(steps); last = order[-1]; first10, last25 = order[:10], order[-25:]
        iv = min((y - x for x, y in zip(order, order[1:])), default=1); gaps = sorted(set(range(order[0], last + 1, iv)) - set(order))
        dt = [(steps[y]["elapsed"] - steps[x]["elapsed"]) / (y - x) for x, y in zip(last25, last25[1:]) if steps[y]["elapsed"] > steps[x]["elapsed"]]
        sps = mean(dt); eta_h = (a.total - last) * sps / 3600 if dt else float("nan")
        col = lambda k, ss: [steps[s][k] for s in ss if k in steps[s]]
        flags = []
        if nonfinite: flags.append(f"NONFINITE x{nonfinite}")
        if gaps: flags.append(f"GAP {len(gaps)} (first {gaps[:5]})")
        out = [f"{m.parent.name}: step {last}/{a.total}, {sps:.1f} s/step, ETA {eta_h:.2f} h, logged twice {dup}, "
               f"peak {max(col('peak_gib', order)):.1f} GiB"]
        for k in ("ce", "kl", "P2_attn", "P2_inter", "loss"):
            f10, l25, allv = col(k, first10), col(k, last25), col(k, order)
            if not allv or max(allv) == 0:
                continue
            out.append(f"  {k:8s} first-10 {mean(f10):.4f}  last-25 {mean(l25):.4f}  min {min(allv):.4f}  max {max(allv):.4f}")
            if k in ("ce", "P2_attn") and len(order) >= 35 and mean(l25) > 1.25 * mean(f10):
                flags.append(f"{'CE' if k == 'ce' else 'P2'}_RISING")
        if probes:
            p0 = probes[0].get("probe_new_tokens", 0)
            out.append("  probes " + "; ".join(f"step {p['step']}: new {p.get('probe_new_tokens')} code {p.get('probe_has_code')} "
                                               f"lines {p.get('probe_code_lines')}" for p in probes[-4:]))
            if p0 and probes[-1].get("probe_new_tokens", 0) < 0.5 * p0:
                flags.append("PROBE_COLLAPSE")
        out[0] += f"; flags: {', '.join(flags) if flags else 'none'}"; bad += bool(flags)
        print("\n".join(out))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
