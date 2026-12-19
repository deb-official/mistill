#!/usr/bin/env python3
"""DT-014 run A, smoke criteria (PLAN/DT-014-R2-RUNS.md §A.4), on the step-1 metrics line of the legacy and near-miss smoke
runs of each student. Step 1's losses are computed before any update, so everything the key does not touch must agree:
  PASS needs, per student: both runs `done`; rows equal (the student row count is the same under both keys); ce, kl, P1 and
  its parts equal within 1e-3 relative; config.json target_key recorded; peak memory printed beside the reference cell's.
  P2 / P2_attn / P2_inter are printed for both keys: they differ iff the 8 notes hold a legacy-key group (informative).
Exit 1 on any failed criterion."""
import argparse, json, sys
from pathlib import Path

REF_PEAK = {"SmolLM3-3B": 38.94, "Qwen3-4B": 53.02}     # peak_gib, last line of <st>__mech__s0/metrics.jsonl
SAME = ("ce", "kl", "P1", "P1_attn", "P1_inter")


def first(run):
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    return rows[0], rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    res, ok = {}, True
    for st in a.students:
        r = {}
        runs = {k: Path(a.runs) / f"{st}__mech_keyfix_smoke_{k}__s0" for k in ("legacy", "nearmiss")}
        for k, d in runs.items():
            if not (d / "done").exists():
                r[f"{k}_done"] = False; ok = False; continue
            r[f"{k}_done"] = True
            r[f"{k}_target_key"] = json.loads((d / "config.json").read_text()).get("target_key")
            r[k], _ = first(d)
        if r.get("legacy_done") and r.get("nearmiss_done"):
            L, N = r["legacy"], r["nearmiss"]
            r["checks"] = {"rows_equal": L["rows"] == N["rows"],
                           **{f"{q}_equal": abs(L.get(q, 0) - N.get(q, 0)) <= 1e-3 * max(1e-6, abs(L.get(q, 0))) for q in SAME},
                           "target_key_recorded": r["legacy_target_key"] == "legacy" and r["nearmiss_target_key"] == "nearmiss"}
            r["p2_changed"] = {q: (L.get(q), N.get(q)) for q in ("P2", "P2_attn", "P2_inter")}
            r["peak_gib"] = {"legacy": L.get("peak_gib"), "nearmiss": N.get("peak_gib"), "reference_s0": REF_PEAK.get(st)}
            r["elapsed_s"] = {"legacy": L.get("elapsed"), "nearmiss": N.get("elapsed")}
            ok = ok and all(r["checks"].values())
        res[st] = r
    res["PASS"] = ok
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
