#!/usr/bin/env python3
"""DT-005 characterization LOCK (the author's gates 1 -> 2, 2026-10-28; record §6.5): after gate 1, before any fresh confirmation output.
(1) Gate 1's verdict per task from the r1 calibration on b1 (CAUSAL_b1_P2C.json, k = 40), by the record's §1.5 bands: CALIBRATED =
ranked - random recovery > 0 with the 95% interval above 0 AND both split halves positive AND the all-heads ceiling |all - clean| median
< 0.05 nat AND >= 50% of P2C events evaluable; INCONCLUSIVE = the interval contains 0; NOT CALIBRATED = the point estimate <= 0.
(2) Only if every task is CALIBRATED: CHAR_LOCK.json fixes, before fresh outputs, the extractor (task names, code commit, the adapters'
sha256), the ranking data (manifests' sha256), the frozen head sets (sha256), the fresh inputs (manifests' sha256), the budgets
(primary k = 40; 8 for continuity; 100 the sufficiency curve), the controls, the donor rule, evaluability, the estimands and the
read-back panels and contrasts. gate2_confirm.sbatch refuses unless every hash still matches. Otherwise exit 1: pause and diagnose.
  python scripts/dt005/char_lock.py --artifacts $A --data $D/data --out $A/CHAR_LOCK.json
DT-006 codiesp (its own lock, the same bands; the gates write under $A/DT-005/codiesp):
  python scripts/dt005/char_lock.py --tasks codiesp --artifacts $A/DT-005 --data $D/data --out $A/DT-005/CHAR_LOCK_codiesp.json
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

ALL_TASKS = {"eurlex_to_r1": ("eurlex57k", "b0"), "bigcodebench_tci_r1": ("bigcodebench", "b02"), "codiesp": ("codiesp", "b0")}
DEFAULT_TASKS = ("eurlex_to_r1", "bigcodebench_tci_r1")
CODE = ["src/mistill/tasks/labelset.py", "src/mistill/tasks/bigcodebench.py", "src/mistill/tasks/codiesp.py", "src/mistill/tasks/__init__.py", "scripts/attribute_heads.py",
        "scripts/read_attribution.py", "scripts/knockin_bins.py", "scripts/dt005/screen_causal_read.py", "scripts/dt005/screen_readback.py",
        "scripts/dt005/readback_paired.py", "scripts/dt005/null_view.py", "scripts/dt005/gate2_confirm.sbatch", "scripts/dt005/dt005_stageb.sbatch"]
DONOR_RULE = {"eurlex_to_r1": "same-kind, a different target (eurlex_to_r1)", "bigcodebench_tci_r1": "the clinical rule: P2 <-> P2C, a different target",
              "codiesp": "the clinical rule: P2 <-> P2C, a different target (P1 donors from another chapter letter)"}
NATIVE = {"eurlex_to_r1": "EURLEX: the teacher's micro-F1 against the frozen simple reference", "bigcodebench_tci_r1": "programming: the teacher's pass@1 in the AICR sandbox",
          "codiesp": "CodiEsp-D: the teacher's micro-F1 against the frozen simple reference (screen_native.py --task codiesp)"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verdict(c):
    s = c["summary"]; r = s["by_k"]["40"]["rec"]; m, lo, hi = r["global_minus_random"]
    halves = r.get("split_half_diff") or []
    checks = {"interval_above_0": lo > 0, "both_halves_positive": bool(halves) and all(h > 0 for h in halves),
              "ceiling_median_lt_0.05": s["ceiling_abs_median"] < 0.05, "evaluable_events_ge_50pct": s["events_evaluable"] >= 0.5 * s["events"]}
    v = "CALIBRATED" if all(checks.values()) else ("NOT CALIBRATED" if m <= 0 else "INCONCLUSIVE")
    return v, checks, {"ranked_minus_random": [m, lo, hi], "split_halves": halves, "inputs_beat_random": r["global_beats_random_inputs"],
                       "inputs_evaluable": s["inputs_evaluable"], "inputs_run": s["inputs_run"], "events_evaluable": s["events_evaluable"],
                       "events": s["events"], "ceiling_abs_median": s["ceiling_abs_median"], "median_recovery_k40": r["global"],
                       "necessity_k40": s["by_k"]["40"]["nec"]["global"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS), help="comma-separated extractor names to lock together (default: the DT-005 pair; DT-006: codiesp)")
    a = ap.parse_args()
    A, Dd = Path(a.artifacts), Path(a.data)
    TASKS = {t: ALL_TASKS[t] for t in a.tasks.split(",") if t}
    gate1, ok = {}, True
    for t, (ds, rb) in TASKS.items():
        c = json.loads((A / t / "CAUSAL_b1_P2C.json").read_text())
        v, checks, nums = verdict(c); gate1[t] = {"verdict": v, "checks": checks, **nums}; ok &= v == "CALIBRATED"
        print(f"{t}: {v} {checks} ranked-random {nums['ranked_minus_random']}")
    if not ok:
        Path(str(a.out) + ".GATE1_FAILED.json").write_text(json.dumps(gate1, indent=1))
        print("GATE 1 NOT PASSED: no lock written; pause and diagnose (the author's §4)"); return 1
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    lock = {"fixed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "written_by": "scripts/dt005/char_lock.py", "code_commit": commit,
            "code_sha256": {f: sha(repo / f) for f in CODE if (repo / f).exists()}, "gate1": gate1, "tasks": {}}
    for t, (ds, rb) in TASKS.items():
        lock["tasks"][t] = {
            "extractor": t, "site": "trace (first mention)", "ranking_batch": rb,
            "ranking_manifest_sha256": sha(Dd / ds / "screen" / rb / "manifest.jsonl"),
            "head_sets": f"{t}/HD-rank-{rb}/head_sets_contrast_trace.json", "head_sets_sha256": sha(A / t / f"HD-rank-{rb}" / "head_sets_contrast_trace.json"),
            "ranking_inputs_rule": "inputs without a NULL baseline left out of the contrast (null_view.py), counted",
            "fresh_inputs": f"{ds}/screen/conf", "fresh_manifest_sha256": sha(Dd / ds / "screen" / "conf" / "manifest.jsonl"),
            "budgets": {"primary_k": 40, "continuity_k": 8, "sufficiency_k": 100},
            "controls": "count-matched random heads per budget (the pass's seeded draw), the ranked bottom-k, the all-heads knock-in (ceiling)",
            "donor_rule": DONOR_RULE[t],
            "evaluability": "all-heads - corrupt >= 1 nat (min_range 1.0)",
            "estimands": "per input the mean recovery (patched - corrupt) / (all - corrupt) over its evaluable events; the median over inputs; "
                         "ranked - random paired by input (bootstrap 10,000, seed 0); necessity (clean - ablated) / |clean|; the inputs above "
                         "random; full and evaluable denominators",
            "readback": "P2C top-40 / P2C bottom-40 / P2 top-40 / 40 random heads; mass on Y's earlier namings (trace_alt, primary) and Y's "
                        "candidate line (cand_alt); paired top - control by input (readback_paired.py)",
            "native": NATIVE[t]}
    Path(a.out).write_text(json.dumps(lock, indent=1)); print(f"CHAR_LOCK written {a.out}"); return 0


if __name__ == "__main__":
    sys.exit(main())
