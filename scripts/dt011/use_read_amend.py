#!/usr/bin/env python3
"""DT-011-USE -- the AMENDMENT 1 and 3 reading (PLAN/DT-011-USE.md §6, AMENDMENTS 1 and 3), descriptive only. Numbers only.

Rows: bf16 MISTILL (Qwen3-4B__mech__s0..s2) seed-average minus
  - uniform attention: Qwen3-4B__mech_uniform_t1__s0 (single seed);
  - Feature-KD: Qwen3-4B__feature_kd__s0..s2, averaged over its three seeds per input before the difference.
Part A (MDACE): the PRIMARY cell (own pool, window role, MAP) with item 8's statistic, codiesp_transfer_read.mean_contrast (per input the
  seed-averaged difference on the common support; 10,000-draw input bootstrap, seed 0; median; sign test). The MISTILL seeds are paired
  with the arm's seed (Feature-KD) or with its one seed repeated (uniform), so the per-input value is MISTILL mean minus arm mean.
Part B: Part B has no per-input statistic; the same reading is applied to its own statistic, use_read.boot_delta_contrast (mean over the
  MISTILL seeds of Delta_MISTILL - Delta_arm; 2,000 note-bootstrap draws, seed 0, refit inside each draw; common notes).
Label: "above" = interval above 0, "below" = interval below 0, else "not distinguished". Changes no §4 reading and not the PRIMARY.
The lock is checked first (exit 3); an existing output is never overwritten.

  python scripts/dt011/use_read_amend.py --root $A/DT-011/USE_read --lock <lock> --out $A/DT-011/USE_RESULT_AMEND
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve()
for p in (HERE.parent, HERE.parents[1] / "dt007", HERE.parents[1] / "dt006"):
    sys.path.insert(0, str(p))
from codiesp_transfer_read import mean_contrast                       # noqa: E402
import lock as LK                                                      # noqa: E402
from use_read import SEEDS, boot_delta_contrast, load_a, per_input_metric  # noqa: E402

MIS = "Qwen3-4B__mech__s{}"
ROWS = {"uniform_attention_s0": ["Qwen3-4B__mech_uniform_t1__s0"],
        "feature_kd_3seed_avg": [f"Qwen3-4B__feature_kd__s{s}" for s in SEEDS]}


def label(ci):
    return "above" if ci[0] > 0 else "below" if ci[1] < 0 else "not distinguished"


def pair(arm_runs):
    """{MISTILL seed: arm run}: the arm's own seed when it has three, its one seed repeated otherwise."""
    return {s: arm_runs[s] if len(arm_runs) == len(SEEDS) else arm_runs[0] for s in SEEDS}


def read_a(root):
    arms = load_a(root, "mdace"); out = {}
    for row, runs in ROWS.items():
        miss = [r for r in [MIS.format(s) for s in SEEDS] + runs if r not in arms]
        if miss:
            out[row] = {"missing": miss}; continue
        A = {s: per_input_metric(arms[MIS.format(s)], "own", "window", "AP") for s in SEEDS}
        B = {s: per_input_metric(arms[r], "own", "window", "AP") for s, r in pair(runs).items()}
        c = mean_contrast(A, B)
        out[row] = {"cell": "bf16 MISTILL seed-avg - arm | own | window | MAP (MDACE)", "arm_runs": runs,
                    "n_inputs_per_run": {r: len(per_input_metric(arms[r], "own", "window", "AP")) for r in [MIS.format(s) for s in SEEDS] + runs},
                    **c, "label": label(c["ci95"]) if c.get("n_inputs") else None}
    return out


def read_b(root):
    def load(arm):
        d = Path(root) / "B" / arm
        return [json.loads(f.read_text()) for f in sorted(d.glob("*.json")) if f.name != "META.json"] if (d / "DONE").exists() else None
    out = {}
    for row, runs in ROWS.items():
        recs = {r: load(r) for r in [MIS.format(s) for s in SEEDS] + runs}
        miss = [r for r, v in recs.items() if v is None]
        if miss:
            out[row] = {"missing": miss}; continue
        A = {s: recs[MIS.format(s)] for s in SEEDS}; B = {s: recs[r] for s, r in pair(runs).items()}
        c = boot_delta_contrast(A, B)
        c.pop("delta_A_ci95", None)
        out[row] = {"cell": "Delta_MISTILL seed-avg - Delta_arm (Part B)", "arm_runs": runs, **c, "label": label(c["ci95"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--lock", required=True); ap.add_argument("--repo", default=str(HERE.parents[2]))
    ap.add_argument("--out", required=True); ap.add_argument("--parts", default="A,B")
    a = ap.parse_args()
    bad = LK.check(a.lock, a.repo)
    if bad:
        print("LOCK MISMATCH:", *bad, sep="\n  "); return 3
    out = Path(a.out).with_suffix(".json")
    if out.exists():
        print(f"exists, never overwritten: {out}"); return 2
    parts = a.parts.split(",")
    res = {"rule": "PLAN/DT-011-USE.md AMENDMENTS 1 and 3 (descriptive only)"}
    if "A" in parts:
        res["A_mdace"] = read_a(a.root)
    if "B" in parts:
        res["B"] = read_b(a.root)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
