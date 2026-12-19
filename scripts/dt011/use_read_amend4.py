#!/usr/bin/env python3
"""DT-011-USE -- the AMENDMENT 4 reading (PLAN/DT-011-USE.md, AMENDMENT 4). Numbers only; secondary, descriptive.

The selected-lambda matched contrast: bf16 MISTILL at its own DT-003 A2 pick (Qwen3-4B__mech_l0.03__s<k>) minus bf16 RandHeads at its
own A2 pick (Qwen3-4B__mech_randheads_pool0_l0.3__s<k>), seed-matched. Part A (MDACE): the same seven cells and statistic as the
§2 item 9 secondary contrasts in use_read.py (codiesp_transfer_read.mean_contrast). Context row, fixed now: MISTILL lambda 0.03 minus
bf16 CoT-KD (Qwen3-4B__vanilla_bf16__s<k>), own | window | MAP. Part B: use_read.boot_delta_contrast (Part B's own PRIMARY statistic).
Label: "above" / "below" by the interval, else "not distinguished". Changes no §4 reading and not the PRIMARY.
The lock is checked first (exit 3); an existing output is never overwritten.

  python scripts/dt011/use_read_amend4.py --root $A/DT-011/USE_read --lock <lock> --out $A/DT-011/USE_RESULT_AMEND4
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve()
for p in (HERE.parent, HERE.parents[1] / "dt007", HERE.parents[1] / "dt006"):
    sys.path.insert(0, str(p))
from codiesp_transfer_read import mean_contrast                       # noqa: E402
import lock as LK                                                      # noqa: E402
from use_read import SEEDS, boot_delta_contrast, load_a, per_input_metric  # noqa: E402

SEL = "Qwen3-4B__mech_l0.03__s{}"
PAIRS = {"sel_matched": (SEL, "Qwen3-4B__mech_randheads_pool0_l0.3__s{}"),
         "sel_mistill_minus_cotkd_bf16": (SEL, "Qwen3-4B__vanilla_bf16__s{}")}
CELLS = [("own", "window", "AP"), ("own", "window", "R@3"), ("own", "P1", "AP"), ("own", "P2C", "AP"),
         ("sup", "window", "AP"), ("random", "window", "AP"), ("own_cx", "window", "AP")]


def label(ci):
    return "above" if ci[0] > 0 else "below" if ci[1] < 0 else "not distinguished"


def read_a(root):
    arms = load_a(root, "mdace"); out = {}
    for g, (a, b) in PAIRS.items():
        miss = [t.format(s) for t in (a, b) for s in SEEDS if t.format(s) not in arms]
        if miss:
            out[g] = {"missing": miss}; continue
        for pool, role, metric in (CELLS if g == "sel_matched" else CELLS[:1]):
            A = {s: per_input_metric(arms[a.format(s)], pool, role, metric) for s in SEEDS}
            B = {s: per_input_metric(arms[b.format(s)], pool, role, metric) for s in SEEDS}
            c = mean_contrast(A, B)
            out[f"{g}|{pool}|{role}|{metric}"] = {**c, "label": label(c["ci95"]) if c.get("n_inputs") else None}
    return out


def read_b(root):
    def load(arm):
        d = Path(root) / "B" / arm
        return [json.loads(f.read_text()) for f in sorted(d.glob("*.json")) if f.name != "META.json"] if (d / "DONE").exists() else None
    a, b = PAIRS["sel_matched"]
    recs = {t.format(s): load(t.format(s)) for t in (a, b) for s in SEEDS}
    miss = [r for r, v in recs.items() if v is None]
    if miss:
        return {"sel_matched": {"missing": miss}}
    c = boot_delta_contrast({s: recs[a.format(s)] for s in SEEDS}, {s: recs[b.format(s)] for s in SEEDS})
    return {"sel_matched": {"cell": "Delta_MISTILL(l0.03) - Delta_RandHeads(l0.3), seed-matched (Part B)", **c, "label": label(c["ci95"])}}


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
    res = {"rule": "PLAN/DT-011-USE.md AMENDMENT 4 (secondary, descriptive)"}
    if "A" in parts:
        res["A_mdace"] = read_a(a.root)
    if "B" in parts:
        res["B"] = read_b(a.root)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
