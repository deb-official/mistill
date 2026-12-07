#!/usr/bin/env python3
"""DT-006 step 2 (PLAN/DT-006-CODIESP.md §1): the four locked task-level quantities for CodiEsp-D from gate 1's outputs, read with
split_read.py's own functions (the SPLIT.json readers; margins and head importances only, no text). Teacher = the gate-1 knock-in on
b1 with the b0-ranked own contrast heads (HD-assess-b1, kind P2C) and its b0 head sets (HD-rank-b0/head_sets_contrast_trace.json).
  rec@40   teacher own-top-40 recovery, median over inputs         (clinical side iff >= 0.60)
  range    median event range all - corrupt, nats                  (<= 9)
  share40  teacher top-40 share of positive contrast importance    (>= 0.56)
  n80      heads carrying 80 % of the positive importance          (<= 144)
Side: clinical if all four hold, other if none, between otherwise. The untrained student's own recovery (the fifth, secondary
quantity) needs a student knock-in that gate 1 does not produce; reported as unavailable unless --student-knockin is given.
  python scripts/dt006/codiesp_split_quants.py --artifacts $A/DT-005/codiesp --out $A/DT-006/codiesp/SPLIT_QUANTS.json
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_read import concentration, load_sets, read_knockin, summarize   # noqa: E402

THRESH = {"rec40": (">=", 0.60), "range": ("<=", 9.0), "share40": (">=", 0.56), "n80": ("<=", 144)}


def holds(name, v):
    op, t = THRESH[name]
    return None if v is None else (v >= t if op == ">=" else v <= t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--knockin", default="HD-assess-b1"); ap.add_argument("--sets", default="HD-rank-b0/head_sets_contrast_trace.json")
    ap.add_argument("--student-knockin", default=""); ap.add_argument("--kind", default="P2C")
    a = ap.parse_args(); A = Path(a.artifacts)
    ki = read_knockin(A / a.knockin, a.kind); s = summarize(ki)
    sets = load_sets(A / a.sets); conc = concentration(sets, a.kind)
    q = {"rec40": s.get("rec_global@40", {}).get("median"), "range": s.get("range", {}).get("median"),
         "share40": conc.get("top40_share"), "n80": conc.get("n80")}
    h = {k: holds(k, v) for k, v in q.items()}
    n_hold = sum(1 for v in h.values() if v); n_known = sum(1 for v in h.values() if v is not None)
    side = "unreadable" if n_known < 4 else ("clinical" if n_hold == 4 else ("other" if n_hold == 0 else "between"))
    out = {"kind": a.kind, "knockin": str(A / a.knockin), "sets": str(A / a.sets), "coverage": ki["coverage"], "ks": ki["ks"],
           "quantities": q, "thresholds": {k: f"{op} {t}" for k, (op, t) in THRESH.items()}, "holds": h, "side": side,
           "teacher_summary": {k: s[k] for k in s if k.startswith(("rec_", "nec_", "range", "gain_"))}, "concentration": conc,
           "student_rec40": None}
    if a.student_knockin:
        ks = summarize(read_knockin(Path(a.student_knockin), a.kind)); out["student_rec40"] = ks.get("rec_global@40", {}).get("median")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"coverage {ki['coverage']}")
    for k, v in q.items():
        print(f"  {k:8s} {v if v is None else round(v, 3)}  threshold {out['thresholds'][k]}  holds {h[k]}")
    for k in (8, 40):
        for st in ("global", "random", "bottom"):
            r = s.get(f"rec_{st}@{k}")
            if r: print(f"  rec_{st}@{k}: median {round(r['median'], 3)} mean {[round(x, 3) for x in r['mean_ci']]} n {r['n']}")
    print(f"side: {side}  (student rec@40: {out['student_rec40']}) -> {a.out}")


if __name__ == "__main__":
    main()
