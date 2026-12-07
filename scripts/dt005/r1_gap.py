#!/usr/bin/env python3
"""DT-005 gate 1 (the author's review §2: "recompute the teacher/student comparison under r1; report its uncertainty even if it no longer
resolves a gap"): programming, the first-mention site, the r1 events, b1. The teacher's own-heads recovery at k = 40 (its r1 ranking on the
b0 + b2 view; CAUSAL_b1_P2C.json) against the untrained Qwen3-4B's at its matched share k = 29 (2.5% of 1,152 heads) and at k = 40 (its own r1
ranking on the same view; pilot/eval/base/CAUSAL-b1_P2C.json), paired by input: the student - teacher median, the bootstrap mean [95%]
(10,000, seed 0), the inputs where the student is lower; each model's recovery on its own evaluable events and denominators (not a common
scale), the raw margins beside it (M1-b1). Also P2. Writes <out>.json / <out>.md.
  python scripts/dt005/r1_gap.py --teacher $A/bigcodebench_tci_r1 --student $A/pilot/eval/base --out $A/pilot/R1_GAP
"""
import argparse, json, statistics as st
from pathlib import Path
import numpy as np


def boot(x, n=10000):
    x = np.asarray(x, float); i = np.random.default_rng(0).integers(0, len(x), (n, len(x))); m = x[i].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True); ap.add_argument("--student", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T, S = Path(a.teacher), Path(a.student)
    res, md = {}, ["| Kind | Student k | Inputs (paired) | Teacher median (k = 40) | Student median | Student − teacher: median · mean [95%] | Inputs student lower |",
                   "|---|---|---|---|---|---|---|"]
    for kind in ("P2C", "P2"):
        t = {p["input"]: p for p in json.loads((T / f"CAUSAL_b1_{kind}.json").read_text())["per_input"]}
        s = {p["input"]: p for p in json.loads((S / f"CAUSAL-b1_{kind}.json").read_text())["per_input"]}
        for ks in (29, 40):
            common = sorted(i for i in t if i in s and t[i].get("rec_global@40") is not None and s[i].get(f"rec_global@{ks}") is not None)
            tv = [t[i]["rec_global@40"] for i in common]; sv = [s[i][f"rec_global@{ks}"] for i in common]; d = [b - c for b, c in zip(sv, tv)]
            if not d:
                continue
            b = boot(d)
            res[f"{kind}@{ks}"] = {"n": len(d), "teacher_median_k40": st.median(tv), "student_median": st.median(sv), "median_diff": st.median(d),
                                   "mean_ci": b, "student_lower": sum(x < 0 for x in d)}
            md.append(f"| {kind} | {ks} | {len(d)} | {st.median(tv):.3f} | {st.median(sv):.3f} | {st.median(d):+.3f} · {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | {sum(x < 0 for x in d)} |")
    # raw margins: the knock-in's clean margins (= M1's trace-site margins to bf16 noise), every event of the kind, aligned by input and
    # event index (inputs whose event lists differ are left out, counted); per input the mean student - teacher
    md += ["", "| Kind | Inputs (paired) | Inputs left out | Teacher clean margin, median over inputs | Student | Student − teacher: median · mean [95%] | Inputs student lower |",
           "|---|---|---|---|---|---|---|"]
    for kind in ("P2C", "P2"):
        cm = {}
        for who, root in (("teacher", T), ("student", S)):
            cm[who] = {}
            for d in sorted(x for x in (root / "HD-assess-b1").iterdir() if (x / "pass2.done").exists()):
                ev = {r["event"]: r["margin"] for r in map(json.loads, (d / "patch2.jsonl").read_text().splitlines())
                      if r["kind"] == kind and r["config"] == "clean"}
                if ev:
                    cm[who][d.name] = ev
        both = [i for i in cm["teacher"] if i in cm["student"]]
        common = sorted(i for i in both if cm["teacher"][i].keys() == cm["student"][i].keys())
        tv = [st.fmean(cm["teacher"][i].values()) for i in common]; sv = [st.fmean(cm["student"][i].values()) for i in common]
        d = [st.fmean(cm["student"][i][e] - cm["teacher"][i][e] for e in cm["teacher"][i]) for i in common]
        b = boot(d)
        res[f"raw_clean_margin_{kind}"] = {"n": len(d), "left_out": len(both) - len(common), "teacher_median": st.median(tv), "student_median": st.median(sv),
                                           "median_diff": st.median(d), "mean_ci": b, "student_lower": sum(x < 0 for x in d)}
        md.append(f"| {kind} | {len(d)} | {len(both) - len(common)} | {st.median(tv):.2f} | {st.median(sv):.2f} | {st.median(d):+.2f} · {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | {sum(x < 0 for x in d)} |")
    for who, p in (("teacher", T / "M1-b1" / "mechanism.json"), ("student", S / "M1-b1" / "mechanism.json")):
        if p.exists():
            j = json.loads(p.read_text())
            res[f"M1_{who}"] = {k: {"n": v.get("n_events"), "frac_positive": v.get("frac_positive"), "median_margin": v.get("median_margin")}
                                for k, v in j.items() if isinstance(v, dict) and v.get("n_events")}
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
