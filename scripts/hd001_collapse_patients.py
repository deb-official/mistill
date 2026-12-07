#!/usr/bin/env python3
"""W0.3: HD-001 characterization statistics with the PATIENT as the unit.

HD-001's 100 traces are 94 patients: 94 `mimic_NNN_nodx` notes plus 6 `mimic_NNN_full` prompt variants of patients
that also have a `_nodx` trace. read_knockin.py's medians and win counts treat the 100 traces as units. This script
re-does read_knockin.py's per-note aggregation (same definitions: necessity = (clean - ablated) / |clean| per event,
knock-in recovery = (ki - corr) / (all - corr) on events above the range gate, mean per note), checks that the
100-trace medians equal faithfulness2.json to 1e-9 (containment), then averages the two traces of each paired
patient and re-reports the medians and the global-vs-random win counts over the 94 patients.

  python scripts/hd001_collapse_patients.py --run-dir artifacts/HD-001 --out artifacts/REBUTTAL/W0.3/collapse.json
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_knockin import BINS, CONFIGS, KINDS  # noqa: E402


def per_note_means(d: Path, min_range: float):
    recs = [json.loads(l) for l in (d / "patch2.jsonl").read_text().splitlines()]
    ev, byk, kind_of = defaultdict(dict), defaultdict(dict), {}
    for r in recs:
        kind_of[r["event"]] = r["kind"]
        if "k" in r:
            byk[(r["event"], r["k"])][r["config"]] = r["margin"]
        else:
            ev[r["event"]][r["config"]] = r
    per_nec, per_ki = defaultdict(list), defaultdict(list)
    for i, cfgs in ev.items():
        kd = kind_of[i]
        clean = cfgs["clean"]["margin"]
        has_donor = "corr" in cfgs
        usable = False
        if has_donor:
            corr, allm = cfgs["corr"]["margin"], cfgs["all"]["margin"]
            usable = (allm - corr) > min_range
        for k in BINS:
            c = byk.get((i, k), {})
            if abs(clean) > 1e-6:
                for name in CONFIGS:
                    if f"nec_{name}" in c:
                        per_nec[(kd, k, name)].append((clean - c[f"nec_{name}"]) / abs(clean))
            if has_donor and usable:
                for name in CONFIGS:
                    if f"ki_{name}" in c:
                        per_ki[(kd, k, name)].append((c[f"ki_{name}"] - corr) / (allm - corr))
    return ({key: float(np.mean(v)) for key, v in per_nec.items()},
            {key: float(np.mean(v)) for key, v in per_ki.items()})


def aggregate(units):
    """units: {unit -> (nec means by (kd,k,name), ki means by (kd,k,name))} -> read_knockin's tables."""
    out = {}
    for kd in KINDS:
        res = {"necessity": {}, "knockin": {}, "wins_nec_global_vs_random": {}, "wins_ki_global_vs_random": {},
               "wins_nec_global_ge_local": {}}
        for k in BINS:
            for which, idx in (("necessity", 0), ("knockin", 1)):
                res[which][str(k)] = {}
                for name in CONFIGS:
                    v = [u[idx][(kd, k, name)] for u in units.values() if (kd, k, name) in u[idx]]
                    res[which][str(k)][name] = float(median(v)) if v else None
            wn = [0, 0]; wk = [0, 0]; wg = [0, 0]
            for u in units.values():
                g, r, l = u[0].get((kd, k, "global")), u[0].get((kd, k, "random")), u[0].get((kd, k, "local"))
                if g is not None and r is not None:
                    wn[0] += int(g > r); wn[1] += 1
                if g is not None and l is not None:
                    wg[0] += int(g >= l); wg[1] += 1
                g, r = u[1].get((kd, k, "global")), u[1].get((kd, k, "random"))
                if g is not None and r is not None:
                    wk[0] += int(g > r); wk[1] += 1
            res["wins_nec_global_vs_random"][str(k)] = wn
            res["wins_ki_global_vs_random"][str(k)] = wk
            res["wins_nec_global_ge_local"][str(k)] = wg
        out[kd] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--min-range", type=float, default=1.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = sorted(d for d in run.iterdir() if (d / "pass2.done").exists())
    notes = {d.name: per_note_means(d, args.min_range) for d in dirs}
    print(f"pass-2 notes: {len(notes)}")
    traces = aggregate(notes)
    # containment: the 100-trace medians must equal faithfulness2.json
    ref = json.loads((run / "faithfulness2.json").read_text())
    n_checked = 0
    for kd in KINDS:
        if kd not in ref:
            continue
        for which in ("necessity", "knockin"):
            for k, cfgs in ref[kd][which].items():
                for name, v in cfgs.items():
                    mine = traces[kd][which][k].get(name)
                    if v is None and mine is None:
                        continue
                    if v is None or mine is None or abs(v - mine) > 1e-9:
                        raise SystemExit(f"containment failed: {kd} {which} k={k} {name}: mine {mine} vs faithfulness2 {v}")
                    n_checked += 1
        for wk in ("wins_nec_global_vs_random", "wins_ki_global_vs_random", "wins_nec_global_ge_local"):
            for k, v in ref[kd][wk].items():
                if list(v) != list(traces[kd][wk][k]):
                    raise SystemExit(f"containment failed: {kd} {wk} k={k}: mine {traces[kd][wk][k]} vs {v}")
                n_checked += 1
    print(f"containment: {n_checked} cells of faithfulness2.json reproduced from the per-note files")
    # collapse by patient: mimic_NNN_<variant> -> mimic_NNN
    groups = defaultdict(list)
    for name in notes:
        m = re.match(r"(mimic_\d+)_(\w+)", name)
        groups[m.group(1) if m else name].append(name)
    units = {}
    for pid, names in groups.items():
        nec, ki = defaultdict(list), defaultdict(list)
        for n in names:
            for key, v in notes[n][0].items():
                nec[key].append(v)
            for key, v in notes[n][1].items():
                ki[key].append(v)
        units[pid] = ({k: float(np.mean(v)) for k, v in nec.items()}, {k: float(np.mean(v)) for k, v in ki.items()})
    paired = {pid: names for pid, names in groups.items() if len(names) > 1}
    print(f"patients: {len(units)} ({len(paired)} with two prompt variants: {', '.join(sorted(paired))})")
    patients = aggregate(units)
    print(f"\n{'kind':5s} {'stat':9s} {'k':>3s} {'cfg':7s} {'100 traces':>11s} {'94 patients':>12s} {'diff':>8s}")
    for kd in KINDS:
        if kd not in ref:
            continue
        for which in ("necessity", "knockin"):
            for k in BINS:
                for name in CONFIGS:
                    a, b = traces[kd][which][str(k)].get(name), patients[kd][which][str(k)].get(name)
                    if a is None:
                        continue
                    print(f"{kd:5s} {which:9s} {k:3d} {name:7s} {a:11.3f} {b:12.3f} {b - a:+8.3f}")
        for wk in ("wins_nec_global_vs_random", "wins_ki_global_vs_random"):
            for k in BINS:
                a, b = traces[kd][wk][str(k)], patients[kd][wk][str(k)]
                print(f"{kd:5s} {wk[5:13]:9s} {k:3d} {'wins':7s} {a[0]:5d}/{a[1]:<5d} {b[0]:6d}/{b[1]:<5d}")
    # ---- read side (M2): readside.json's per_note_lift is positional; read_readout.py appends one entry per note dir
    # (sorted, with read.npz) that has at least one event of the kind, in that order -- reconstruct the ids from read.npz.
    m2 = {}
    rsf = run / "readside.json"
    if rsf.exists():
        rs = json.loads(rsf.read_text())
        rdirs = sorted(d for d in run.iterdir() if (d / "read.npz").exists())
        for kd in KINDS:
            if kd not in rs or f"top_{kd}" not in rs[kd]["groups"]:
                continue
            ids = [d.name for d in rdirs if (np.load(d / "read.npz")["kind"] == kd).any()]
            top, rnd = rs[kd]["groups"][f"top_{kd}"]["per_note_lift"], rs[kd]["groups"]["random"]["per_note_lift"]
            if len(ids) != len(top):
                print(f"M2 {kd}: cannot reconstruct the note order ({len(ids)} notes with {kd} events vs {len(top)} lifts) -- skipped")
                continue
            if abs(float(median(top)) - rs[kd]["groups"][f"top_{kd}"]["lift_median"]) > 1e-9:
                raise SystemExit(f"M2 {kd}: containment failed on the top-group lift median")
            by_pid = defaultdict(lambda: ([], []))
            for n, t, r in zip(ids, top, rnd):
                mm = re.match(r"(mimic_\d+)_(\w+)", n)
                by_pid[mm.group(1) if mm else n][0].append(t); by_pid[mm.group(1) if mm else n][1].append(r)
            ct = [float(np.mean(v[0])) for v in by_pid.values()]; cr = [float(np.mean(v[1])) for v in by_pid.values()]
            w100 = int(sum(1 for t, r in zip(top, rnd) if t > r)); w94 = int(sum(1 for t, r in zip(ct, cr) if t > r))
            m2[kd] = {"traces": {"n": len(top), "top_lift_median": float(median(top)), "random_lift_median": float(median(rnd)), "wins": [w100, len(top)]},
                      "patients": {"n": len(ct), "top_lift_median": float(median(ct)), "random_lift_median": float(median(cr)), "wins": [w94, len(ct)]}}
            print(f"M2    {kd:5s} top lift median {median(top):8.3f} (n {len(top)}) -> {median(ct):8.3f} (n {len(ct)}); random "
                  f"{median(rnd):.3f} -> {median(cr):.3f}; top > random {w100}/{len(top)} -> {w94}/{len(ct)}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"traces": traces, "patients": patients, "paired": paired, "m2": m2,
                                              "n_traces": len(notes), "n_patients": len(units)}, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
