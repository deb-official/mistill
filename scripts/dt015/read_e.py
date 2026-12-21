#!/usr/bin/env python3
"""DT-015 run E read (PLAN/DT-015-PLACEBO-R6.md §3.4), committed with the plan before any E output.

Input: knockin_e.py's per-note patch_e.jsonl (the new pass), the stored pass's patch2.jsonl (the replicate check), and
rerank_null.py's rerank.json for HD-001 and HD-002 (the re-ranking). Writes <out>.json and <out>.md.

Per event (statistics fixed in the plan):
  necessity, raw       (clean − ablated) / |clean|, events with |clean| > 1e-6 (the stored statistic, read_knockin.py)
  necessity, floored   (clean − ablated) / max(|clean|, 1 nat)                       (PRIMARY, R6 W3; mech.MARGIN_FLOOR)
  ratio of sums        per note Σ(clean − ablated) / Σ max(|clean|, 1 nat)
  flips                share of events whose target is the argmax among target + competitors when clean and is not after
                       ablation (am True → False)
  knock-in             (knocked − corrupted) / (all − corrupted), events with all − corrupted > 1 nat (stored statistic)
Per note: the mean over its events; per cell: the median over notes. Sign tests: notes on which one set's per-note mean
exceeds the other's, two-sided binomial p.

VALIDITY (before any reading): the replicate -- the new pass's nec_all_{global,random,bottom} margins against the
stored nec_{global,random,bottom} for the same (note, event, k) -- has median |Δ| ≤ 0.05 nats and the clean margins
median |Δ| ≤ 0.05 nats (STRICT: the stored pass's hardware). Amendment 2 (2026-12-19, from the smoke: on an H100 the
clean margins differ from the stored AICR pass by a symmetric 0.09 nats median while pass 1 and pass 2 on AICR agree
exactly): on other hardware the gate is CROSS-HARDWARE: clean Δ signed median within ±0.02 nats and |Δ| median ≤ 0.15,
AND every per-kind cell (P1 / P2 / P2C × k 8, 40 × global / random / bottom; floored necessity, reference all; and
knock-in) has its median over notes within 0.05 of the stored pass's. Met = STRICT or CROSS-HARDWARE (both reported).
If not met, every E reading is NOT READ (the new pass does not measure what the stored one did).

  python scripts/dt015/read_e.py --new $A/DT-015/E_HD-001 --stored $A/HD-001 --rerank1 $A/DT-015/E_NULL/HD-001_rerank \\
      --rerank2 $A/DT-015/E_NULL/HD-002_rerank --lock <read lock> --out $A/DT-015/E_RESULT
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve()
KINDS = ("P1", "P2", "P2C")
FLOOR = 1.0
MIN_RANGE = 1.0
REPLICATE_TOL = 0.05


def sign_p(w, n):
    if n == 0:
        return 1.0
    k = max(w, n - w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def note_stats(recs):
    """{(kind, k, config): {nec_raw, nec_floor, ros, flips, ki}} per-note means from one note's patch_e records."""
    ev, byk, kind_of = defaultdict(dict), defaultdict(dict), {}
    for r in recs:
        kind_of[r["event"]] = r["kind"]
        if "k" in r:
            byk[(r["event"], r["k"])][r["config"]] = r
        else:
            ev[r["event"]][r["config"]] = r
    acc = defaultdict(lambda: defaultdict(list))
    for i, cfgs in ev.items():
        kd = kind_of[i]
        clean = cfgs["clean"]["margin"]; am0 = cfgs["clean"].get("am", True)
        has_d = "corr" in cfgs
        corr = cfgs["corr"]["margin"] if has_d else None
        rng = (cfgs["all"]["margin"] - corr) if has_d else None
        for (j, k), cs in byk.items():
            if j != i:
                continue
            for name, r in cs.items():
                mg = r["margin"]
                if name.startswith("nec_"):
                    key = (kd, k, name)
                    if abs(clean) > 1e-6:
                        acc[key]["nec_raw"].append((clean - mg) / abs(clean))
                    acc[key]["nec_floor"].append((clean - mg) / max(abs(clean), FLOOR))
                    acc[key]["_num"].append(clean - mg); acc[key]["_den"].append(max(abs(clean), FLOOR))
                    acc[key]["flips"].append(float(bool(am0) and not r.get("am", True)))
                elif name.startswith("ki_") and has_d and rng > MIN_RANGE:
                    acc[(kd, k, name)]["ki"].append((mg - corr) / rng)
    out = {}
    for key, d in acc.items():
        o = {s: float(np.mean(v)) for s, v in d.items() if not s.startswith("_") and v}
        if d.get("_num"):
            o["ros"] = float(np.sum(d["_num"]) / np.sum(d["_den"]))
        out[key] = o
    return out


def load_new(root: Path):
    notes = {}
    for nd in sorted(p for p in root.iterdir() if (p / "pass_e.done").exists()):
        notes[nd.name] = note_stats([json.loads(l) for l in (nd / "patch_e.jsonl").read_text().splitlines()])
    return notes


def cell(notes, kind, k, config, stat):
    v = [n[(kind, k, config)][stat] for n in notes.values() if (kind, k, config) in n and stat in n[(kind, k, config)]]
    return {"median": float(median(v)) if v else None, "notes": len(v)}


def wins(notes, kind, k, a, b, stat):
    w = n = 0
    for s in notes.values():
        if (kind, k, a) in s and (kind, k, b) in s and stat in s[(kind, k, a)] and stat in s[(kind, k, b)]:
            n += 1; w += int(s[(kind, k, a)][stat] > s[(kind, k, b)][stat])
    return {"wins": w, "notes": n, "sign_p": sign_p(w, n)}


def stored_notes(stored_root: Path, names):
    """The stored pass's per-note statistics (patch2.jsonl), its configs renamed to the new pass's (nec_X -> nec_all_X)."""
    out = {}
    for nm in names:
        f = stored_root / nm / "patch2.jsonl"
        if not f.exists():
            continue
        recs = []
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r["config"].startswith("nec_") and "k" in r:
                r = dict(r, config="nec_all_" + r["config"][4:])
            recs.append(r)
        out[nm] = note_stats(recs)
    return out


def replicate(new_root: Path, stored_root: Path, notes=None):
    d_clean, d_set, s_clean = [], [], []
    for nd in sorted(p for p in new_root.iterdir() if (p / "pass_e.done").exists()):
        sf = stored_root / nd.name / "patch2.jsonl"
        if not sf.exists():
            continue
        S = {}
        for l in sf.read_text().splitlines():
            r = json.loads(l)
            S[(r["event"], r.get("k"), r["config"])] = r.get("margin")
        for l in (nd / "patch_e.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["config"] == "clean" and (r["event"], None, "clean") in S:
                d_clean.append(abs(r["margin"] - S[(r["event"], None, "clean")]))
                s_clean.append(r["margin"] - S[(r["event"], None, "clean")])
            for nm in ("global", "random", "bottom"):
                if r["config"] == f"nec_all_{nm}" and (r["event"], r["k"], f"nec_{nm}") in S:
                    d_set.append(abs(r["margin"] - S[(r["event"], r["k"], f"nec_{nm}")]))
    med = lambda v: float(median(v)) if v else None
    strict = bool(d_clean) and bool(d_set) and med(d_clean) <= REPLICATE_TOL and med(d_set) <= REPLICATE_TOL
    cells, cross = {}, False
    if notes:
        old = stored_notes(stored_root, list(notes))
        shared = {n: notes[n] for n in notes if n in old}
        worst = 0.0
        for kd in KINDS:
            for k in (8, 40):
                for sname in ("global", "random", "bottom"):
                    for cfg, st in ((f"nec_all_{sname}", "nec_floor"), (f"ki_{sname}", "ki")):
                        a = cell(shared, kd, k, cfg, st)["median"]; b = cell(old, kd, k, cfg, st)["median"]
                        if a is None or b is None:
                            continue
                        cells[f"{kd}|{k}|{cfg}"] = [a, b]; worst = max(worst, abs(a - b))
        cross = (bool(s_clean) and abs(med(s_clean)) <= 0.02 and med(d_clean) <= 0.15 and bool(cells) and worst <= 0.05)
        cells["_worst_abs_diff"] = worst
    return {"clean_abs_diff_median": med(d_clean), "clean_signed_diff_median": med(s_clean), "clean_n": len(d_clean),
            "sets_abs_diff_median": med(d_set), "sets_abs_diff_p90": float(np.percentile(d_set, 90)) if d_set else None,
            "sets_n": len(d_set), "strict": strict, "cross_hardware": cross, "cells_new_vs_stored": cells,
            "met": bool(strict or cross)}


def readings(notes, rr1, rr2):
    """The plan's §3.4 readings, computed from the cells."""
    R = {}
    nec = lambda kd, k, src, s, st="nec_floor": cell(notes, kd, k, f"nec_{src}_{s}", st)["median"]
    # (i) the reference
    ri = {}
    for kd in ("P1", "P2"):
        anomaly = (nec(kd, 40, "all", "bottom") or 0) > (nec(kd, 40, "all", "lmrandom") or 0) + 0.2
        gone = all((nec(kd, 40, src, "bottom") is not None and nec(kd, 40, src, "lmrandom") is not None and
                    nec(kd, 40, src, "bottom") <= nec(kd, 40, src, "lmrandom") + 0.1) for src in ("trace", "res"))
        stays = all((nec(kd, 40, src, "bottom") is not None and nec(kd, 40, src, "lmrandom") is not None and
                     nec(kd, 40, src, "bottom") > nec(kd, 40, src, "lmrandom") + 0.2) for src in ("trace", "res"))
        ri[kd] = {"anomaly_reproduced": anomaly,
                  "reading": ("reference artifact" if anomaly and gone else
                              "large-set ablation not selective" if stays else "partial")}
    glob = {}
    for kd in KINDS:
        base = nec(kd, 8, "all", "global")
        ok = True
        for src in ("trace", "res"):
            v = nec(kd, 8, src, "global"); w = wins(notes, kd, 8, f"nec_{src}_global", f"nec_{src}_lmrandom", "nec_floor")
            ok &= (v is not None and base is not None and v >= 0.5 * base and w["notes"] > 0
                   and w["wins"] >= 0.9 * w["notes"] and w["sign_p"] < 0.05)
        glob[kd] = "global necessity stands" if ok else "reference-dependent"
    R["i_reference"] = {"bottom_k40": ri, "global_k8": glob}
    # (ii) layer-matched random
    rii = {}
    for kd in KINDS:
        lab = []
        for k in (8, 40):
            g = cell(notes, kd, k, "ki_global", "ki")["median"]; l = cell(notes, kd, k, "ki_lmrandom", "ki")["median"]
            w = wins(notes, kd, k, "ki_global", "ki_lmrandom", "ki")
            special = (w["notes"] > 0 and w["wins"] >= 0.9 * w["notes"] and w["sign_p"] < 0.05 and g is not None
                       and l is not None and l <= 0.25 * g)
            depth = g is not None and l is not None and l >= 0.5 * g
            lab.append("special" if special else "depth" if depth else "partial")
        rii[kd] = ("special beyond their layers" if all(x == "special" for x in lab) else
                   "depth concentration" if "depth" in lab else "partial")
    R["ii_layer_matched"] = rii
    # (iii) the NULL
    riii = {}
    for kd in KINDS:
        k1 = rr1["kinds"][kd]
        stable = k1["top8_overlap"] >= 6 and k1["top40_overlap"] >= 30
        changed = k1["top8_overlap"] <= 4 or k1["top40_overlap"] <= 24
        g, gt = cell(notes, kd, 8, "ki_global", "ki")["median"], cell(notes, kd, 8, "ki_global_tn", "ki")["median"]
        riii[kd] = {"top8": k1["top8_overlap"], "top40": k1["top40_overlap"],
                    "reading": "sets stable" if stable else "sets change" if changed else "partial",
                    "set_level_effect_robust": (g is not None and gt is not None and gt >= g - 0.1)}
        if rr2 is not None and "pool_overlap_top40_top" in rr2["kinds"].get(kd, {}):
            riii[kd]["training_pool_overlap_top40"] = rr2["kinds"][kd]["pool_overlap_top40_top"]
            riii[kd]["training_pools"] = "pools stand" if rr2["kinds"][kd]["pool_overlap_top40_top"] >= 30 else "pool caveat"
    R["iii_null"] = riii
    # (iv) the floor
    riv = {}
    for kd in KINDS:
        f, r = nec(kd, 8, "all", "global", "nec_floor"), nec(kd, 8, "all", "global", "nec_raw")
        flips = cell(notes, kd, 40, "nec_all_global", "flips")["median"]
        riv[kd] = {"floored_vs_raw_k8": [f, r], "robust": (f is not None and r is not None and abs(f - r) <= 0.1),
                   "top40_flip_share_median": flips}
    R["iv_floor"] = riv
    return R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True); ap.add_argument("--stored", required=True)
    ap.add_argument("--rerank1", required=True); ap.add_argument("--rerank2", default="")
    ap.add_argument("--lock", default=""); ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    if a.lock:
        subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    notes = load_new(Path(a.new))
    rep = replicate(Path(a.new), Path(a.stored), notes)
    rr1 = json.loads((Path(a.rerank1) / "rerank.json").read_text())
    rr2 = json.loads((Path(a.rerank2) / "rerank.json").read_text()) if a.rerank2 else None
    configs = sorted({c for n in notes.values() for (_, _, c) in n})
    cells = {f"{kd}|{k}|{c}": {st: cell(notes, kd, k, c, st) for st in ("nec_raw", "nec_floor", "ros", "flips", "ki")}
             for kd in KINDS for k in (3, 8, 40, 100) for c in configs}
    res = {"notes": len(notes), "validity_replicate": rep, "cells": cells}
    res["readings"] = readings(notes, rr1, rr2) if rep["met"] else "NOT READ (the replicate check failed)"
    res["rerank_HD-001"] = rr1; res["rerank_HD-002"] = rr2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = [f"# DT-015 E read: {len(notes)} notes; replicate met: {rep['met']}", "",
             "| kind | k | set | necessity floored (all / trace / res) | raw (all) | knock-in |", "|---|---|---|---|---|---|"]
    for kd in KINDS:
        for k in (3, 8, 40, 100):
            for s in ("global", "random", "lmrandom", "bottom", "global_tn", "bottom_tn"):
                nf = [cells.get(f"{kd}|{k}|nec_{src}_{s}", {}).get("nec_floor", {}).get("median") for src in ("all", "trace", "res")]
                if all(x is None for x in nf):
                    continue
                f = lambda x: "-" if x is None else f"{x:+.2f}"
                raw = cells.get(f"{kd}|{k}|nec_all_{s}", {}).get("nec_raw", {}).get("median")
                ki = cells.get(f"{kd}|{k}|ki_{s}", {}).get("ki", {}).get("median")
                lines.append(f"| {kd} | {k} | {s} | {' / '.join(f(x) for x in nf)} | {f(raw)} | {f(ki)} |")
    lines += ["", "```", json.dumps(res["readings"], indent=1), "```"]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
