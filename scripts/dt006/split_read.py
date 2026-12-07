#!/usr/bin/env python3
"""DT-006 step 1 (PLAN/DT-006-SPLIT.md): one reader over the four tasks' existing knock-in and head-set artifacts -- when does
ranked-head supervision beat matched random supervision? No model, CPU only. Per task and checkpoint: recovery at every k the pass
ran (global / random / bottom sets), raw margins in nats, seed-matched within-task contrasts on common support, head-set overlaps
with the pools and the untrained student, and the concentration of the contrast importance. Reads patch2.jsonl (margins only),
head_sets_contrast*.json (head names and importances) and pools/*.json; never an events file or a trace.
  python scripts/dt006/split_read.py --artifacts $A --out $A/DT-006/SPLIT
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

import numpy as np

KIND_OFFSET = {"P1": 1, "P2": 2, "P2C": 3, "locus": 4}

# ---- the four tasks: knock-in dirs (per-input subdirs with pass2.done + patch2.jsonl) and head-set files -------------------
TASKS = {
    "clinical": {
        "kind": "P2C", "ks": (8, 40, 100), "n_layers": 36, "n_heads": 32,
        "knockin": {
            "teacher": "HD-002", "base": "M6-Qwen3-4B__base",
            **{f"cotkd_fp32_s{s}": f"M6-Qwen3-4B__vanilla__s{s}" for s in range(3)},
            **{f"cotkd_bf16_s{s}": f"M6-Qwen3-4B__vanilla_bf16__s{s}" for s in range(3)},
            **{f"mistill_s{s}": f"M6-Qwen3-4B__mech__s{s}" for s in range(3)},
            **{f"mistill_l0.03_s{s}": f"M6-Qwen3-4B__mech_l0.03__s{s}" for s in range(3)},
            **{f"randheads_pool0_l0.3_s{s}": f"M6-Qwen3-4B__mech_randheads_pool0_l0.3__s{s}" for s in range(3)},
            "randheads_pool0_t1_s1": "M6-Qwen3-4B__mech_randheads_pool0_t1__s1",
            "randheads_pool0_t1_s2": "M6-Qwen3-4B__mech_randheads_pool0_t1__s2",
            "randpos_t1_s0": "M6-Qwen3-4B__mech_randpos_t1__s0", "randboth_t1_s0": "M6-Qwen3-4B__mech_randboth_t1__s0",
            "uniform_t1_s0": "M6-Qwen3-4B__mech_uniform_t1__s0", "bottom_t1_s0": "M6-Qwen3-4B__mech_bottom_t1__s0",
        },
        "sets": lambda name, d: ("HD-002/head_sets_contrast.json" if name == "teacher" else
                                 "HD-S-Qwen3-4B/head_sets_contrast.json" if name == "base" else
                                 d.replace("M6-", "HD-S-") + "/head_sets_contrast.json"),
        # the training pools: MISTILL = the untrained student's own top-40 (weights["40"]); RandHeads pool0 = the trainer's draw
        "pools": {"mistill": ("HD-S-Qwen3-4B/head_sets_contrast.json", "weights40"), "random": (0, "recompute")},
        # contrasts: (name, arm A pattern, arm B pattern, seeds) -- the paper's seed-matched pairs
        "contrasts": [("mistill_l0.03 - randheads_pool0_l0.3 (matched pick)", "mistill_l0.03_s{}", "randheads_pool0_l0.3_s{}", (0, 1, 2)),
                      ("mistill - cotkd_fp32", "mistill_s{}", "cotkd_fp32_s{}", (0, 1, 2)),
                      ("mistill - cotkd_bf16", "mistill_s{}", "cotkd_bf16_s{}", (0, 1, 2)),
                      ("randheads_pool0_l0.3 - cotkd_fp32", "randheads_pool0_l0.3_s{}", "cotkd_fp32_s{}", (0, 1, 2)),
                      ("mistill - base", "mistill_s{}", "base", (0, 1, 2)),
                      ("randheads_pool0_l0.3 - base", "randheads_pool0_l0.3_s{}", "base", (0, 1, 2)),
                      ("cotkd_fp32 - base", "cotkd_fp32_s{}", "base", (0, 1, 2))],
        "paper": {"base@40": 0.788, "teacher@40": 0.847, "mistill_l0.03 - randheads_pool0_l0.3 (matched pick)": 0.065},
    },
    "musique": {
        "kind": "P2", "ks": (8, 40), "n_layers": 36, "n_heads": 32,
        "knockin": {
            "teacher": "HD-MQ", "base": "HD-MQ-base",
            **{f"cotkd_s{s}": f"HD-S-Qwen3-4B__vanilla_mq__s{s}" for s in range(3)},
            **{f"mistill_s{s}": f"HD-S-Qwen3-4B__mech_mq_l0.01__s{s}" for s in range(3)},
            **{f"randheads_s{s}": f"HD-S-Qwen3-4B__mech_mq_randheads_pool0_l0.01__s{s}" for s in range(3)},
        },
        "sets": lambda name, d: d + "/head_sets_contrast_final.json",
        "pools": {"mistill": ("DT-004/pools/mistill_hd.json", "pools"), "random": ("DT-004/pools/randheads_pool0.json", "pools")},
        "contrasts": [("mistill - cotkd", "mistill_s{}", "cotkd_s{}", (0, 1, 2)),
                      ("randheads - cotkd", "randheads_s{}", "cotkd_s{}", (0, 1, 2)),
                      ("mistill - randheads", "mistill_s{}", "randheads_s{}", (0, 1, 2)),
                      ("mistill - base", "mistill_s{}", "base", (0, 1, 2)),
                      ("randheads - base", "randheads_s{}", "base", (0, 1, 2)),
                      ("cotkd - base", "cotkd_s{}", "base", (0, 1, 2))],
        "paper": {"base@40": 0.28, "teacher@40": 0.35, "mistill - cotkd": -0.002, "mistill - randheads": -0.068},
    },
    "programming": {
        "kind": "P2C", "ks": (8, 29, 40, 100), "n_layers": 36, "n_heads": 32,
        "knockin": {
            "teacher": "DT-005/bigcodebench_tci_r1/HD-assess-b1", "teacher_conf": "DT-005/bigcodebench_tci_r1/HD-assess-conf",
            "base": "DT-005/pilot/eval/base/HD-assess-b1",
            **{f"cotkd_s{s}": f"DT-005/pilot/eval/Qwen3-4B__vanilla_bcb__s{s}/HD-assess-b1" for s in range(2)},
            **{f"mistill_s{s}": f"DT-005/pilot/eval/Qwen3-4B__mech_bcb_l0.01__s{s}/HD-assess-b1" for s in range(2)},
            **{f"randheads_s{s}": f"DT-005/pilot/eval/Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s{s}/HD-assess-b1" for s in range(2)},
        },
        "sets": lambda name, d: (d.rsplit("/", 1)[0] + "/HD-rank-b02/head_sets_contrast_trace.json"),
        "pools": {"mistill": ("DT-005/pilot/pools/mistill_hd.json", "pools"), "random": ("DT-005/pilot/pools/randheads_pool0.json", "pools")},
        "contrasts": [("mistill - cotkd", "mistill_s{}", "cotkd_s{}", (0, 1)),
                      ("randheads - cotkd", "randheads_s{}", "cotkd_s{}", (0, 1)),
                      ("mistill - randheads", "mistill_s{}", "randheads_s{}", (0, 1)),
                      ("mistill - base", "mistill_s{}", "base", (0, 1)),
                      ("randheads - base", "randheads_s{}", "base", (0, 1)),
                      ("cotkd - base", "cotkd_s{}", "base", (0, 1))],
        "paper": {"base@40": 0.324, "teacher@40": 0.307, "mistill - cotkd": -0.023, "randheads - cotkd": -0.001, "mistill - randheads": -0.006},
    },
    "eurlex": {
        "kind": "P2C", "ks": (8, 40, 100), "n_layers": 40, "n_heads": 40,
        "knockin": {"teacher": "DT-005/eurlex_to_r1/HD-assess-b1", "teacher_conf": "DT-005/eurlex_to_r1/HD-assess-conf"},
        "sets": lambda name, d: (d.rsplit("/", 1)[0] + "/HD-rank-b02/head_sets_contrast_trace.json"),
        "pools": {}, "contrasts": [], "paper": {"teacher@40": 0.325},
    },
}


# ---- primitives -----------------------------------------------------------------------------------------------------------
def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float(x.mean()) if len(x) else None, None, None]
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(v):
    v = [float(t) for t in v if t is not None and np.isfinite(t)]
    return {"n": len(v), "median": float(np.median(v)) if v else None, "mean_ci": boot(v)}


def read_knockin(run_dir, kind, min_range=1.0):
    """Per input: the mean over its evaluable events of recovery / margins; coverage counts. Reads margins only."""
    dirs = sorted(d for d in Path(run_dir).iterdir() if d.is_dir() and (d / "pass2.done").exists())
    cov = defaultdict(int); per_in = {}; ks = set()
    cov["inputs_run"] = len(dirs)
    for d in dirs:
        recs = defaultdict(dict)
        for l in (d / "patch2.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r.get("kind") != kind:
                continue
            recs[r["event"]][r["config"] + (f"@{r['k']}" if "k" in r else "")] = r.get("margin")
            if "k" in r:
                ks.add(int(r["k"]))
        if not recs:
            continue
        cov["inputs_with_events"] += 1
        vals = defaultdict(list)
        for c in recs.values():
            cov["events"] += 1
            if "corr" not in c or c.get("clean") is None or c.get("all") is None:
                continue
            cov["events_with_donor"] += 1
            mc, mr, ma = c["clean"], c["corr"], c["all"]
            if ma - mr < min_range:
                continue
            cov["events_evaluable"] += 1
            vals["clean"].append(mc); vals["corrupt"].append(mr); vals["all"].append(ma); vals["range"].append(ma - mr)
            for k in sorted(ks):
                for s in ("global", "random", "bottom"):
                    m = c.get(f"ki_{s}@{k}")
                    if m is not None:
                        vals[f"rec_{s}@{k}"].append((m - mr) / (ma - mr))
                        if s == "global":
                            vals[f"gain_global@{k}"].append(m - mr)
                m = c.get(f"nec_global@{k}")
                if m is not None and mc != 0:
                    vals[f"nec_global@{k}"].append((mc - m) / mc)
        if vals.get("range"):
            cov["inputs_evaluable"] += 1
            per_in[d.name] = {q: float(np.mean(v)) for q, v in vals.items()} | {"n_events": len(vals["range"])}
    return {"coverage": dict(cov), "ks": sorted(ks), "per_input": per_in}


def summarize(ki):
    qs = sorted({q for p in ki["per_input"].values() for q in p if q != "n_events"})
    return {q: summ([p.get(q) for p in ki["per_input"].values()]) for q in qs}


def contrast(a_runs, b_runs, q):
    """Seed-matched pairs on common support: per input the mean over pairs of (A_s - B_s); median and bootstrap mean."""
    per = defaultdict(list)
    for A, B in zip(a_runs, b_runs):
        for i in set(A) & set(B):
            if A[i].get(q) is not None and B[i].get(q) is not None:
                per[i].append(A[i][q] - B[i][q])
    d = [float(np.mean(v)) for v in per.values()]
    out = summ(d)
    out["inputs_above"] = int(sum(x > 0 for x in d)); out["pairs"] = len(a_runs)
    return out


def load_sets(path):
    j = json.loads(Path(path).read_text())
    return {k: v for k, v in j.items() if isinstance(v, dict) and "ranking_contrast" in v}


def topk(sets, kind, k):
    return list(sets[kind]["ranking_contrast"][:k])


def concentration(sets, kind, ks=(8, 40)):
    """Top-k share of the positive contrast-importance mass. I_contrast is a per-head list; it is taken as aligned with
    ranking_contrast when it is sorted non-increasing, else as head-index order (L * n_heads + H); the assumption is reported."""
    v = sets[kind]
    I = np.asarray(v["I_contrast"], float); rank = v["ranking_contrast"]
    if len(I) != len(rank):
        return {"note": "I_contrast length differs from the ranking"}
    aligned = bool(np.all(np.diff(I) <= 1e-12))
    if aligned:
        by_rank = I
    else:
        n_heads = max(int(h.split("H")[1]) for h in rank) + 1
        idx = {f"L{l}H{h}": l * n_heads + h for l in range(len(I) // n_heads + 1) for h in range(n_heads)}
        by_rank = np.asarray([I[idx[h]] for h in rank]) if all(h in idx for h in rank) else None
        if by_rank is None or len(by_rank) != len(I):
            return {"note": "could not align I_contrast with the ranking"}
    pos = np.clip(by_rank, 0, None); tot = pos.sum()
    out = {"alignment": "sorted (ranking order)" if aligned else "head-index order", "n_heads_total": int(len(I)),
           "n_positive": int((by_rank > 0).sum())}
    for k in ks:
        out[f"top{k}_share"] = float(pos[:k].sum() / tot) if tot > 0 else None
    c = np.cumsum(pos) / tot if tot > 0 else None
    out["n80"] = int(np.searchsorted(c, 0.8) + 1) if c is not None else None
    out["n50"] = int(np.searchsorted(c, 0.5) + 1) if c is not None else None
    return out


def resample_pool(w, sets, kind, pool_seed):
    """The trainer's RandHeads draw (src/mistill/mech.py::resample_pool, mode 'random'), without torch: keep the HD pool's
    weight profile, draw which heads carry it from the kind's ranking_contrast."""
    weights = sorted(w.values(), reverse=True)
    rank = sets[kind]["ranking_contrast"]
    rng = random.Random(pool_seed * 104729 + KIND_OFFSET.get(kind, 0))
    return dict(zip(rng.sample(rank, len(weights)), weights))


def load_pool(A, spec, sets_base, kind):
    path, how = spec
    if how == "pools":
        return json.loads((A / path).read_text())["pools"][kind]
    if how == "weights40":
        return load_sets(A / path)[kind]["weights"]["40"]["w"]
    if how == "recompute":
        w = sets_base[kind]["weights"]["40"]["w"]
        return resample_pool(w, sets_base, kind, pool_seed=path)
    raise ValueError(how)


# ---- main ----------------------------------------------------------------------------------------------------------------
def run_task(A, name, T, log):
    kind = T["kind"]; res = {"kind": kind, "checkpoints": {}, "contrasts": {}, "overlaps": {}, "concentration": {}, "pools": {},
                            "self_checks": {}}
    kis = {}
    for ck, d in T["knockin"].items():
        p = A / d
        if not p.is_dir():
            log(f"  [{name}] missing knock-in dir {d}"); continue
        ki = read_knockin(p, kind)
        kis[ck] = ki
        res["checkpoints"][ck] = {"dir": d, "coverage": ki["coverage"], "ks": ki["ks"], "summary": summarize(ki)}
        r40 = res["checkpoints"][ck]["summary"].get("rec_global@40", {}).get("median")
        log(f"  [{name}] {ck:36s} inputs {ki['coverage'].get('inputs_evaluable', 0):4d} events {ki['coverage'].get('events_evaluable', 0):5d} "
            f"rec@40 median {r40 if r40 is None else round(r40, 3)} range median {round(res['checkpoints'][ck]['summary']['range']['median'], 2)}")
    # contrasts on seed-matched common support
    for label, pa, pb, seeds in T["contrasts"]:
        a_runs = [kis[pa.format(s)]["per_input"] for s in seeds if pa.format(s) in kis]
        b_runs = [kis[pb.format(s)]["per_input"] for s in seeds if pb.format(s) in kis]
        if "{}" not in pb:
            b_runs = [kis[pb]["per_input"]] * len(a_runs) if pb in kis else []
        if not a_runs or len(a_runs) != len(b_runs):
            log(f"  [{name}] contrast {label}: runs missing"); continue
        res["contrasts"][label] = {q: contrast(a_runs, b_runs, q) for q in
                                   sorted({q for r in a_runs for p in r.values() for q in p if q.startswith(("rec_", "gain_", "range", "clean"))})}
    # head sets, pools, overlaps, concentration
    sets = {}
    for ck, d in T["knockin"].items():
        sp = A / T["sets"](ck, d)
        if sp.is_file():
            try:
                sets[ck] = load_sets(sp)
            except Exception as e:  # noqa: BLE001
                log(f"  [{name}] head sets unreadable for {ck}: {e}")
    for ck in ("teacher", "base"):
        if ck in sets and kind in sets[ck]:
            res["concentration"][ck] = concentration(sets[ck], kind)
    pools = {}
    for pn, spec in T["pools"].items():
        try:
            pools[pn] = load_pool(A, spec, sets.get("base"), kind)
            res["pools"][pn] = {"n": len(pools[pn]), "heads": sorted(pools[pn])}
        except Exception as e:  # noqa: BLE001
            log(f"  [{name}] pool {pn} not loaded: {e}")
    if "mistill" in pools and "random" in pools:
        res["pools"]["overlap_mistill_random"] = len(set(pools["mistill"]) & set(pools["random"]))
    # self-check: the stored random pool equals the trainer's draw recomputed from the untrained student's ranking
    if "base" in sets and T["pools"].get("random", ("", ""))[1] == "pools" and "mistill" in pools:
        rec = resample_pool(pools["mistill"], sets["base"], kind, pool_seed=0)
        res["self_checks"]["random_pool_recomputed_equals_stored"] = (set(rec) == set(pools["random"]))
    if "base" in sets and "mistill" in pools and kind in sets["base"]:
        res["self_checks"]["mistill_pool_is_base_top40"] = (set(pools["mistill"]) == set(topk(sets["base"], kind, 40)))
    base_top = {k: set(topk(sets["base"], kind, k)) for k in (8, 40)} if "base" in sets and kind in sets["base"] else {}
    teach_top = {k: set(topk(sets["teacher"], kind, k)) for k in (8, 40)} if "teacher" in sets and kind in sets["teacher"] else {}
    for ck, s in sets.items():
        if kind not in s:
            continue
        o = {}
        for k in (8, 40):
            own = set(topk(s, kind, k))
            if "mistill" in pools:
                o[f"top{k}_in_mistill_pool"] = len(own & set(pools["mistill"]))
            if "random" in pools:
                o[f"top{k}_in_random_pool"] = len(own & set(pools["random"]))
            if base_top and ck != "base":
                o[f"top{k}_in_base_top{k}"] = len(own & base_top[k])
            if teach_top and ck != "teacher" and len(s[kind]["ranking_contrast"]) == len(sets["teacher"][kind]["ranking_contrast"]):
                o[f"top{k}_in_teacher_top{k}"] = len(own & teach_top[k])
        res["overlaps"][ck] = o
    # self-checks against the paper's values
    for key, want in T.get("paper", {}).items():
        if key.endswith("@40"):
            ck = key[:-3]; got = res["checkpoints"].get(ck, {}).get("summary", {}).get("rec_global@40", {}).get("median")
        else:
            got = res["contrasts"].get(key, {}).get("rec_global@40", {}).get("median")
        res["self_checks"][f"paper:{key}"] = {"paper": want, "here_median": got,
                                              "within_0.02": (got is not None and abs(got - want) <= 0.02)}
    return res


def fmt(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def md_report(R):
    L = ["# DT-006 step 1 — the cross-task split (artifacts in hand)", ""]
    L += ["Recovery = (ki_set@k − corrupt) / (all − corrupt), events with a donor and range ≥ 1 nat; per input the mean over its events; "
          "median over inputs [bootstrap mean 95 %]. Margins in nats. Kind: P2C (MuSiQue: P2, the final-line event).", ""]
    for name, res in R["tasks"].items():
        L += [f"## {name} ({res['kind']})", "", "| checkpoint | inputs / events | rec@8 | rec@40 | rec@100 | random@40 | bottom@40 | range | clean | corrupt | gain@40 (nats) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for ck, c in res["checkpoints"].items():
            s = c["summary"]; cov = c["coverage"]
            g = lambda q: s.get(q, {}).get("median")
            L.append(f"| {ck} | {cov.get('inputs_evaluable', 0)} / {cov.get('events_evaluable', 0)} | {fmt(g('rec_global@8'))} | {fmt(g('rec_global@40'))} | "
                     f"{fmt(g('rec_global@100'))} | {fmt(g('rec_random@40'))} | {fmt(g('rec_bottom@40'))} | {fmt(g('range'), 1)} | {fmt(g('clean'), 1)} | "
                     f"{fmt(g('corrupt'), 1)} | {fmt(g('gain_global@40'), 2)} |")
        if res["contrasts"]:
            L += ["", "| contrast (seed-matched, common support) | rec@40 median | mean [95 %] | above / n | rec@8 median | gain@40 nats median |", "|---|---|---|---|---|---|"]
            for label, c in res["contrasts"].items():
                r = c.get("rec_global@40", {}); m = r.get("mean_ci", [None] * 3)
                L.append(f"| {label} | {fmt(r.get('median'))} | {fmt(m[0])} [{fmt(m[1])}, {fmt(m[2])}] | {r.get('inputs_above', '—')} / {r.get('n', '—')} | "
                         f"{fmt(c.get('rec_global@8', {}).get('median'))} | {fmt(c.get('gain_global@40', {}).get('median'), 2)} |")
        if res["concentration"]:
            L += ["", "| contrast importance | alignment | positive heads / total | top-8 share | top-40 share | n50 | n80 |", "|---|---|---|---|---|---|---|"]
            for ck, c in res["concentration"].items():
                L.append(f"| {ck} | {c.get('alignment', c.get('note'))} | {c.get('n_positive', '—')} / {c.get('n_heads_total', '—')} | {fmt(c.get('top8_share'))} | {fmt(c.get('top40_share'))} | {c.get('n50', '—')} | {c.get('n80', '—')} |")
        if res["overlaps"]:
            cols = sorted({k for o in res["overlaps"].values() for k in o})
            L += ["", "| own top-k overlap | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for ck, o in res["overlaps"].items():
                L.append(f"| {ck} | " + " | ".join(str(o.get(c, "—")) for c in cols) + " |")
        if res["pools"]:
            L += ["", f"pools: " + ", ".join(f"{k} n={v['n']}" if isinstance(v, dict) else f"{k}={v}" for k, v in res["pools"].items())]
        if res["self_checks"]:
            L += ["", "self-checks: " + "; ".join(f"{k}: {v}" for k, v in res["self_checks"].items())]
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    A = Path(a.artifacts); logs = []
    def log(s):
        print(s, flush=True); logs.append(s)
    R = {"artifacts": str(A), "tasks": {}}
    for name in a.tasks.split(","):
        log(f"== {name} ==")
        R["tasks"][name] = run_task(A, name, TASKS[name], log)
    R["log"] = logs
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(R, indent=1))
    Path(a.out + ".md").write_text(md_report(R))
    log(f"wrote {a.out}.json / .md")


if __name__ == "__main__":
    main()
