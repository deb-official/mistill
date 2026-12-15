#!/usr/bin/env python3
"""DT-011-USE -- THE read (PLAN/DT-011-USE.md §2 items 8-10, §3 items 5-7, §4). Numbers only.

Part A (--part A --batch mdace|test250): per event of a role and pool, AP and R@3 of the gold windows in the order of the pool's
per-window mass (use_localize.average_precision / recall_at); per input the mean over its events. Contrasts:
  seed-matched groups -> codiesp_transfer_read.mean_contrast (the DT-007 / §6 statistic, unchanged);
  bf16 RandHeads (four runs, not seed-matched) -> per input the MISTILL seed mean minus the RandHeads run mean, input bootstrap
  (10,000, seed 0).
VALIDITY first: the teacher's locus pool, window role, MAP minus the per-input expected random AP, interval above 0.
Baselines on the same events: BM25 (once per input and code), the allheads pool, gradient x input (first P1 event per code).
Part B (--part B): per arm the units of use_flag.py; logistic regression (standardised, L2, C 1) on C and on C + H, note-grouped 5-fold
CV repeated over seeds 0-9 (pooled out-of-fold AUROC); Delta = AUROC(C+H) - AUROC(C). PRIMARY: mean over the three bf16 seed pairs of
Delta_MISTILL - Delta_CoT-KD; 2,000 note-bootstrap draws (seed 0), refit inside every draw with one CV split seeded by the draw.
The lock is checked first (exit 3); an existing output is never overwritten.

  python scripts/dt011/use_read.py --part A --root $A/DT-011/USE --batch mdace --lock $A/DT-011/USE/LOCK.json --out $A/DT-011/USE_RESULT_A_mdace
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
for p in (HERE.parent, HERE.parents[1] / "dt007", HERE.parents[1] / "dt006"):
    sys.path.insert(0, str(p))
from codiesp_transfer_read import boot_idx, mean_contrast, sign_test   # noqa: E402
import lock as LK                                                      # noqa: E402
from use_localize import average_precision, random_ap, recall_at       # noqa: E402

SEEDS = (0, 1, 2)
G = {"bf16": ("Qwen3-4B__mech__s{}", "Qwen3-4B__vanilla_bf16__s{}"),
     "fp32": ("Qwen3-4B__mech_fp32_l0.01__s{}", "Qwen3-4B__vanilla__s{}"),
     "rand_fp32_matched": ("Qwen3-4B__mech__s{}", "Qwen3-4B__mech_randheads_pool0_l0.3__s{}")}
RAND_BF16 = ["Qwen3-4B__mech_randheads_t1__s0", "Qwen3-4B__mech_randheads_t1__s1",
             "Qwen3-4B__mech_randheads_pool0_t1__s1", "Qwen3-4B__mech_randheads_pool0_t1__s2"]
MEANINGFUL_A, RAND_MARGIN_A, NOT_COMPETITIVE = 0.05, 0.02, 0.10
MEANINGFUL_B_DELTA, MEANINGFUL_B_CONTRAST = 0.03, 0.02


# ------------------------------------------------------------------ Part A
def load_a(root, batch):
    arms = {}
    for d in sorted((Path(root) / "A").iterdir()):
        bd = d / batch
        if (bd / "DONE").exists():
            arms[d.name] = [json.loads(f.read_text()) for f in sorted(bd.glob("*.json")) if f.name != "META.json"]
    return arms


def per_input_metric(recs, pool, role, metric):
    """{input: mean over its events of `role` of AP / R@3 for `pool`}; events without a scorable ranking are left out."""
    f = average_precision if metric == "AP" else recall_at
    out = {}
    for r in recs:
        gw = r.get("gold_windows", {}); vals = []
        for e in r.get("events", []):
            if e["role"] == role and pool in e["win"]:
                v = f(e["win"][pool], gw.get(e["code"], []))
                if v is not None:
                    vals.append(v)
        if vals:
            out[r["input"]] = float(np.mean(vals))
    return out


def per_input_random(recs, role):
    out = {}
    for r in recs:
        gw = r.get("gold_windows", {}); n = r.get("n_windows", 0)
        vals = [random_ap(n, len(gw.get(e["code"], []))) for e in r.get("events", []) if e["role"] == role]
        vals = [v for v in vals if v is not None]
        if vals:
            out[r["input"]] = float(np.mean(vals))
    return out


def per_input_bm25(recs, role, metric):
    f = average_precision if metric == "AP" else recall_at
    out = {}
    for r in recs:
        gw, bm = r.get("gold_windows", {}), r.get("bm25", {})
        vals = [f(bm[e["code"]], gw.get(e["code"], [])) for e in r.get("events", []) if e["role"] == role and bm.get(e["code"]) is not None]
        vals = [v for v in vals if v is not None]
        if vals:
            out[r["input"]] = float(np.mean(vals))
    return out


def per_input_grad(recs, metric):
    """Gradient x input on the first P1 event per code; and the arm's own pool, window role, on the SAME (input, code) units."""
    f = average_precision if metric == "AP" else recall_at
    g, o = {}, {}
    for r in recs:
        gw = r.get("gold_windows", {}); gv, ov = [], []
        first = {}
        for e in r.get("events", []):
            if e["role"] == "window" and e["code"] not in first:
                first[e["code"]] = e
        for u in r.get("grad", []):
            a = f(u["win"], gw.get(u["code"], [])); e = first.get(u["code"])
            if a is not None and e is not None and "own" in e["win"]:
                gv.append(a); ov.append(f(e["win"]["own"], gw[u["code"]]))
        if gv:
            g[r["input"]] = float(np.mean(gv)); o[r["input"]] = float(np.mean(ov))
    return g, o


def level(v):
    if not v:
        return {"n_inputs": 0}
    x = np.array(list(v.values())); b = x[boot_idx(len(x))].mean(1)
    return {"n_inputs": len(x), "mean": float(x.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "median": float(np.median(x))}


def diff(a, b):
    """Paired per input a - b, input bootstrap."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n_inputs": 0}
    d = np.array([a[i] - b[i] for i in ids]); bt = d[boot_idx(len(ids))].mean(1)
    return {"n_inputs": len(ids), "mean": float(d.mean()), "ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
            "median": float(np.median(d)), "sign": sign_test(list(d))}


def mean_over(vs):
    ids = sorted(set.intersection(*[set(v) for v in vs])) if vs else []
    return {i: float(np.mean([v[i] for v in vs])) for i in ids}


def read_a(arms, batch):
    res = {"batch": batch, "arms_done": sorted(arms), "validity": {}, "primary": {}, "secondary": {}}
    T = arms.get("teacher")
    if T:
        t_ap = per_input_metric(T, "teacher", "window", "AP"); rnd = per_input_random(T, "window")
        res["validity"] = {"teacher_MAP": level(t_ap), "random_expected_AP": level(rnd), "teacher_minus_random": diff(t_ap, rnd)}
        v = res["validity"]["teacher_minus_random"]; res["validity"]["met"] = bool(v.get("n_inputs") and v["ci95"][0] > 0)
    else:
        res["validity"]["met"] = False
    def by_seed(tmpl, pool="own", role="window", metric="AP"):
        return {s: per_input_metric(arms[tmpl.format(s)], pool, role, metric) for s in SEEDS if tmpl.format(s) in arms}
    for g, (a, b) in G.items():
        for pool, role, metric in [("own", "window", "AP"), ("own", "window", "R@3"), ("own", "P1", "AP"), ("own", "P2C", "AP"),
                                   ("sup", "window", "AP"), ("random", "window", "AP"), ("own_cx", "window", "AP")]:
            A_, B_ = by_seed(a, pool, role, metric), by_seed(b, pool, role, metric)
            if A_ and B_:
                res["secondary"][f"{g}|{pool}|{role}|{metric}"] = mean_contrast(A_, B_)
    prim = res["secondary"].get("bf16|own|window|AP", {"n_inputs": 0})
    mis = mean_over(list(by_seed(G["bf16"][0]).values()))
    rb = [per_input_metric(arms[r], "own", "window", "AP") for r in RAND_BF16 if r in arms]
    rand = diff(mis, mean_over(rb)) if rb else {"n_inputs": 0}
    res["secondary"]["bf16_mistill_minus_randheads_bf16_4runs|own|window|AP"] = rand
    det = bool(prim.get("n_inputs") and prim["ci95"][0] > 0)
    rand_ok = bool(rand.get("n_inputs") and rand["mean"] >= RAND_MARGIN_A and rand["ci95"][0] > 0)
    res["primary"] = {"cell": "bf16 MISTILL - bf16 CoT-KD | own | window | MAP", **prim, "detected": det,
                      "randheads_bf16": rand, "meaningful": bool(det and prim["mean"] >= MEANINGFUL_A and rand_ok and res["validity"]["met"]),
                      "label": ("no target" if not res["validity"]["met"] else None)}
    # baselines: absolute MAPs on each arm's own events
    levels = {}
    for arm, recs in arms.items():
        pools = {p for r in recs for e in r.get("events", []) for p in e["win"]}
        levels[arm] = {p: level(per_input_metric(recs, p, "window", "AP")) for p in sorted(pools)}
        levels[arm]["bm25"] = level(per_input_bm25(recs, "window", "AP"))
        levels[arm]["random_expected"] = level(per_input_random(recs, "window"))
        g, o = per_input_grad(recs, "AP")
        if g:
            levels[arm]["grad_x_input_first_P1"] = level(g); levels[arm]["own_window_same_units"] = level(o); levels[arm]["own_minus_grad"] = diff(o, g)
    res["levels"] = levels
    if mis and levels:
        best = max((levels[a].get("bm25", {}).get("mean", -1), "bm25") for a in levels)
        mis_map = float(np.mean(list(mis.values())))
        res["competitiveness"] = {"bf16_mistill_MAP": mis_map, "bm25_MAP": best[0],
                                  "not_competitive": bool(best[0] - mis_map > NOT_COMPETITIVE)}
    return res


# ------------------------------------------------------------------ Part B
CONF = ("p1_margin", "p2_margin_mean", "logprob_mean")
HEAD = ("line", "cand", "doc", "trace", "win_entropy", "win_max")


def unit_matrix(recs):
    """(X_conf, X_full, y, note index) with missing values -> 0 plus an indicator column."""
    rows_c, rows_h, y, g = [], [], [], []
    for k, r in enumerate(recs):
        for u in r.get("units", []):
            c = [u["conf"][f] for f in CONF]; h = [u[role][f] for role in ("window", "P1") for f in HEAD]
            rows_c.append(c); rows_h.append(h); y.append(u["y"]); g.append(k)
    def fill(rows):
        a = np.array([[np.nan if v is None else float(v) for v in r] for r in rows], float) if rows else np.zeros((0, 0))
        miss = np.isnan(a); a = np.where(miss, 0.0, a)
        ind = miss[:, miss.any(0)].astype(float)
        return np.hstack([a, ind])
    Xc = fill(rows_c); Xh = fill(rows_h)
    return Xc, np.hstack([Xc, Xh]), np.array(y), np.array(g)


def cv_auc(X, y, g, seeds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    if len(set(y)) < 2:
        return None
    aucs = []
    for s in seeds:
        notes = np.unique(g); perm = np.random.default_rng(s).permutation(notes); fold = {n: i % 5 for i, n in enumerate(perm)}
        f = np.array([fold[n] for n in g]); p = np.zeros(len(y))
        for k in range(5):
            tr, te = f != k, f == k
            if not te.any() or len(set(y[tr])) < 2:
                p[te] = y[tr].mean() if tr.any() else 0.5; continue
            sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        aucs.append(roc_auc_score(y, p))
    return float(np.mean(aucs))


def delta(recs, seeds):
    Xc, Xf, y, g = unit_matrix(recs)
    a, b = cv_auc(Xc, y, g, seeds), cv_auc(Xf, y, g, seeds)
    return None if a is None or b is None else {"auc_conf": a, "auc_full": b, "delta": b - a, "n_units": int(len(y)), "pos_rate": float(y.mean())}


def boot_delta_contrast(A, B, n_boot=2000):
    """A, B: {seed: [records]} with the same notes. Mean over seed pairs of Delta_A - Delta_B, note bootstrap with refit."""
    seeds = sorted(set(A) & set(B))
    point = np.mean([delta(A[s], range(10))["delta"] - delta(B[s], range(10))["delta"] for s in seeds])
    ids = sorted(set.intersection(*[{r["input"] for r in A[s]} for s in seeds], *[{r["input"] for r in B[s]} for s in seeds]))
    ia = {s: {r["input"]: r for r in A[s]} for s in seeds}; ib = {s: {r["input"]: r for r in B[s]} for s in seeds}
    rng = np.random.default_rng(0); bs, bsa = [], []
    for k in range(n_boot):
        pick = [ids[j] for j in rng.integers(0, len(ids), len(ids))]
        v, va = [], []
        for s in seeds:
            da = delta([dict(ia[s][i], input=f"{i}#{n}") for n, i in enumerate(pick)], [k]); db = delta([dict(ib[s][i], input=f"{i}#{n}") for n, i in enumerate(pick)], [k])
            if da and db:
                v.append(da["delta"] - db["delta"]); va.append(da["delta"])
        if v:
            bs.append(np.mean(v)); bsa.append(np.mean(va))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"n_notes": len(ids), "seeds": seeds, "contrast": float(point), "ci95": ci(bs), "delta_A_ci95": ci(bsa), "n_boot": len(bs)}


def read_b(root):
    arms = {}
    for d in sorted((Path(root) / "B").iterdir()):
        if (d / "DONE").exists():
            arms[d.name] = [json.loads(f.read_text()) for f in sorted(d.glob("*.json")) if f.name != "META.json"]
    res = {"arms_done": sorted(arms), "per_arm": {a: delta(r, range(10)) for a, r in arms.items()},
           "counts": {a: {"notes": len(r), "valid": sum(x["answer_valid"] for x in r), "no_event": sum(x.get("n_no_event", 0) for x in r)} for a, r in arms.items()}}
    a_t, b_t = G["bf16"]
    A = {s: arms[a_t.format(s)] for s in SEEDS if a_t.format(s) in arms}; B = {s: arms[b_t.format(s)] for s in SEEDS if b_t.format(s) in arms}
    if A and B:
        c = boot_delta_contrast(A, B)
        dA = float(np.mean([res["per_arm"][a_t.format(s)]["delta"] for s in c["seeds"]]))
        det = c["ci95"][0] > 0
        res["primary"] = {"cell": "Delta_MISTILL - Delta_CoT-KD (bf16, three seed pairs)", **c, "delta_mistill": dA, "detected": bool(det),
                          "meaningful": bool(det and dA >= MEANINGFUL_B_DELTA and c["delta_A_ci95"][0] > 0 and c["contrast"] >= MEANINGFUL_B_CONTRAST)}
    a_t, b_t = G["fp32"]
    A = {s: arms[a_t.format(s)] for s in SEEDS if a_t.format(s) in arms}; B = {s: arms[b_t.format(s)] for s in SEEDS if b_t.format(s) in arms}
    if A and B:
        res["secondary_fp32"] = boot_delta_contrast(A, B, n_boot=500)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("A", "B"), required=True); ap.add_argument("--root", required=True); ap.add_argument("--batch", default="mdace")
    ap.add_argument("--lock", required=True); ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    ap.add_argument("--no-lock", action="store_true", help="smokes only: never for the real read")
    a = ap.parse_args()
    if not a.no_lock:
        bad = LK.check(a.lock, a.repo)
        if bad:
            print("LOCK MISMATCH:", *bad, sep="\n  "); return 3
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        print(f"exists, never overwritten: {out}.json"); return 2
    res = read_a(load_a(a.root, a.batch), a.batch) if a.part == "A" else read_b(a.root)
    res["rule"] = "PLAN/DT-011-USE.md"
    out.parent.mkdir(parents=True, exist_ok=True); out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("validity", "primary", "competitiveness")}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
