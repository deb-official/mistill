#!/usr/bin/env python3
"""DT-003 A1 reader, companion to read_ef.py -- the reports the user's review of the lock brief asked for (2026-10-17), from the
SAME stored generations and the same classifier (nothing regenerated):
  1. the original -> flipped transition table per behavioural arm (paired by sample index; categories A_only / B_only / both /
     neither / invalid);
  2. the two contributions to D per arm: loss of A-only = [P(A_only | original) - P(A_only | flipped)] / 2 and gain of B-only =
     [P(B_only | flipped) - P(B_only | original)] / 2 (they sum to D), with clustered intervals;
  3. the category-level secondary (§1b.1): category = the ICD-10-CM three-character category; v_cat = +1 if any answered code is in
     A's category and none in B's, -1 for the reverse, 0 otherwise; cases whose A and B share a category are excluded (count reported);
     D_cat and follow_cat per arm;
  4. the paired backend contrast per arm: D under vLLM (behavioural) minus D under HF clean, per case, clustered; and for the student
     pair the HF G_clean / G_sham / G_target beside L;
  5. precision per contrast from the per-case values: SD, the n for delta in {0.10, 0.15, 0.20} at 80 % power (two-sided 0.05, normal
     approximation), the detectable delta at n = 30, for the behavioural pair, each arm's target - sham, and L.
  python scripts/rebuttal/read_ef_extra.py --cases $T/cases.jsonl --inventory $D/data/mimic4/ef_pilot30a2_original/inventory.json \
      --ledger $T/approval_ledger.csv --accepted-only --behav teacher=$T/gen/teacher ... --hf teacher=$T/hf/teacher ... \
      --pair mistill:cotkd --out $T/read_ef_extra.json --md $T/read_ef_extra.md
"""
import argparse, json, math, sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from ef_common import CONDS, arm_table, classify, clustered_summary, fmt, gen_path, load_cases, read_meta, score_arm   # noqa: E402
from read_ef import ci_str, hf_arms                                                                                      # noqa: E402

CATS = ("A_only", "B_only", "both", "neither", "invalid")
Z80 = 1.959964 + 0.841621


def cat5(c):
    return "invalid" if c.startswith("invalid") else c


def per_sample(arm_dir, cases, valid, conds, cap, n_samples=None):
    """{case: {cond: {k: (cat5, v, pred)}}} from the stored generations, via the same classifier as the primary reader."""
    out = {}
    for c in cases:
        cid, A, B = c["case_id"], c["A"], c["B"]
        out[cid] = {}
        for cond in conds:
            meta = read_meta(arm_dir, cond)
            ks = sorted({k for (e, k) in meta if e == cid}) if n_samples is None else list(range(n_samples))
            d = {}
            for k in ks:
                p = gen_path(arm_dir, cond, cid, k)
                if not p.exists():
                    continue
                m = meta.get((cid, k), {})
                cat, v, pred, _ = classify(p.read_text(), A, B, valid, m.get("n_gen_tokens"), m.get("finish"), cap)
                d[k] = (cat5(cat), v, pred or [])
            out[cid][cond] = d
    return out


def v_cat(pred, A, B):
    ca, cb = A[:3], B[:3]
    a = any(p[:3] == ca for p in pred); b = any(p[:3] == cb for p in pred)
    return 1 if a and not b else -1 if b and not a else 0


def precision(series, deltas=(0.10, 0.15, 0.20), n_at=30):
    x = np.array([v for v in series.values() if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if len(x) < 3:
        return {"n": int(len(x))}
    sd = float(np.std(x, ddof=1))
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": sd,
            "n_for_delta": {str(d): int(math.ceil((Z80 * sd / d) ** 2)) if sd > 0 else 1 for d in deltas},
            "delta_at_n": {str(n_at): float(Z80 * sd / math.sqrt(n_at))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True); ap.add_argument("--inventory", required=True)
    ap.add_argument("--behav", action="append", default=[]); ap.add_argument("--hf", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[]); ap.add_argument("--hf-set", default="top40")
    ap.add_argument("--ledger", default=""); ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--n-samples", type=int, default=0); ap.add_argument("--cap", type=int, default=16384)
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    cases = load_cases(a.cases, a.ledger or None, a.accepted_only)
    cl = {c["case_id"]: c["patient"] for c in cases}; byid = {c["case_id"]: c for c in cases}
    valid = {c for c, _ in json.loads(Path(a.inventory).read_text())}
    ns = a.n_samples or None
    res = {"n_cases": len(cases), "transition": {}, "decomposition": {}, "category": {}, "backend": {}, "G": {}, "precision": {}}
    md = [f"# read_ef_extra — {len(cases)} cases / {len(set(cl.values()))} patients (same generations and classifier as read_ef; review additions)", ""]
    same_cat = [c["case_id"] for c in cases if c["A"][:3] == c["B"][:3]]
    behav = {}
    for spec in a.behav:
        name, d = spec.split("=", 1)
        behav[name] = per_sample(d, cases, valid, ("original", "flipped"), a.cap, ns)
    # ---- 1. transition tables, 2. decomposition, 3. category secondary
    for name, ps in behav.items():
        T = Counter(); lossA = {}; gainB = {}; D = {}; Dcat = {}; fo_cat = {}; ff_cat = {}
        for cid in cl:
            o, f = ps[cid].get("original", {}), ps[cid].get("flipped", {})
            for k in sorted(set(o) & set(f)):
                T[(o[k][0], f[k][0])] += 1
            if o and f:
                po = {c: np.mean([x[0] == c for x in o.values()]) for c in ("A_only", "B_only")}
                pf = {c: np.mean([x[0] == c for x in f.values()]) for c in ("A_only", "B_only")}
                lossA[cid] = (po["A_only"] - pf["A_only"]) / 2; gainB[cid] = (pf["B_only"] - po["B_only"]) / 2
                D[cid] = (np.mean([x[1] for x in o.values()]) - np.mean([x[1] for x in f.values()])) / 2
                if cid not in same_cat:
                    A, B = byid[cid]["A"], byid[cid]["B"]
                    vo = [v_cat(x[2], A, B) for x in o.values()]; vf = [v_cat(x[2], A, B) for x in f.values()]
                    Dcat[cid] = (np.mean(vo) - np.mean(vf)) / 2; fo_cat[cid] = np.mean([v == 1 for v in vo]); ff_cat[cid] = np.mean([v == -1 for v in vf])
        res["transition"][name] = {f"{i}->{j}": T[(i, j)] for i in CATS for j in CATS}
        res["decomposition"][name] = {"loss_A_only": clustered_summary(lossA, cl), "gain_B_only": clustered_summary(gainB, cl), "D": clustered_summary(D, cl),
                                      "cases": {c: {"loss_A": lossA[c], "gain_B": gainB[c], "D": D[c]} for c in D}}
        res["category"][name] = {"D_cat": clustered_summary(Dcat, cl) if Dcat else None, "follow_cat_original": float(np.mean(list(fo_cat.values()))) if fo_cat else None,
                                 "follow_cat_flipped": float(np.mean(list(ff_cat.values()))) if ff_cat else None, "n_cases": len(Dcat), "excluded_same_category": same_cat}
        n_pairs = sum(T.values())
        md += [f"## {name} — original → flipped transitions (paired by sample index; {n_pairs} pairs over {len(D)} cases)", "",
               "| original \\ flipped | " + " | ".join(CATS) + " |", "|---|" + "---|" * len(CATS)]
        for i in CATS:
            md.append(f"| {i} | " + " | ".join(str(T[(i, j)]) for j in CATS) + " |")
        dec = res["decomposition"][name]
        md += ["", f"D = loss of A-only + gain of B-only: **{ci_str(dec['D'])}** = {ci_str(dec['loss_A_only'])} + {ci_str(dec['gain_B_only'])} "
               f"(share of D from gaining B: {fmt(dec['gain_B_only']['mean'] / dec['D']['mean']) if dec['D']['mean'] else 'n/a'})"]
        cat = res["category"][name]
        if cat["D_cat"]:
            md.append(f"Category-level secondary (3-character category; {cat['n_cases']} cases, {len(same_cat)} excluded for a shared category): "
                      f"D_cat {ci_str(cat['D_cat'])}; follow_cat original / flipped {fmt(cat['follow_cat_original'])} / {fmt(cat['follow_cat_flipped'])}")
        md.append("")
    # ---- 4. backend contrast + G's, 5. precision
    hf = {}
    for spec in a.hf:
        name, root = spec.split("=", 1)
        arms = hf_arms(root); tabs = {}
        for arm, s, kind, draw in arms:
            if arm == "clean" or (s == a.hf_set and kind in ("sham", "target")):
                tabs[kind] = arm_table(score_arm(Path(root) / arm, cases, valid, ("original", "flipped"), ns, a.cap), cases)
        hf[name] = tabs
    md += ["## Backend contrast per arm: D(vLLM) − D(HF clean), per case", ""]
    for name in behav:
        if name in hf and "clean" in hf[name]:
            Dv = res["decomposition"][name]["cases"]
            diff = {c: Dv[c]["D"] - hf[name]["clean"][c]["D"] for c in Dv if c in hf[name]["clean"] and not math.isnan(hf[name]["clean"][c]["D"])}
            cs = clustered_summary(diff, cl); res["backend"][name] = cs
            md.append(f"- {name}: {ci_str(cs)} over {cs['n_cases']} cases (sign p {cs['sign_p']:.2g})")
    md.append("")
    for pr in a.pair:
        x, y = pr.split(":")
        if x in hf and y in hf and all(k in hf[x] and k in hf[y] for k in ("clean", "sham", "target")):
            G = {}
            for k in ("clean", "sham", "target"):
                G[k] = {c: hf[x][k][c]["D"] - hf[y][k][c]["D"] for c in cl if c in hf[x][k] and c in hf[y][k]
                        and not math.isnan(hf[x][k][c]["D"]) and not math.isnan(hf[y][k][c]["D"])}
            L = {c: G["sham"][c] - G["target"][c] for c in G["clean"] if c in G["sham"] and c in G["target"]}
            res["G"][pr] = {k: clustered_summary(G[k], cl) for k in G}; res["G"][pr]["L"] = clustered_summary(L, cl)
            md += [f"## HF G = D_{x} − D_{y} on the {a.hf_set} set", "", "| G_clean | G_sham | G_target | L = G_sham − G_target |", "|---|---|---|---|",
                   f"| {ci_str(res['G'][pr]['clean'])} | {ci_str(res['G'][pr]['sham'])} | {ci_str(res['G'][pr]['target'])} | {ci_str(res['G'][pr]['L'])} |", ""]
            res["precision"][f"L {pr}"] = precision(L)
            # behavioural pair
            Dx, Dy = res["decomposition"].get(x, {}).get("cases", {}), res["decomposition"].get(y, {}).get("cases", {})
            dD = {c: Dx[c]["D"] - Dy[c]["D"] for c in Dx if c in Dy}
            res["precision"][f"behavioural dD {pr}"] = precision(dD)
    for name, tabs in hf.items():
        if "sham" in tabs and "target" in tabs and "clean" in tabs:
            ts = {c: (tabs["clean"][c]["D"] - tabs["target"][c]["D"]) - (tabs["clean"][c]["D"] - tabs["sham"][c]["D"]) for c in cl
                  if all(c in tabs[k] and not math.isnan(tabs[k][c]["D"]) for k in ("clean", "sham", "target"))}
            res["precision"][f"target-sham {name}"] = precision(ts)
    md += ["## Precision from the per-case values (SD; n for δ at 80 % power, two-sided 0.05; detectable δ at n = 30)", "",
           "| contrast | n | mean | SD | n for δ 0.10 | δ 0.15 | δ 0.20 | detectable δ at n 30 |", "|---|---|---|---|---|---|---|---|"]
    for k, p in res["precision"].items():
        if "sd" in p:
            md.append(f"| {k} | {p['n']} | {fmt(p['mean'])} | {fmt(p['sd'])} | {p['n_for_delta']['0.1']} | {p['n_for_delta']['0.15']} | {p['n_for_delta']['0.2']} | {fmt(p['delta_at_n']['30'])} |")
    md += ["", "F1 is reported for the original condition only (the per-condition gold is the original list; flipped-condition F1 against it is not counterfactual accuracy)."]
    text = "\n".join(md); print(text)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    if a.md:
        Path(a.md).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
