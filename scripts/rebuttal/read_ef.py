#!/usr/bin/env python3
"""DT-003 A1 reader: memo-ready tables from the evidence-flip generations -- the behavioural half (D, s, rates, paired
success, stability per arm; ΔD between arms with patient-clustered intervals), the causal half (ΔD = D_clean -
D_intervened per nominated set and intervention against its controls, validity and accuracy alongside) and the
pre-specified interaction L = (G_clean - G_target) - (G_clean - G_control) per --pair with its clustered bootstrap
interval ("L supported" = the 95% interval lies above 0; primary contrast target = evidence-key mask on the arm's own
set, control = the sham mask on the same set; random heads and component necessity are secondary). Memo A1 §1.3–§1.4.
Numbers only; the scoring is ef_common.score_arm (the same code as ef_score.py).

  python scripts/rebuttal/read_ef.py --cases $A/smoke_dev3/cases.jsonl --inventory $D/data/mimic4/ef_smoke3_original/inventory.json \
      --behav teacher=$A/smoke_dev3/gen/teacher --behav mistill=$A/smoke_dev3/gen/Qwen3-4B__mech__s0 --behav cotkd=$A/smoke_dev3/gen/Qwen3-4B__vanilla_bf16__s0 \
      --hf teacher=$A/smoke_dev3/hf/teacher --hf mistill=$A/smoke_dev3/hf/Qwen3-4B__mech__s0 --hf cotkd=$A/smoke_dev3/hf/Qwen3-4B__vanilla_bf16__s0 \
      --pair mistill:cotkd --out $A/smoke_dev3/read_ef.json --md $A/smoke_dev3/read_ef.md
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from ef_common import CONDS, arm_table, cluster_key, clustered_summary, fmt, load_cases, score_arm   # noqa: E402
from ef_score import summarize                                                         # noqa: E402
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import get_task                                                     # noqa: E402


def nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def hf_arms(root):
    """[(arm dir name, set, kind, draw)] of an ef_intervene_generate output root."""
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text()) if (root / "config.json").exists() else {}
    names = cfg.get("arms") or [str(p.relative_to(root)) for p in root.glob("*/*/") if p.name != "generations"]
    out = []
    for a in names:
        if a == "clean":
            out.append((a, None, "clean", None)); continue
        s, k = a.split("/", 1)
        kind, draw = (k.rsplit("_d", 1) + [None])[:2] if "_d" in k else (k, None)
        out.append((a, s, kind, None if draw is None else int(draw)))
    return out


def ci_str(c):
    return f"{fmt(c['mean'])} [{fmt(c['ci'][0])}, {fmt(c['ci'][1])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True); ap.add_argument("--inventory", default="", help="not used by a QA task")
    ap.add_argument("--task", default="icd", help="DT-004: musique -> the task's parser, alias A / B rule, official F1, group clustering; P (paired success) beside D")
    ap.add_argument("--behav", action="append", default=[], help="name=<ef_generate out dir>")
    ap.add_argument("--hf", action="append", default=[], help="name=<ef_intervene_generate out root>")
    ap.add_argument("--pair", action="append", default=[], help="a:b (MISTILL:CoT-KD) for ΔD and L")
    ap.add_argument("--conds", default=",".join(CONDS)); ap.add_argument("--hf-conds", default="original,flipped")
    ap.add_argument("--n-samples", type=int, default=0); ap.add_argument("--cap", type=int, default=16384)
    ap.add_argument("--ledger", default=""); ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--out", required=True); ap.add_argument("--md", default="")
    args = ap.parse_args()
    conds = [c for c in args.conds.split(",") if c]; hconds = [c for c in args.hf_conds.split(",") if c]
    cases = load_cases(args.cases, args.ledger or None, args.accepted_only)
    task = get_task(args.task)
    cl = {c["case_id"]: cluster_key(c) for c in cases}
    valid = {c for c, _ in json.loads(Path(args.inventory).read_text())} if args.inventory else task.valid_set("")
    ns = args.n_samples or None
    res = {"n_cases": len(cases), "n_patients": len(set(cl.values())), "behavioural": {}, "pairs": {}, "causal": {}, "L": {}}
    md = [f"# read_ef — {len(cases)} cases / {len(set(cl.values()))} patients", ""]
    # ---------------- behavioural
    btab = {}
    if args.behav:
        md += ["## Behavioural (vLLM): D per arm", "", "| arm | cases | D mean [95% CI, patient-clustered] | median | s | follow orig / flip | paired success | agree-with-original-v irr / order | invalid orig / flip | both orig / flip | F1 orig |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for spec in args.behav:
            name, d = spec.split("=", 1)
            tab = arm_table(score_arm(d, cases, valid, conds, ns, args.cap, task=task), cases)
            btab[name] = tab
            s = summarize(tab, cl, conds)
            res["behavioural"][name] = {"summary": s, "cases": tab}
            md.append(f"| {name} | {s['n_cases']} | {ci_str(s['D'])} | {fmt(s['D']['median'])} | {fmt(s['s_mean'])} | {fmt(s['follow_original'])} / {fmt(s['follow_flipped'])} | "
                      f"{fmt(s['paired_success'])} | {fmt(s['agree_irrelevant'])} / {fmt(s['agree_order'])} | {fmt(s.get('rate_invalid_original'))} / {fmt(s.get('rate_invalid_flipped'))} | "
                      f"{fmt(s.get('rate_both_original'))} / {fmt(s.get('rate_both_flipped'))} | {fmt(s.get('f1_original'))} |")
        md.append("")
        for pr in args.pair:
            a, b = pr.split(":")
            if a in btab and b in btab:
                dD = {c: btab[a][c]["D"] - btab[b][c]["D"] for c in cl if c in btab[a] and c in btab[b] and not nan(btab[a][c]["D"]) and not nan(btab[b][c]["D"])}
                cs = clustered_summary(dD, cl); res["pairs"][pr] = {"delta_D": cs, "cases": dD}
                md += [f"ΔD {a} − {b} (behavioural): {ci_str(cs)} over {cs['n_cases']} cases / {cs['n_clusters']} patients; higher {cs['higher']} / lower {cs['lower']}; sign p {cs['sign_p']:.2g}; Wilcoxon p {cs['wilcoxon_p']:.2g}", ""]
    # ---------------- causal
    htab = {}
    for spec in args.hf:
        name, root = spec.split("=", 1)
        arms = hf_arms(root)
        tabs = {}
        for a, s, kind, draw in arms:
            tabs[a] = arm_table(score_arm(Path(root) / a, cases, valid, hconds, ns, args.cap, task=task), cases)
        htab[name] = (arms, tabs)
        if "clean" not in tabs:
            md += [f"## Causal — {name}: no clean arm found under {root}", ""]; continue
        clean = tabs["clean"]
        rows = {}
        md += [f"## Causal (HF) — {name}", "", "| set | intervention | heads | D_clean | D_int | ΔD = D_clean − D_int [95% CI] | invalid orig / flip | F1 orig | mean v orig / flip |", "|---|---|---|---|---|---|---|---|---|"]
        sel = json.loads((Path(root) / "selection.json").read_text()) if (Path(root) / "selection.json").exists() else {}
        for a, s, kind, draw in arms:
            if a == "clean":
                continue
            t = tabs[a]
            dD = {c: clean[c]["D"] - t[c]["D"] for c in cl if c in clean and c in t and not nan(clean[c]["D"]) and not nan(t[c]["D"])}
            cs = clustered_summary(dD, cl)
            sm = summarize(t, cl, hconds)
            nh = len((sel.get("sets", {}).get(s, {}) or {}).get("heads", [])) if s else 0
            dP = {c: clean[c]["paired_success"] - t[c]["paired_success"] for c in cl if c in clean and c in t and not nan(clean[c]["paired_success"]) and not nan(t[c]["paired_success"])}
            rows[a] = {"set": s, "kind": kind, "draw": draw, "delta_D": cs, "delta_D_cases": dD, "D_int_mean": sm["D_case_mean"], "summary": sm,
                       "delta_P": clustered_summary(dP, cl), "delta_P_cases": dP, "P_int_mean": sm["paired_success"]}
            md.append(f"| {s} | {kind}{'' if draw is None else f' d{draw}'} | {nh} | {fmt(np.nanmean([clean[c]['D'] for c in dD]) if dD else float('nan'))} | {fmt(sm['D_case_mean'])} | {ci_str(cs)} | "
                      f"{fmt(sm.get('rate_invalid_original'))} / {fmt(sm.get('rate_invalid_flipped'))} | {fmt(sm.get('f1_original'))} | {fmt(sm.get('mean_v_original'))} / {fmt(sm.get('mean_v_flipped'))} |")
        sc = summarize(clean, cl, hconds)
        md += ["", f"clean (HF): D {ci_str(sc['D'])}; P (paired success) {ci_str(sc['P'])}; invalid orig / flip {fmt(sc.get('rate_invalid_original'))} / {fmt(sc.get('rate_invalid_flipped'))}; F1 orig {fmt(sc.get('f1_original'))}", ""]
        md += ["| set | intervention | P_clean | P_int | ΔP = P_clean − P_int [95% CI] |", "|---|---|---|---|---|"]
        for a, s, kind, draw in arms:
            if a == "clean" or a not in rows:
                continue
            r = rows[a]; dP = r["delta_P_cases"]
            md.append(f"| {s} | {kind}{'' if draw is None else f' d{draw}'} | {fmt(np.nanmean([clean[c]['paired_success'] for c in dP]) if dP else float('nan'))} | {fmt(r['P_int_mean'])} | {ci_str(r['delta_P'])} |")
        md.append("")
        # selectivity per set: target − sham, target − mean(randheads), necessity − mean(randsets)
        selv = {}
        for s in sorted({x[1] for x in arms if x[1]}):
            def dd(kind):
                ks = [a for a, ss, k, _ in arms if ss == s and k == kind]
                if not ks:
                    return None
                per = {}
                for c in cl:
                    vals = [rows[a]["delta_D_cases"].get(c) for a in ks if a in rows]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        per[c] = float(np.mean(vals))
                return per
            tg, sh, rh, ne, rs = dd("target"), dd("sham"), dd("randheads"), dd("necessity"), dd("randsets")
            contrasts = {}
            for lab, x, y in (("target-sham", tg, sh), ("target-randheads", tg, rh), ("necessity-randsets", ne, rs)):
                if x and y:
                    diff = {c: x[c] - y[c] for c in x if c in y}
                    contrasts[lab] = clustered_summary(diff, cl)
                    md.append(f"- {s} {lab}: {ci_str(contrasts[lab])} ({contrasts[lab]['n_cases']} cases)")
            # the same contrasts on P (DT-004: E_P = P_sham − P_target = ΔP_target − ΔP_sham; E_P^rand with the mean over the draws)
            def ddP(kind):
                ks = [a for a, ss, k, _ in arms if ss == s and k == kind and a in rows]
                per = {}
                for c in cl:
                    vals = [rows[a]["delta_P_cases"].get(c) for a in ks]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        per[c] = float(np.mean(vals))
                return per if ks else None
            tgP, shP, rhP = ddP("target"), ddP("sham"), ddP("randheads")
            for lab, x, y in (("E_P (target-sham on P)", tgP, shP), ("E_P^rand (target-randheads on P)", tgP, rhP)):
                if x and y:
                    diff = {c: x[c] - y[c] for c in x if c in y}
                    contrasts[lab] = clustered_summary(diff, cl)
                    md.append(f"- {s} {lab}: {ci_str(contrasts[lab])} ({contrasts[lab]['n_cases']} cases)")
            selv[s] = contrasts
        md.append("")
        res["causal"][name] = {"arms": rows, "clean": {"summary": sc, "cases": clean}, "selectivity": selv}
    # ---------------- L per pair
    for pr in args.pair:
        a, b = pr.split(":")
        if a not in htab or b not in htab:
            continue
        (arms_a, ta), (arms_b, tb) = htab[a], htab[b]
        sets = sorted({x[1] for x in arms_a if x[1]} & {x[1] for x in arms_b if x[1]})
        out = {}
        md += [f"## L — {a} vs {b}: L = (G_clean − G_target) − (G_clean − G_control) = G_control − G_target, G = D_{a} − D_{b}", "",
               "| set | contrast (target / control) | L mean [95% CI, clustered] | n cases | supported (CI > 0) |", "|---|---|---|---|---|"]
        for s in sets:
            def D_of(tabs, arms, kind):
                ks = [x[0] for x in arms if x[1] == s and x[2] == kind] if kind != "clean" else ["clean"]
                per = {}
                for c in cl:
                    vals = [tabs[k][c]["D"] for k in ks if k in tabs and c in tabs[k] and not nan(tabs[k][c]["D"])]
                    if vals:
                        per[c] = float(np.mean(vals))
                return per
            def P_of(tabs, arms, kind):
                ks = [x[0] for x in arms if x[1] == s and x[2] == kind] if kind != "clean" else ["clean"]
                per = {}
                for c in cl:
                    vals = [tabs[k][c]["paired_success"] for k in ks if k in tabs and c in tabs[k] and not nan(tabs[k][c]["paired_success"])]
                    if vals:
                        per[c] = float(np.mean(vals))
                return per
            for stat, of in (("D", D_of), ("P", P_of)):
                for lab, tk, ck in (("target / sham (primary)", "target", "sham"), ("target / randheads", "target", "randheads"), ("necessity / randsets", "necessity", "randsets")):
                    Da, Db = {k: of(ta, arms_a, k) for k in ("clean", tk, ck)}, {k: of(tb, arms_b, k) for k in ("clean", tk, ck)}
                    L = {}
                    for c in cl:
                        if all(c in Da[k] and c in Db[k] for k in ("clean", tk, ck)):
                            G = {k: Da[k][c] - Db[k][c] for k in ("clean", tk, ck)}
                            L[c] = (G["clean"] - G[tk]) - (G["clean"] - G[ck])
                    if not L:
                        continue
                    cs = clustered_summary(L, cl)
                    key = f"{s}:{lab}" if stat == "D" else f"{s}:{lab}:P"
                    out[key] = {"L": cs, "cases": L, "supported": bool(cs["ci"][0] > 0), "stat": stat}
                    md.append(f"| {s} | {lab}{'' if stat == 'D' else ' — on P (L_P)'} | {ci_str(cs)} | {cs['n_cases']} | {'yes' if cs['ci'][0] > 0 else 'no'} |")
        md.append("")
        res["L"][pr] = out
    text = "\n".join(md)
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    if args.md:
        Path(args.md).write_text(text)
    print(f"wrote {args.out}" + (f" and {args.md}" if args.md else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
