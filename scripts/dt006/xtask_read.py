#!/usr/bin/env python3
"""DT-006 §6c -- the general reader of the own-heads recovery CAUSAL jsons (screen_causal_read.py) over any set of arms and groups
(PLAN/DT-006-CODIESP.md §6c, pre-registered 2026-10-31 before any output; written before any §6c output existed). Counts and rates only.

Per arm: <root>/<arm>/<causal-file> -> {input: rec_global@k} (per input the mean over its evaluable events), its median and mean.
Per group (a json file; see scripts/dt006/groups/):
  paired   a[i] vs b[i] are seed-matched pairs: the §6 statistic (codiesp_transfer_read.mean_contrast) -- per input the seed-averaged
           difference on the common support of every pair, the mean with the input-resampling percentile bootstrap (10,000, seed 0),
           the median, the exact two-sided sign test, Wilcoxon; pairs whose arm is missing are dropped (reported).
  unpaired per input the mean over the arms of set a minus the mean over set b, on the inputs evaluable in EVERY arm used; the same
           bootstrap / median / sign test / Wilcoxon over inputs (the SmolLM3 axis: 3 MISTILL seeds vs one or two CoT-KD runs).
detected = the interval above 0 (the §6c rule); the --rule text is echoed into the outputs. A group with no complete pair / an empty
side is reported, not computed; arms absent from the root are listed under `missing`.

  python scripts/dt006/xtask_read.py --root $A/DT-006/xtask/musique --causal-file CAUSAL-assess_P2.json --k 40 \
      --groups scripts/dt006/groups/qwen_bf16.json --out $A/DT-006/codiesp/XTASK_musique --rule "§6c item 2 (musique)"
  python scripts/dt006/xtask_read.py --root $A/DT-006/codiesp/transfer --causal-file CAUSAL-b1_P2C.json --k 40 \
      --groups scripts/dt006/groups/smol.json --out $A/DT-006/codiesp/XTASK_smol_b1 --rule "§6c item 1 (SmolLM3, b1)"
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src")); sys.path.insert(0, str(HERE.parent))
from mistill.metrics import wilcoxon_p                                         # noqa: E402
from codiesp_transfer_read import boot_idx, mean_contrast, sign_test           # noqa: E402  (the §6 statistic, its bootstrap draw and sign test)


def load_arm(root, arm, causal_file, k):
    f = Path(root) / arm / causal_file
    if not f.exists():
        return None
    c = json.loads(f.read_text())
    return {p["input"]: float(p[f"rec_global@{k}"]) for p in c["per_input"] if p.get(f"rec_global@{k}") is not None}


def load_groups(path):
    g = json.loads(Path(path).read_text())
    if isinstance(g, list):
        return g, []
    return g["groups"], list(g.get("reference", []))


def paired_contrast(a_arms, b_arms, mech):
    pairs = [(x, y) for x, y in zip(a_arms, b_arms) if x in mech and y in mech]
    dropped = [(x, y) for x, y in zip(a_arms, b_arms) if x not in mech or y not in mech]
    if not pairs:
        return {"n_inputs": 0, "paired": True, "pairs": [], "dropped_pairs": dropped, "note": "no complete seed pair"}
    A = {i: mech[x] for i, (x, _) in enumerate(pairs)}; B = {i: mech[y] for i, (_, y) in enumerate(pairs)}
    r = mean_contrast(A, B)
    r.update({"paired": True, "pairs": pairs, "dropped_pairs": dropped})
    if r.get("n_inputs"):
        r["per_seed_pair_median"] = {f"{x} - {y}": r["per_seed_pair_median"][i] for i, (x, y) in enumerate(pairs)}
    return r


def unpaired_contrast(a_arms, b_arms, mech):
    a_use = [x for x in a_arms if x in mech]; b_use = [y for y in b_arms if y in mech]
    missing = [x for x in a_arms + b_arms if x not in mech]
    if not a_use or not b_use:
        return {"n_inputs": 0, "paired": False, "a": a_use, "b": b_use, "missing": missing, "note": "an empty side"}
    ids = sorted(set.intersection(*[set(mech[x]) for x in a_use + b_use]))
    if not ids:
        return {"n_inputs": 0, "paired": False, "a": a_use, "b": b_use, "missing": missing, "note": "no common input"}
    ma = np.array([[mech[x][i] for i in ids] for x in a_use]).mean(0); mb = np.array([[mech[y][i] for i in ids] for y in b_use]).mean(0)
    d = ma - mb; idx = boot_idx(len(ids)); boots = d[idx].mean(1)
    return {"n_inputs": len(ids), "paired": False, "a": a_use, "b": b_use, "missing": missing, "mean": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "median": float(np.median(d)),
            "set_means_on_support": {"a": float(ma.mean()), "b": float(mb.mean())},
            "per_arm_median_on_support": {x: float(np.median([mech[x][i] for i in ids])) for x in a_use + b_use},
            "sign": sign_test(list(d)), "wilcoxon_p": wilcoxon_p(np.zeros(len(d)), d)}


def read(root, causal_file, k, groups, reference=(), rule=""):
    arms = []
    for g in groups:
        arms += [x for x in g["a"] + g["b"] if x not in arms]
    arms += [x for x in reference if x not in arms]
    mech, res = {}, {"rule": rule, "root": str(root), "causal_file": causal_file, "k": k, "arms": {}, "reference": list(reference), "contrasts": {}, "missing": []}
    for arm in arms:
        v = load_arm(root, arm, causal_file, k)
        if v is None:
            res["missing"].append(arm); continue
        mech[arm] = v
        res["arms"][arm] = {"n_inputs": len(v), "median": float(np.median(list(v.values()))) if v else None, "mean": float(np.mean(list(v.values()))) if v else None}
    for g in groups:
        c = paired_contrast(g["a"], g["b"], mech) if g.get("paired", True) else unpaired_contrast(g["a"], g["b"], mech)
        c["detected"] = bool(c.get("ci95") and c["ci95"][0] > 0) if c.get("n_inputs") else None
        if g.get("primary"):
            c["primary"] = True
        res["contrasts"][g["name"]] = c
    return res


def render(res):
    md = [f"# Own-heads recovery at k = {res['k']} -- {res['causal_file']} under {res['root']}\n",
          f"rule: {res['rule'] or '(none given)'}; statistic: per input the mean over evaluable events; contrasts with the input-resampling bootstrap (10,000, seed 0); detected = interval above 0\n",
          "| arm | n inputs | median | mean |", "|---|---|---|---|"]
    for arm, v in res["arms"].items():
        md.append(f"| {arm}{' (reference)' if arm in res['reference'] else ''} | {v['n_inputs']} | {v['median']:.3f} | {v['mean']:.3f} |" if v["median"] is not None else f"| {arm} | 0 | — | — |")
    md += ["", "| contrast | design | n inputs | mean [95 %] | median | above / below | sign p | Wilcoxon p | detected |", "|---|---|---|---|---|---|---|---|---|"]
    for name, c in res["contrasts"].items():
        tag = "paired" if c.get("paired") else "unpaired"
        if not c.get("n_inputs"):
            md.append(f"| {name}{' (PRIMARY)' if c.get('primary') else ''} | {tag} | — | {c.get('note', 'n/a')} | | | | | — |"); continue
        design = f"{tag}, {len(c['pairs'])} seed pairs" if c.get("paired") else f"{tag}, {len(c['a'])} vs {len(c['b'])} arms"
        md.append(f"| {name}{' (PRIMARY)' if c.get('primary') else ''} | {design} | {c['n_inputs']} | {c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['median']:+.3f} | "
                  f"{c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} | {c['wilcoxon_p']:.3g} | {'YES' if c['detected'] else 'no'} |")
    notes = [f"{n}: dropped pairs {c['dropped_pairs']}" for n, c in res["contrasts"].items() if c.get("dropped_pairs")]
    notes += [f"{n}: missing arms {c['missing']}" for n, c in res["contrasts"].items() if c.get("missing")]
    if notes:
        md.append("\n" + "; ".join(notes))
    if res["missing"]:
        md.append(f"\nmissing arms (no {res['causal_file']}): {res['missing']}")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the directory holding <arm>/ dirs"); ap.add_argument("--causal-file", default="CAUSAL-assess_P2.json")
    ap.add_argument("--k", type=int, default=40); ap.add_argument("--groups", required=True, help="json: [{name, a, b, paired}] or {groups: [...], reference: [...]}")
    ap.add_argument("--out", required=True, help="writes <out>.json and <out>.md"); ap.add_argument("--rule", default="", help="the plan text the read answers (echoed)")
    a = ap.parse_args(argv)
    groups, reference = load_groups(a.groups)
    res = read(a.root, a.causal_file, a.k, groups, reference, a.rule)
    md = render(res)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text(md); print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
