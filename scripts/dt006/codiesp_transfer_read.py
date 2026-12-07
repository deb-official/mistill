#!/usr/bin/env python3
"""DT-006 step 2b -- THE read of the zero-shot transfer evaluation of the locked clinical checkpoints on CodiEsp-D (PLAN/DT-006-CODIESP.md
§6, pre-registered 2026-10-30 before any output; written before any transfer output was read). Counts and rates only; no case text.

Task readout (the `conf` batch, 100 fresh inputs): per arm the pooled micro-F1 of the final answer (an invalid answer = an empty
prediction, as screen_native.py scores the gate), with a 95 % input-resampling percentile bootstrap (10,000, seed 0); the validity rate,
the token-cap rate and the mean number of predicted codes. Contrasts (seed-paired; the three locked groups): bf16 MISTILL − bf16 CoT-KD
(PRIMARY), MISTILL − RandHeads (λ 0.3 pool 0, the matched-selection control), fp32 MISTILL λ 0.01 − fp32 CoT-KD (secondary). Statistic =
the mean over the seed pairs of the pooled micro-F1 difference; the bootstrap resamples INPUTS carrying every arm (the interval); per
input the seed-averaged difference of the input's own F1 -> median, inputs above / below, the exact two-sided sign test and the
Wilcoxon signed-rank (supporting). An arm with validity < 0.5 is excluded from every contrast (stated in the plan).

Mechanism readout (--mech): per arm its own-heads P2C recovery at k = 40 on b1 (CAUSAL-b1_P2C.json, screen_causal_read.py; per input the
mean over its evaluable events), the same contrasts on the inputs evaluable in both arms of every seed pair; k = 8 beside it.

Decision rule (the plan's §6): task DETECTED = the primary's interval above 0; MEANINGFUL = its point estimate ≥ +0.03; ATTRIBUTABLE to
the ranked heads = detected AND MISTILL − RandHeads interval above 0 AND the mechanism primary (bf16 MISTILL − CoT-KD own-heads P2C
recovery at k = 40) interval above 0. Significance alone decides nothing else; everything is reported.

  python scripts/dt006/codiesp_transfer_read.py --data $D/data/codiesp/screen/conf --root $A/DT-006/codiesp/transfer \
      --native-conf $A/DT-005/codiesp/NATIVE_conf.json --out $A/DT-006/codiesp/TRANSFER_RESULT [--mech]
"""
import argparse, json, sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src")); sys.path.insert(0, str(HERE.parents[1] / "dt005"))
from mistill.metrics import wilcoxon_p            # noqa: E402
from screen_native import counts, micro           # noqa: E402  (the gate's own scoring: fold, set counts, pooled micro-F1)

SEEDS = (0, 1, 2)
GROUPS = {"bf16_mistill_minus_cotkd": ("Qwen3-4B__mech__s{}", "Qwen3-4B__vanilla_bf16__s{}"),
          "mistill_minus_randheads": ("Qwen3-4B__mech__s{}", "Qwen3-4B__mech_randheads_pool0_l0.3__s{}"),
          "fp32_mistill_minus_cotkd": ("Qwen3-4B__mech_fp32_l0.01__s{}", "Qwen3-4B__vanilla__s{}")}
DESCRIPTIVE = ("base-Qwen3-4B",)
PRIMARY, RAND = "bf16_mistill_minus_cotkd", "mistill_minus_randheads"
N_BOOT, SEED, MIN_VALID, MEANINGFUL = 10000, 0, 0.5, 0.03


def f1(c):
    tp, npred, ngold = c
    p = tp / npred if npred else 0.0; r = tp / ngold if ngold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def sign_test(d):
    pos, neg = int(sum(x > 0 for x in d)), int(sum(x < 0 for x in d)); n = pos + neg
    p = float("nan") if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(max(pos, neg), n + 1)) / 2 ** n)
    return {"pos": pos, "neg": neg, "zero": int(len(d) - n), "p_two_sided": p}


def arm_task(root, arm, man, tag="conf"):
    """Per input (tp, n_pred, n_gold) from GEN-<tag>/examples/<ex>/record.json; None when the arm is incomplete."""
    per, valid, cap, npred = {}, 0, 0, []
    for m in man:
        f = Path(root) / arm / f"GEN-{tag}" / "examples" / m["example_id"] / "record.json"
        if not f.exists():
            return None
        r = json.loads(f.read_text()); gold = m["gold"]["codes"] if isinstance(m["gold"], dict) else m["gold"]
        pred = r["pred"] if r.get("answer_valid") else []
        per[m["example_id"]] = counts(pred, gold); valid += int(bool(r.get("answer_valid"))); cap += int(bool(r.get("hit_token_cap")))
        npred.append(len(pred))
    n = len(man)
    return {"per_input": per, "valid_rate": valid / n, "cap_rate": cap / n, "mean_n_pred": float(np.mean(npred)), "n": n}


def arm_mech(root, arm, k, tag="b1"):
    f = Path(root) / arm / f"CAUSAL-{tag}_P2C.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text())
    return {p["input"]: p[f"rec_global@{k}"] for p in c["per_input"] if p.get(f"rec_global@{k}") is not None}


def boot_idx(n):
    rng = np.random.default_rng(SEED); return rng.integers(0, n, (N_BOOT, n))


def pooled_contrast(a_by_seed, b_by_seed, ids, idx):
    """a_by_seed / b_by_seed: {seed: {input: (tp, npred, ngold)}}. Seed-averaged pooled micro-F1 difference with the input bootstrap;
    per-input seed-averaged F1 differences for the sign test."""
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    A = {s: np.array([a_by_seed[s][i] for i in ids], float) for s in seeds}; B = {s: np.array([b_by_seed[s][i] for i in ids], float) for s in seeds}
    stat = lambda sel: float(np.mean([micro(A[s][sel]) - micro(B[s][sel]) for s in seeds]))
    point = stat(np.arange(len(ids))); boots = np.array([stat(b) for b in idx])
    per_seed = {s: micro(A[s]) - micro(B[s]) for s in seeds}
    d = [float(np.mean([f1(a_by_seed[s][i]) - f1(b_by_seed[s][i]) for s in seeds])) for i in ids]
    return {"n_inputs": len(ids), "seeds": seeds, "point": point, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "per_seed_pair": per_seed, "per_input_f1_diff": {"median": float(np.median(d)), "sign": sign_test(d),
                                                             "wilcoxon_p": wilcoxon_p(np.zeros(len(d)), np.array(d))}}


def mean_contrast(a_by_seed, b_by_seed):
    """Mechanism recovery: per input the seed-averaged difference on the common support; mean with the input bootstrap, median, sign test."""
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    ids = sorted(set.intersection(*[set(a_by_seed[s]) for s in seeds], *[set(b_by_seed[s]) for s in seeds]))
    if not ids:
        return {"n_inputs": 0}
    d = np.array([np.mean([a_by_seed[s][i] - b_by_seed[s][i] for s in seeds]) for i in ids]); idx = boot_idx(len(ids))
    boots = d[idx].mean(1)
    return {"n_inputs": len(ids), "seeds": seeds, "mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "median": float(np.median(d)), "per_seed_pair_median": {s: float(np.median([a_by_seed[s][i] - b_by_seed[s][i] for i in ids])) for s in seeds},
            "sign": sign_test(list(d)), "wilcoxon_p": wilcoxon_p(np.zeros(len(d)), d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--root", required=True); ap.add_argument("--native-conf", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--mech", action="store_true"); ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--gen-tag", default="conf", help="§6b: the task batch (GEN-<tag>; --data must be that batch)"); ap.add_argument("--causal-tag", default="b1", help="§6b: the knock-in batch (CAUSAL-<tag>_P2C.json)")
    a = ap.parse_args()
    man = [json.loads(l) for l in (Path(a.data) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    ids = [m["example_id"] for m in man]; idx = boot_idx(len(ids))
    nat = json.loads(Path(a.native_conf).read_text())
    arms = sorted({p.format(s) for pair in GROUPS.values() for p in pair for s in SEEDS} | set(DESCRIPTIVE))
    res = {"rule": "PLAN/DT-006-CODIESP.md §6 (pre-registered 2026-10-30) / §6b", "gen_tag": a.gen_tag, "causal_tag": a.causal_tag, "k": a.k, "n_inputs": len(ids), "reference_microF1": nat["reference_microF1"],
           "teacher_microF1": nat["teacher_microF1"], "arms": {}, "contrasts": {}, "excluded": [], "missing": []}
    task = {}
    for arm in arms:
        t = arm_task(a.root, arm, man, a.gen_tag)
        if t is None:
            res["missing"].append(arm); continue
        per = t["per_input"]; rows = np.array([per[i] for i in ids], float)
        boots = np.array([micro(rows[b]) for b in idx])
        res["arms"][arm] = {"microF1": [micro(rows), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                            "valid_rate": t["valid_rate"], "cap_rate": t["cap_rate"], "mean_n_pred": t["mean_n_pred"]}
        if t["valid_rate"] < MIN_VALID:
            res["excluded"].append(arm)
        else:
            task[arm] = per
    for g, (pa, pb) in GROUPS.items():
        A = {s: task[pa.format(s)] for s in SEEDS if pa.format(s) in task}; B = {s: task[pb.format(s)] for s in SEEDS if pb.format(s) in task}
        seeds = sorted(set(A) & set(B))
        res["contrasts"][g] = pooled_contrast(A, B, ids, idx) if seeds else {"n_inputs": 0, "note": "no complete seed pair"}
    if a.mech:
        res["mech"] = {"k": a.k, "arms": {}, "contrasts": {}}
        mech = {}
        for arm in arms:
            v = arm_mech(a.root, arm, a.k, a.causal_tag)
            if v is None:
                continue
            mech[arm] = v; res["mech"]["arms"][arm] = {"n_inputs": len(v), "median": float(np.median(list(v.values()))) if v else None}
        for g, (pa, pb) in GROUPS.items():
            A = {s: mech[pa.format(s)] for s in SEEDS if pa.format(s) in mech}; B = {s: mech[pb.format(s)] for s in SEEDS if pb.format(s) in mech}
            if set(A) & set(B):
                res["mech"]["contrasts"][g] = mean_contrast(A, B)
    p = res["contrasts"].get(PRIMARY, {}); r = res["contrasts"].get(RAND, {})
    dec = {"primary_point": p.get("point"), "primary_ci95": p.get("ci95"), "detected": bool(p.get("ci95") and p["ci95"][0] > 0),
           "meaningful": bool(p.get("point") is not None and p["point"] >= MEANINGFUL), "vs_random_point": r.get("point"), "vs_random_ci95": r.get("ci95"),
           "vs_random_detected": bool(r.get("ci95") and r["ci95"][0] > 0)}
    mp = res.get("mech", {}).get("contrasts", {}).get(PRIMARY, {})
    dec["mech_primary_mean"] = mp.get("mean"); dec["mech_primary_ci95"] = mp.get("ci95"); dec["mech_detected"] = bool(mp.get("ci95") and mp["ci95"][0] > 0) if mp else None
    dec["attributable"] = bool(dec["detected"] and dec["vs_random_detected"] and dec["mech_detected"]) if mp else None
    res["decision"] = dec
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    md = [f"# CodiEsp-D zero-shot transfer of the locked clinical checkpoints — the frozen read (§6 / §6b; task batch {a.gen_tag}, n = {len(ids)}; knock-in batch {a.causal_tag}, k = {a.k})\n",
          f"Reference top-{nat['ret_val_n_best']} micro-F1 {f(nat['reference_microF1'])}; teacher Qwen3-14B {f(nat['teacher_microF1'])}.\n",
          "| arm | micro-F1 [95 %] | valid | cap | mean codes |", "|---|---|---|---|---|"]
    for arm, v in res["arms"].items():
        md.append(f"| {arm}{' (EXCLUDED: validity < 0.5)' if arm in res['excluded'] else ''} | {f(v['microF1'])} | {v['valid_rate']:.2f} | {v['cap_rate']:.2f} | {v['mean_n_pred']:.1f} |")
    md += ["", "| contrast (seed-paired) | seed pairs | Δ micro-F1 [95 %, inputs] | per pair | per-input median | above / below | sign p | Wilcoxon p |", "|---|---|---|---|---|---|---|---|"]
    for g, c in res["contrasts"].items():
        if not c.get("n_inputs"):
            md.append(f"| {g} | — | {c.get('note', 'n/a')} | | | | | |"); continue
        pi = c["per_input_f1_diff"]
        md.append(f"| {g} | {len(c['seeds'])} | {c['point']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {' / '.join(f'{v:+.3f}' for v in c['per_seed_pair'].values())} | "
                  f"{pi['median']:+.3f} | {pi['sign']['pos']} / {pi['sign']['neg']} | {pi['sign']['p_two_sided']:.3g} | {pi['wilcoxon_p']:.3g} |")
    if a.mech:
        md += ["", f"| own-heads P2C recovery at k = {a.k} on b1 | arms' medians | contrast mean [95 %] | median | above / below | sign p |", "|---|---|---|---|---|---|"]
        for g, c in res["mech"]["contrasts"].items():
            if c.get("n_inputs"):
                md.append(f"| {g} | {len(c['seeds'])} pairs, n {c['n_inputs']} | {c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['median']:+.3f} | {c['sign']['pos']} / {c['sign']['neg']} | {c['sign']['p_two_sided']:.3g} |")
        md.append("\narms' own-heads medians: " + ", ".join(f"{k} {v['median']:.3f}" for k, v in res["mech"]["arms"].items() if v["median"] is not None))
    md.append(f"\n**Decision under §6:** {json.dumps(dec)}" + (f"\n\nmissing arms: {res['missing']}" if res["missing"] else ""))
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
