#!/usr/bin/env python3
"""Shared pieces of the DT-003 A1 evidence-flip instrument (ef_build_cases / ef_generate / ef_score /
ef_intervene_generate / read_ef): the condition names and their expected directions, the sampling key, the case
records and the approval ledger, the per-answer score v, the per-case reads (D, s, rates, paired success, stability),
the note-clustered tests and the sample-size rule -- memo A1 §1.2–§1.4 (paper repo reviews/results/A1-evidence-flip.md),
PLAN/DT-003-TRANSFER-TESTS.md §1.2. Prints and returns counts, ids and numbers only; never note text.
"""
from __future__ import annotations

import csv, json, math, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))                  # scripts/: pilot_teacher_mimic, read_key_intervene
sys.path.insert(0, str(HERE.parents[2] / "src"))
from pilot_teacher_mimic import parse_answer, prf          # noqa: E402
from read_key_intervene import boot, sign_p                 # noqa: E402
from mistill.metrics import paired_bootstrap, wilcoxon_p    # noqa: E402

CONDS = ("original", "flipped", "irrelevant", "order")
EXPECTED = {"original": "A", "flipped": "B", "irrelevant": "A", "order": "A", "control": "A"}      # fixed before any model runs; `control` = DT-004's meaning-preserving edit
STABILITY_CONDS = ("irrelevant", "order", "control")                                              # conditions whose agreement with the original is a stability read


def cluster_key(case):
    """The clustering unit of a case: the patient (clinical sets) or the split group (DT-004 QA pair sets)."""
    return case.get("patient") or case.get("group_id") or case["case_id"]
CATEGORIES = ("A_only", "B_only", "both", "neither", "invalid_cap", "invalid_unclosed", "invalid_noanswer")
LEDGER_COLUMNS = ("case_id", "A", "B", "decision", "reason_code", "date")           # ids and decisions only


def patient(ex):
    """The patient unit: the characterization set's `_full` / `_nodx` variants of one note are one patient."""
    return re.sub(r"_(full|nodx)$", "", ex)


def case_id(ex, A, B):
    return f"{ex}__{A}__{B}"


def sample_seed(seed_base, case_index, k):
    """The paired sampling key (case, sample index): identical in every condition and every intervention arm;
    the case index is its position in the (identical) condition manifests."""
    return int(seed_base) + 1000 * int(case_index) + int(k)


def set_dir(data_root, prefix, cond):
    return Path(data_root) / f"{prefix}_{cond}"


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def read_ledger(path):
    with open(path, newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def load_cases(path, ledger=None, accepted_only=False):
    """cases.jsonl rows, optionally restricted to the ledger's accepted cases (decision == 'accept')."""
    cases = load_jsonl(path)
    if ledger:
        led = read_ledger(ledger)
        if accepted_only:
            cases = [c for c in cases if led.get(c["case_id"], {}).get("decision", "").strip().lower() == "accept"]
    return cases


def gen_path(arm_dir, cond, case, k):
    return Path(arm_dir) / cond / "generations" / f"{case}__s{k}.txt"


def read_meta(arm_dir, cond):
    """{(case, sample): row} of a condition's gen_meta.jsonl (the last row for a key wins, as tr009_pack reads it)."""
    f = Path(arm_dir) / cond / "gen_meta.jsonl"
    out = {}
    if f.exists():
        for r in load_jsonl(f):
            out[(r["example_id"], int(r["sample"]))] = r
    return out


# ------------------------------------------------------------------ one answer
def classify(text, A, B, valid, n_gen=None, finish=None, cap=16384, task=None, A_aliases=(), B_aliases=()):
    """(category, v, pred, prf) for one generation. Invalid = cap hit (finish == 'length' or n_gen >= cap) or an
    unclosed / absent answer (parse_answer's rule, the eval's); v = +1 A present & B absent, -1 B present & A absent,
    0 otherwise. The text is parsed in its normalized form ('<think>\\n' + text when the opener is missing), as
    tr009_pack does, so an unclosed reasoning block is invalid exactly as for TR-008."""
    hit = (finish == "length") or (n_gen is not None and cap and int(n_gen) >= int(cap))
    if hit:
        return "invalid_cap", 0, [], None
    t = text if text.lstrip().startswith("<think>") else "<think>\n" + text
    if task is not None and task.spec.name != "icd":                 # DT-004: the task's parser and alias A / B rule; the ICD path below is unchanged
        pred, ok = task.parse_answer(t, valid, truncated=False)
        if not ok:
            return ("invalid_unclosed" if "</think>" not in t else "invalid_noanswer"), 0, "", None
        cat = task.classify_ab(pred, [A] + list(A_aliases), [B] + list(B_aliases))
        return cat, (1 if cat == "A_only" else -1 if cat == "B_only" else 0), pred, None
    pred, ok = parse_answer(t, set(valid))
    if not ok:
        return ("invalid_unclosed" if "</think>" not in t else "invalid_noanswer"), 0, [], None
    a, b = A in pred, B in pred
    cat = "A_only" if a and not b else "B_only" if b and not a else "both" if a and b else "neither"
    return cat, (1 if cat == "A_only" else -1 if cat == "B_only" else 0), pred, None


def score_arm(arm_dir, cases, valid, conds=CONDS, n_samples=None, cap=16384, task=None):
    """Per case and condition: the per-sample categories, v, and the answer's P/R/F1 against the case's gold list.
    Missing generations are recorded as absent (not scored, not invalid). Returns {case_id: {cond: {...}}}."""
    arm_dir = Path(arm_dir)
    qa = task is not None and task.spec.name != "icd"
    out = {}
    for c in cases:
        cid, A, B, gold = c["case_id"], c["A"], c["B"], c.get("gold", [])
        if qa:
            gold = {"answer": A, "aliases": list(c.get("A_aliases", []))}
        out[cid] = {}
        for cond in conds:
            meta = read_meta(arm_dir, cond)
            ks = sorted({k for (e, k) in meta if e == cid}) if n_samples is None else list(range(n_samples))
            rows = {"sample": [], "cat": [], "v": [], "f1": [], "n_pred": [], "n_gen": [], "finish": [], "absent": 0}
            for k in ks:
                p = gen_path(arm_dir, cond, cid, k)
                if not p.exists():
                    rows["absent"] += 1; continue
                m = meta.get((cid, k), {})
                cat, v, pred, _ = classify(p.read_text(), A, B, valid, m.get("n_gen_tokens"), m.get("finish"), cap,
                                           task=task, A_aliases=c.get("A_aliases", ()), B_aliases=c.get("B_aliases", ()))
                if qa:
                    f = task.score_example(pred, gold) if (pred and not cat.startswith("invalid")) else None
                else:
                    f = prf(pred, gold) if pred is not None else None
                rows["sample"].append(k); rows["cat"].append(cat); rows["v"].append(v)
                rows["f1"].append(float(f["f1"]) if isinstance(f, dict) and "f1" in f else float("nan"))
                rows["n_pred"].append(len(pred) if isinstance(pred, list) else int(bool(pred))); rows["n_gen"].append(m.get("n_gen_tokens")); rows["finish"].append(m.get("finish"))
            out[cid][cond] = rows
    return out


def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def case_stats(per_cond):
    """The pre-registered per-case reads from score_arm's rows for one case.
    D = [mean v(original) - mean v(flipped)] / 2; follow(cond) = share of samples in the expected direction;
    s = [follow(original) + follow(flipped)] / 2; rates of both / neither / invalid per condition; paired success over
    the sampling pairs (same sample index): v(original)=+1 and v(flipped)=-1; stability = agreement of v with the
    original's v at the same sample index (irrelevant, order) and the mean-v shift."""
    o, f = per_cond.get("original", {}), per_cond.get("flipped", {})
    vo, vf = o.get("v", []), f.get("v", [])
    st = {"n_original": len(vo), "n_flipped": len(vf), "mean_v_original": _mean(vo), "mean_v_flipped": _mean(vf)}
    st["D"] = (st["mean_v_original"] - st["mean_v_flipped"]) / 2 if vo and vf else float("nan")
    st["follow_original"] = _mean([v == 1 for v in vo]); st["follow_flipped"] = _mean([v == -1 for v in vf])
    st["s"] = (st["follow_original"] + st["follow_flipped"]) / 2 if vo and vf else float("nan")
    for cond, rows in per_cond.items():
        cats = rows.get("cat", [])
        n = len(cats)
        st[f"rate_both_{cond}"] = _mean([c == "both" for c in cats])
        st[f"rate_neither_{cond}"] = _mean([c == "neither" for c in cats])
        st[f"rate_invalid_{cond}"] = _mean([c.startswith("invalid") for c in cats])
        st[f"f1_{cond}"] = _mean([x for x in rows.get("f1", []) if not math.isnan(x)])
        st[f"mean_v_{cond}"] = _mean(rows.get("v", []))
        st[f"n_{cond}"] = n
    so, sf = dict(zip(o.get("sample", []), vo)), dict(zip(f.get("sample", []), vf))
    pairs = [k for k in so if k in sf]
    st["paired_success"] = _mean([so[k] == 1 and sf[k] == -1 for k in pairs]); st["n_pairs"] = len(pairs)
    for cond in STABILITY_CONDS:
        r = per_cond.get(cond, {})
        sc = dict(zip(r.get("sample", []), r.get("v", [])))
        ks = [k for k in so if k in sc]
        st[f"agree_{cond}"] = _mean([so[k] == sc[k] for k in ks])
        st[f"shift_{cond}"] = (_mean(list(sc.values())) - st["mean_v_original"]) if sc and vo else float("nan")
        st[f"expected_rate_{cond}"] = _mean([v == 1 for v in sc.values()])
    return st


def arm_table(scored, cases):
    """{case_id: case_stats} for one arm, in case order."""
    return {c["case_id"]: case_stats(scored[c["case_id"]]) for c in cases if c["case_id"] in scored}


# ------------------------------------------------------------------ clustered statistics
def cluster_means(values_by_case, cluster_of):
    per = {}
    for cid, v in values_by_case.items():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        per.setdefault(cluster_of[cid], []).append(float(v))
    return np.array([np.mean(x) for x in per.values()]), len(per)


def clustered_summary(values_by_case, cluster_of, n_boot=10000, seed=0):
    """Case = unit, clustered by patient: the mean of per-cluster means with a bootstrap 95% interval over clusters,
    the median, the counts above / below 0, the sign test and Wilcoxon (mistill.metrics.wilcoxon_p) on cluster means."""
    v, n_cl = cluster_means(values_by_case, cluster_of)
    if len(v) == 0:
        return {"n_cases": 0, "n_clusters": 0, "mean": float("nan"), "median": float("nan"), "ci": [float("nan")] * 2,
                "higher": 0, "lower": 0, "sign_p": float("nan"), "wilcoxon_p": float("nan")}
    lo, hi = boot(v, n=n_boot, seed=seed)
    k, n = int((v > 0).sum()), int((v != 0).sum())
    pb = paired_bootstrap(np.zeros_like(v), v, n_boot=min(n_boot, 2000), seed=seed)
    return {"n_cases": sum(1 for x in values_by_case.values() if not (x is None or (isinstance(x, float) and math.isnan(x)))),
            "n_clusters": int(n_cl), "mean": float(v.mean()), "median": float(np.median(v)), "ci": [lo, hi],
            "ci_instance_boot": [pb["ci_lo"], pb["ci_hi"]], "higher": k, "lower": int((v < 0).sum()),
            "sign_p": sign_p(k, n), "wilcoxon_p": wilcoxon_p(np.zeros_like(v), v)}


def sample_size(sigma, delta, alpha=0.05, power=0.8):
    """Cases needed for a paired difference with SD `sigma` to detect `delta` at two-sided `alpha` with `power`
    (normal approximation, n = ((z_{1-a/2} + z_{power}) sigma / delta)^2, rounded up)."""
    try:
        from scipy.stats import norm
        za, zb = float(norm.ppf(1 - alpha / 2)), float(norm.ppf(power))
    except Exception:
        za, zb = 1.959964, 0.841621
    if not delta or sigma != sigma:
        return None
    return int(math.ceil(((za + zb) * float(sigma) / float(delta)) ** 2))


def detectable_delta(sigma, n, alpha=0.05, power=0.8):
    try:
        from scipy.stats import norm
        za, zb = float(norm.ppf(1 - alpha / 2)), float(norm.ppf(power))
    except Exception:
        za, zb = 1.959964, 0.841621
    return float((za + zb) * float(sigma) / math.sqrt(n)) if n else float("nan")


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)
