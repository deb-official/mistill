"""Task metrics for the distillation evaluation (DT-000 §0.3), pre-registered.

External metrics from ICD coding and extreme multi-label classification, computed from a
predicted code list (set metrics) or a ranked code list (@k metrics) against the gold set:

    micro / macro F1          CAML lineage (Mullenbach et al. 2018; Edin et al. 2023)
    P@k, R@k                  standard XMC ranking metrics
    PSP@k, PSnDCG@k           propensity-scored (Jain et al. 2016): rare labels count more;
                              propensities from the training-split label frequencies with the
                              usual A = 0.55, B = 1.5 for a corpus of N training instances
    head / tail macro-F1      macro-F1 over labels split by training frequency

Every function takes plain Python lists so the same code scores the teacher, every student
arm, and the LAS simulator. Per-instance values are returned alongside the aggregate so the
paired bootstrap and the Wilcoxon test run on the same numbers the table reports.

Ranked predictions: a student emits a set, not a ranking. The @k metrics rank the emitted
codes in emission order (the trace's order of final-answer codes) and pad nothing -- P@k
with fewer than k predictions is computed over k, so it penalises short answers, which is
the standard convention.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

PS_A, PS_B = 0.55, 1.5


# ------------------------------------------------------------------ propensities
def propensities(train_label_lists, labels, A=PS_A, B=PS_B):
    """Jain et al. 2016: p_l = 1 / (1 + C e^{-A log(N_l + B)}), C = (log N - 1)(B + 1)^A."""
    N = len(train_label_lists)
    counts = Counter(c for row in train_label_lists for c in row)
    C = (math.log(N) - 1) * (B + 1) ** A
    return {l: 1.0 / (1.0 + C * math.exp(-A * math.log(counts.get(l, 0) + B))) for l in labels}


# ------------------------------------------------------------------ set metrics
def set_prf(pred, gold):
    p, g = set(pred), set(gold)
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, len(p), len(g), prec, rec, f1


def micro_f1(preds, golds):
    """Pooled over instances; also returns per-instance F1 (for paired tests)."""
    tp = np_ = ng = 0
    per = []
    for p, g in zip(preds, golds):
        t, a, b, _, _, f = set_prf(p, g)
        tp += t; np_ += a; ng += b; per.append(f)
    prec = tp / np_ if np_ else 0.0
    rec = tp / ng if ng else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"micro_p": prec, "micro_r": rec, "micro_f1": f1, "per_instance_f1": per}


def macro_f1(preds, golds, labels=None):
    """Mean F1 over labels that occur in gold or predictions (or over `labels` if given)."""
    tp, fp, fn = Counter(), Counter(), Counter()
    for p, g in zip(preds, golds):
        p, g = set(p), set(g)
        for c in p & g: tp[c] += 1
        for c in p - g: fp[c] += 1
        for c in g - p: fn[c] += 1
    ls = set(labels) if labels is not None else set(tp) | set(fp) | set(fn)
    f1s = {}
    for c in ls:
        pr = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        rc = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1s[c] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"macro_f1": float(np.mean(list(f1s.values()))) if f1s else 0.0, "per_label_f1": f1s, "n_labels": len(f1s)}


def head_tail_macro_f1(preds, golds, train_counts, tail_max=None):
    """Macro-F1 over gold-present labels split by training frequency; tail = labels with at
    most `tail_max` training instances (default: the median count among gold labels)."""
    present = sorted({c for g in golds for c in g})
    cnt = [train_counts.get(c, 0) for c in present]
    if tail_max is None:
        tail_max = float(np.median(cnt)) if cnt else 0
    tail = [c for c, n in zip(present, cnt) if n <= tail_max]
    head = [c for c, n in zip(present, cnt) if n > tail_max]
    return {"tail_max_count": tail_max, "n_tail": len(tail), "n_head": len(head),
            "tail_macro_f1": macro_f1(preds, golds, tail)["macro_f1"] if tail else float("nan"),
            "head_macro_f1": macro_f1(preds, golds, head)["macro_f1"] if head else float("nan")}


# ------------------------------------------------------------------ ranking metrics
def precision_at_k(ranked, gold, k):
    g = set(gold)
    return sum(1 for c in ranked[:k] if c in g) / k


def recall_at_k(ranked, gold, k):
    g = set(gold)
    return sum(1 for c in ranked[:k] if c in g) / len(g) if g else 0.0


def psp_at_k(ranked, gold, k, prop):
    """Propensity-scored precision@k, normalised by the best achievable value for this instance
    (the k gold labels with the smallest propensity), as in the XMC repository code."""
    g = set(gold)
    num = sum(1.0 / prop[c] for c in ranked[:k] if c in g)
    best = sorted(1.0 / prop[c] for c in g)[::-1][:k]
    den = sum(best) if best else 0.0
    return (num / k) / (sum(best) / k) if den else 0.0


def psndcg_at_k(ranked, gold, k, prop):
    g = set(gold)
    dcg = sum((1.0 / prop[c]) / math.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in g)
    best = sorted((1.0 / prop[c] for c in g), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 2) for i, v in enumerate(best))
    return dcg / idcg if idcg else 0.0


def ranking_report(rankeds, golds, prop, ks=(8, 15)):
    out = {}
    for k in ks:
        p = [precision_at_k(r, g, k) for r, g in zip(rankeds, golds)]
        r_ = [recall_at_k(r, g, k) for r, g in zip(rankeds, golds)]
        ps = [psp_at_k(r, g, k, prop) for r, g in zip(rankeds, golds)]
        nd = [psndcg_at_k(r, g, k, prop) for r, g in zip(rankeds, golds)]
        out[f"P@{k}"] = float(np.mean(p)); out[f"R@{k}"] = float(np.mean(r_))
        out[f"PSP@{k}"] = float(np.mean(ps)); out[f"PSnDCG@{k}"] = float(np.mean(nd))
        out[f"per_instance_P@{k}"] = p; out[f"per_instance_PSP@{k}"] = ps
    return out


# ------------------------------------------------------------------ paired statistics
def paired_bootstrap(a, b, n_boot=1000, seed=0):
    """Mean difference b - a with a percentile 95% CI over instances (paired resampling)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = b - a
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {"delta": float(d.mean()), "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5))}


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p-value on paired per-instance scores (normal
    approximation with tie handling; zeros dropped). scipy is used when available."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    d = d[d != 0]
    if len(d) < 6:
        return float("nan")
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue)
    except Exception:
        r = _rankdata(np.abs(d))
        w = min(r[d > 0].sum(), r[d < 0].sum())
        n = len(d)
        mu, sd = n * (n + 1) / 4, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (w - mu) / sd
        return float(2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2)))))


def _rankdata(x):
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    # average ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return ranks


# ------------------------------------------------------------------ MuSiQue answer metric (DT-004 B2; PLAN/DT-004-ADAPTER-SPEC.md §4)
# Ported from StonyBrookNLP/musique `metrics/answer.py` (CC BY 4.0; itself from AllenNLP's SQuAD tools): normalise (lower,
# strip ASCII punctuation, drop a / an / the, collapse whitespace), EM on the normalised strings, F1 as token overlap, each
# taken as the MAX over the accepted answers separately; the evaluator macro-averages and rounds only for display. Per-example
# values are kept unrounded here (selection and inference read them). tests/test_qa_metric_official.py compares this port
# with the vendored official functions on aliases, punctuation / articles, empty strings, quantities and unicode.
import re as _re
import string as _string

_QA_ARTICLES = _re.compile(r"\b(a|an|the)\b", _re.UNICODE)
_QA_PUNCT = set(_string.punctuation)


def qa_normalize(s):
    """Lower text and remove punctuation, articles and extra whitespace (the official rule, verbatim in effect)."""
    s = "".join(ch for ch in (s or "").lower() if ch not in _QA_PUNCT)
    return " ".join(_QA_ARTICLES.sub(" ", s).split())


def qa_em(pred, gold):
    return int(qa_normalize(gold) == qa_normalize(pred))


def qa_f1(pred, gold):
    g, p = qa_normalize(gold).split(), qa_normalize(pred).split()
    common = Counter(g) & Counter(p)
    n = sum(common.values())
    if not g or not p:
        return int(g == p)
    if n == 0:
        return 0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def qa_em_f1(pred, golds):
    """(em, f1) for one prediction against the accepted answers [answer] + aliases, each maximised separately."""
    golds = list(golds) if not isinstance(golds, str) else [golds]
    if not golds:
        raise ValueError("no accepted answers")
    return max(qa_em(pred, g) for g in golds), max(qa_f1(pred, g) for g in golds)
