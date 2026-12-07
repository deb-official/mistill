"""CS-004 Step 3: which heads matter on THIS note, with the search accounted for.

Everything Phase 1 reported through CS-003 is a global test -- `max z` over 1,588 heads,
Bonferroni-corrected, one number per note ("did anything align"). Distillation needs the
per-note SET. Thresholding 1,588 heads individually exposes two weaknesses a max statistic
tolerates: the null sd came from 20 draws and was read at p ~ 3e-5, and the stored score was
a mean over query positions that cannot tell a consistent head from one carried by three
positions (L27H17: 62% of its score from 3 of 24).

The unit of analysis is the MENTION, not the position: a mention's 3 positions share one
anchor vector and are adjacent tokens, so they are not independent -- the same mistake the
CS-002 null made. For head h and mention m,

    d_m = mean_{p in m}  w_p * ( cos(Delta_p, anchor_p) - mean_j cos(Delta_p, null_j,p) )

with w_p = s_block (= 1/n_eff, bounded 0-1) by default; `one` and `kurt` for the ablation
and the paper's definition. Then a one-sided paired t over mentions (continuous p) with an
exact Wilcoxon signed-rank as the distribution-free cross-check, and Benjamini-Hochberg at
q within each note over the ~1,588 heads: the largest set such that on average no more than
q of it is luck. Bonferroni controls the wrong error here -- a spurious head costs one
patching experiment, a missed head costs the mechanism.

Two anchors, crossed into a 2x2 per note:
    self     the description of the code being emitted   ("what the model is about to say")
    concept  max over the note's gold codes              ("something true of the patient")
The centroid (`coarse_*_oracle`) is not tested: CS-003 measured it at chance and 100/100
notes span more than one ICD chapter.

Modes beyond the per-note sets:
    --calibrate   promote one concept-null draw to play the observation, the leave-one-out
                  mean of the rest as its null, run the identical pipeline. FDR control
                  implies P(any discovery) <= q under a complete null; this is the pass/fail.
    --split-half  sets from even vs odd mentions, Jaccard, against a cross-note baseline --
                  is "per-note head importance" a stable object at all.
    --recurrence  top-K recurrence of the per-note statistic across notes, the rank test
                  that produced L27H17, re-read under the chosen weight.
    --heads       named heads: d_m on fresh-region vs sibling and gold vs wrong mentions.

No scipy, by convention: t and Wilcoxon tails are computed here.
"""
import argparse, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

EPS = 1e-12
WEIGHTS = ("s", "one", "kurt")
MENTION_SETS = ("all", "fresh", "sibling", "gold", "wrong")
ANCHORS = ("self", "concept")


# ----------------------------------------------------------------------------- statistics
def _betacf(a, b, x, iters=400):
    """Continued fraction for the incomplete beta (Numerical Recipes), vectorised."""
    a = np.asarray(a, float); b = np.asarray(b, float); x = np.asarray(x, float)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(x); d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < 1e-300, 1e-300, d); d = 1.0 / d; h = d.copy()
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = np.where(np.abs(d) < 1e-300, 1e-300, d); d = 1.0 / d
        c = 1.0 + aa / c; c = np.where(np.abs(c) < 1e-300, 1e-300, c)
        h = h * d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = np.where(np.abs(d) < 1e-300, 1e-300, d); d = 1.0 / d
        c = 1.0 + aa / c; c = np.where(np.abs(c) < 1e-300, 1e-300, c)
        delta = d * c; h = h * delta
        if np.all(np.abs(delta - 1.0) < 3e-14):
            break
    return h


def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b), vectorised over x."""
    a = float(a); b = float(b); x = np.clip(np.asarray(x, float), 0.0, 1.0)
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        front = np.exp(lbeta + a * np.log(x) + b * np.log1p(-x))
    use_direct = x < (a + 1.0) / (a + b + 2.0)
    out = np.empty_like(x)
    xd = np.where(use_direct, x, 0.5)
    out_d = front * _betacf(a, b, xd) / a
    xs = np.where(use_direct, 0.5, 1.0 - x)
    out_s = 1.0 - front * _betacf(b, a, xs) / b
    out = np.where(use_direct, out_d, out_s)
    out = np.where(x <= 0.0, 0.0, out); out = np.where(x >= 1.0, 1.0, out)
    return out


def t_sf(t, df):
    """One-sided P(T > t) for Student t with df degrees of freedom."""
    t = np.asarray(t, float)
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)          # P(T > |t|)
    return np.where(t >= 0, tail, 1.0 - tail)


_WILCOXON_TAIL = {}


def wilcoxon_tail(n):
    """P(W+ >= w) for w = 0..n(n+1)/2 under the signed-rank null, exact by DP."""
    if n not in _WILCOXON_TAIL:
        tot = n * (n + 1) // 2
        cnt = np.zeros(tot + 1); cnt[0] = 1.0
        for r in range(1, n + 1):
            cnt[r:] = cnt[r:] + cnt[:-r].copy() if r <= tot else cnt[r:]
        tail = np.cumsum(cnt[::-1])[::-1] / (2.0 ** n)
        _WILCOXON_TAIL[n] = tail
    return _WILCOXON_TAIL[n]


def paired_tests(Dm):
    """Dm: (H, M) mention-level differences. Returns t, p_t, p_wilcoxon (each (H,))."""
    H, M = Dm.shape
    mean = Dm.mean(1); sd = Dm.std(1, ddof=1) if M > 1 else np.full(H, np.inf)
    t = mean / (sd / math.sqrt(M) + EPS)
    p_t = t_sf(t, M - 1) if M > 1 else np.ones(H)
    ranks = np.argsort(np.argsort(np.abs(Dm), axis=1), axis=1) + 1
    wplus = (ranks * (Dm > 0)).sum(1).astype(int)
    p_w = wilcoxon_tail(M)[wplus]
    return t, p_t, p_w


def bh_reject(p, q):
    """Benjamini-Hochberg: boolean mask of rejected hypotheses at FDR q."""
    p = np.asarray(p, float); m = p.size
    order = np.argsort(p); ps = p[order]
    ok = ps <= q * np.arange(1, m + 1) / m
    rej = np.zeros(m, bool)
    if ok.any():
        k = np.max(np.nonzero(ok)[0])
        rej[order[: k + 1]] = True
    return rej


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def binom_ge(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


# ----------------------------------------------------------------------------- data
class Note:
    def __init__(self, d: Path, min_block_mass: float):
        self.name = d.name
        z = np.load(d / "per_position.npz")
        self.z = {k: z[k] for k in z.files}
        self.meta = json.loads((d / "meta.json").read_text())
        rows = [json.loads(l) for l in (d / "coarse.jsonl").read_text().splitlines()]
        bm = {(r["layer"], r["head"]): r["block_mass"] for r in rows}
        lh = self.z["layer_head"]
        self.labels = [f"L{l}H{h}" for l, h in lh]
        self.mask = np.array([bm.get((int(l), int(h)), 0.0) >= min_block_mass for l, h in lh])
        mo = self.z["mention_of"]
        self.mids = np.array(sorted(set(int(x) for x in mo if x >= 0)))
        self.m_gold = np.array([bool(self.z["is_gold_mention"][mo == i].any()) for i in self.mids])
        self.m_sib = np.array([bool(self.z["is_sibling_of_prior"][mo == i].any())
                               for i in self.mids])

    def weight(self, kind):
        if kind == "s":
            return self.z["s_block"]
        if kind == "kurt":
            return self.z["kurt_block"]
        return np.ones_like(self.z["s_block"])

    def mention_select(self, which):
        if which == "all":
            return np.ones(len(self.mids), bool)
        return {"fresh": ~self.m_sib, "sibling": self.m_sib,
                "gold": self.m_gold, "wrong": ~self.m_gold}[which]

    def diffs(self, anchor, weight, obs=None, null=None):
        """(H, M) mention-level d_m for an anchor; obs/null override for calibration."""
        obs = self.z[f"cos_{anchor}"] if obs is None else obs
        null = self.z[f"cos_{anchor}mm_mean"] if null is None else null
        D = self.weight(weight) * (obs - null)                       # (H, P)
        mo = self.z["mention_of"]
        with np.errstate(invalid="ignore"):
            cols = [np.nanmean(D[:, mo == i], axis=1) for i in self.mids]
        return np.stack(cols, 1)                                      # (H, M)


def run_note(note, anchor, weight, which, q_levels, obs=None, null=None, msel=None):
    """One anchor on one note -> dict with t, p, and BH rejections at each q (masked heads)."""
    Dm = note.diffs(anchor, weight, obs, null)
    sel = note.mention_select(which) if msel is None else msel
    Dm = Dm[:, sel]
    valid = note.mask & ~np.isnan(Dm).any(1)
    M = int(sel.sum())
    out = {"M": M, "valid": valid, "t": np.full(len(valid), np.nan),
           "p_t": np.ones(len(valid)), "p_w": np.ones(len(valid)), "rej": {}}
    if M < 3 or valid.sum() == 0:
        for q in q_levels:
            out["rej"][q] = np.zeros(len(valid), bool)
        return out
    t, p_t, p_w = paired_tests(Dm[valid])
    out["t"][valid] = t; out["p_t"][valid] = p_t; out["p_w"][valid] = p_w
    for q in q_levels:
        r = np.zeros(len(valid), bool); r[valid] = bh_reject(p_t, q); out["rej"][q] = r
    return out


def fmt_set(labels, mask, t, limit=12):
    idx = np.nonzero(mask)[0]
    idx = idx[np.argsort(-t[idx])]
    s = " ".join(labels[i] for i in idx[:limit])
    return s + (f" ... (+{len(idx)-limit})" if len(idx) > limit else "")


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--weight", choices=WEIGHTS, default="s")
    ap.add_argument("--q", type=float, default=0.10)
    ap.add_argument("--mentions", choices=MENTION_SETS, default="all")
    ap.add_argument("--min-block-mass", type=float, default=1e-3)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--split-half", action="store_true")
    ap.add_argument("--recurrence", action="store_true")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--heads", default="", help="e.g. 27:17,11:10 for the kind-split report")
    ap.add_argument("--out", default="", help="per-note JSONL")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = [d for d in sorted(run.iterdir()) if (d / "per_position.npz").exists()]
    if args.limit:
        dirs = dirs[: args.limit]
    notes = [Note(d, args.min_block_mass) for d in dirs]
    q_levels = sorted({0.05, 0.10, 0.20, args.q})
    q = args.q
    print(f"{len(notes)} notes  weight={args.weight}  mentions={args.mentions}  q={q}\n")
    if not notes:
        return 1

    # ---------------------------------------------------------------- per-note 2x2
    recs, sizes = [], defaultdict(list)
    self_freq, cell_of = Counter(), defaultdict(Counter)
    disagree = []
    for nt in notes:
        rs = run_note(nt, "self", args.weight, args.mentions, q_levels)
        rc = run_note(nt, "concept", args.weight, args.mentions, q_levels)
        S, C = rs["rej"][q], rc["rej"][q]
        A, B, Cc, D = int((S & C).sum()), int((S & ~C).sum()), int((~S & C).sum()), \
            int((~S & ~C & nt.mask).sum())
        ng = int(nt.m_gold.sum()); nw = len(nt.mids) - ng
        nsib = int(nt.m_sib.sum())
        print(f"{nt.name}   mentions={len(nt.mids)}  ({ng} gold, {nw} wrong; "
              f"{len(nt.mids)-nsib} fresh, {nsib} sibling)  used={rs['M']}")
        print(f"  self-set    (q={q:.2f}): {int(S.sum()):4d} heads  "
              f"[{fmt_set(nt.labels, S, rs['t'])}]")
        print(f"  concept-set (q={q:.2f}): {int(C.sum()):4d} heads  "
              f"[{fmt_set(nt.labels, C, rc['t'])}]")
        print(f"  2x2  A(self+concept)={A}  B(self only)={B}  C(concept only)={Cc}  D={D}")
        # t vs Wilcoxon agreement on the self-set: a tail that the rank test rejects is
        # a tail that the t approximation should not be trusted on
        if S.any():
            pw_rej = bh_reject(rs["p_w"][rs["valid"]], q)
            wset = np.zeros(len(S), bool); wset[rs["valid"]] = pw_rej
            jac = (S & wset).sum() / max((S | wset).sum(), 1)
            disagree.append(jac)
            print(f"  t-vs-Wilcoxon set Jaccard {jac:.2f} (Wilcoxon set {int(wset.sum())})")
        for ql in q_levels:
            sizes[ql].append((int(rs["rej"][ql].sum()), int(rc["rej"][ql].sum())))
        for i in np.nonzero(S)[0]:
            self_freq[nt.labels[i]] += 1
        for i in np.nonzero(S | C)[0]:
            cell_of[nt.labels[i]]["A" if (S[i] and C[i]) else "B" if S[i] else "C"] += 1
        recs.append({"example_id": nt.name, "n_mentions": len(nt.mids), "n_gold": ng,
                     "n_wrong": nw, "n_sibling": nsib, "used": rs["M"],
                     "cells": {"A": A, "B": B, "C": Cc, "D": D},
                     "self_set": [[nt.labels[i], round(float(rs["t"][i]), 3),
                                   float(rs["p_t"][i])] for i in np.nonzero(S)[0]],
                     "concept_set": [[nt.labels[i], round(float(rc["t"][i]), 3),
                                      float(rc["p_t"][i])] for i in np.nonzero(C)[0]],
                     "sizes": {str(ql): sizes[ql][-1] for ql in q_levels}})
        print()

    n = len(notes)
    print("=" * 78)
    print("ACROSS NOTES")
    print(f"  set sizes (self / concept), median [min-max]:")
    for ql in q_levels:
        s_ = sorted(x[0] for x in sizes[ql]); c_ = sorted(x[1] for x in sizes[ql])
        print(f"    q={ql:.2f}: self {median(s_):.0f} [{s_[0]}-{s_[-1]}]  "
              f"non-empty {sum(x > 0 for x in s_)}/{n}   |   "
              f"concept {median(c_):.0f} [{c_[0]}-{c_[-1]}]  "
              f"non-empty {sum(x > 0 for x in c_)}/{n}")
    if disagree:
        print(f"  t-vs-Wilcoxon self-set Jaccard: median {median(disagree):.2f}  "
              f"(low = the parametric tail is doing work the rank test does not support)")
    print(f"\n  heads most often in the self-set (q={q:.2f}), with the cell they land in:")
    for lab, k in self_freq.most_common(15):
        c = cell_of[lab]
        print(f"    {lab:8s} {k:3d}/{n}   A={c['A']:3d} B={c['B']:3d} C={c['C']:3d}")

    # ---------------------------------------------------------------- calibration
    if args.calibrate:
        print("\n" + "=" * 78)
        print(f"CALIBRATION: one concept-null draw as the observation, leave-one-out mean of "
              f"the rest as its null. Pass = P(non-empty set) <= q.")
        hits, trials, null_sizes = 0, 0, []
        for nt in notes:
            sub = nt.z["cos_conceptmm_sub"].astype(np.float32)          # (H, P, K)
            N = nt.meta.get("n_concept_null", sub.shape[2])
            mean = nt.z["cos_conceptmm_mean"]
            for k in range(sub.shape[2]):
                obs = sub[:, :, k]
                loo = (N * mean - obs) / max(N - 1, 1)
                r = run_note(nt, "concept", args.weight, args.mentions, [q], obs=obs, null=loo)
                ne = int(r["rej"][q].sum())
                hits += ne > 0; trials += 1; null_sizes.append(ne)
        rate = hits / max(trials, 1)
        # binomial 95% upper bound on the true rate, so a pass is not a lucky draw
        lo, hi = 0.0, 1.0                  # Clopper-Pearson upper: largest p with P(X<=hits)>=.025
        for _ in range(60):
            mid = (lo + hi) / 2
            if 1.0 - binom_ge(hits + 1, trials, mid) >= 0.025:
                lo = mid
            else:
                hi = mid
        print(f"  non-empty null sets: {hits}/{trials} = {rate:.3f}   "
              f"(95% upper bound on the rate ~{hi:.3f})   q = {q}")
        print(f"  mean null set size {np.mean(null_sizes):.2f}, max {max(null_sizes)}")
        print(f"  -> {'PASS' if rate <= q else 'FAIL'}: "
              + ("FDR is controlled at this q; the per-note sets are reportable."
                 if rate <= q else
                 "FDR is NOT controlled -- head correlation or the t tail is inflating "
                 "discoveries. Do not report per-note sets; raise mentions or use rank p."))

    # ---------------------------------------------------------------- split-half
    if args.split_half:
        print("\n" + "=" * 78)
        print("SPLIT-HALF STABILITY of the self-set (even vs odd mentions), q =", q)
        rng = np.random.default_rng(args.seed)
        halves, both = [], 0
        for nt in notes:
            ev = np.zeros(len(nt.mids), bool); ev[0::2] = True
            ra = run_note(nt, "self", args.weight, "all", [q], msel=ev)
            rb = run_note(nt, "self", args.weight, "all", [q], msel=~ev)
            halves.append((ra["rej"][q], rb["rej"][q]))
            both += ra["rej"][q].any() and rb["rej"][q].any()
        jac = [((a & b).sum() / max((a | b).sum(), 1)) for a, b in halves]
        perm = rng.permutation(len(halves))
        base = [((halves[i][0] & halves[j][1]).sum() / max((halves[i][0] | halves[j][1]).sum(), 1))
                for i, j in enumerate(perm) if i != j]
        print(f"  within-note Jaccard: median {median(jac):.3f}  mean {np.mean(jac):.3f}  "
              f"(both halves non-empty in {both}/{n})")
        print(f"  cross-note baseline: median {median(base):.3f}  mean {np.mean(base):.3f}")
        print(f"  -> {'stable' if median(jac) > 2 * max(median(base), 0.02) else 'NOT stable'}: "
              + ("per-note head importance is a real object at this n."
                 if median(jac) > 2 * max(median(base), 0.02) else
                 "per-note sets are not reproducible from half the evidence; "
                 "distillation should target the global recurrence heads only."))

    # ---------------------------------------------------------------- recurrence
    if args.recurrence:
        print("\n" + "=" * 78)
        print(f"TOP-{args.topk} RECURRENCE of the per-note self statistic, weight={args.weight}")
        top, pool = Counter(), 0
        for nt in notes:
            r = run_note(nt, "self", args.weight, args.mentions, [q])
            t = np.where(r["valid"], r["t"], -np.inf)
            pool = max(pool, int(r["valid"].sum()))
            for i in np.argsort(-t)[: args.topk]:
                if np.isfinite(t[i]):
                    top[nt.labels[i]] += 1
        p_null = args.topk / max(pool, 1)
        print(f"  pool {pool} heads, p_null {p_null:.4f}, expected {p_null*n:.2f}/{n}")
        surv = 0
        for lab, k in top.most_common(10):
            bp = min(1.0, binom_ge(k, n, p_null) * pool)
            surv += bp < 0.05
            print(f"    {lab:8s} {k:3d}/{n}   bonf={bp:.2e}{'  SURVIVES' if bp < 0.05 else ''}")
        tot = sum(1 for lab, k in top.items() if min(1.0, binom_ge(k, n, p_null) * pool) < 0.05)
        print(f"  -> {tot} heads survive Bonferroni x{pool} at 0.05")

    # ---------------------------------------------------------------- named heads by kind
    if args.heads:
        print("\n" + "=" * 78)
        print(f"NAMED HEADS: mean d_m by mention kind (weight={args.weight}), per note then pooled")
        want = [f"L{h.split(':')[0]}H{h.split(':')[1]}" for h in args.heads.split(",")]
        for lab in want:
            per = defaultdict(list); sign_fs = []
            for nt in notes:
                if lab not in nt.labels:
                    continue
                i = nt.labels.index(lab)
                Dm = nt.diffs("self", args.weight)[i]
                kinds = {"fresh": ~nt.m_sib, "sibling": nt.m_sib,
                         "gold": nt.m_gold, "wrong": ~nt.m_gold}
                vals = {}
                for kname, sel in kinds.items():
                    if sel.any() and not np.isnan(Dm[sel]).all():
                        vals[kname] = float(np.nanmean(Dm[sel])); per[kname].append(vals[kname])
                if "fresh" in vals and "sibling" in vals:
                    sign_fs.append(vals["fresh"] - vals["sibling"])
            line = "  ".join(f"{k}: {np.mean(v):+.4g} (n={len(v)})" for k, v in per.items())
            print(f"  {lab:8s} {line}")
            if sign_fs:
                pos = sum(x > 0 for x in sign_fs)
                print(f"           fresh > sibling in {pos}/{len(sign_fs)} notes  "
                      f"(sign test p={min(1.0, 2*binom_ge(max(pos, len(sign_fs)-pos), len(sign_fs), 0.5)):.3f})")

    if args.out:
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
