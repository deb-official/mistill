"""HD-001 readout: from per-event head attributions to ranked, weighted, validated head sets.

Reads `<run>/<ex>/{events.jsonl, attr.npz, patch.jsonl, qk.npz}` and reports, per phase:

  audit        margin / entropy at P1 vs NULL events -- is the letter a live decision?
  ranking      global importance I_h = E_x E_q[-A_h(q)] with a bootstrap CI over notes; the
               top-k tables; softmax weights w_h = softmax(I_h / tau) for the paper's pooled
               loss, at each bin size
  calibration  the same ranking + BH on one-sample t p-values across notes, run on NULL
               events. Under a complete null BH discovers ~nothing; this is the gate.
  faithfulness the per-example bins from patch.jsonl -- margin destroyed by ablating top-k
               vs count-matched random and bottom-k, margin retained by keeping only top-k
  sparsity     heads needed for 80% of the positive importance, per note
  recurrence   per-note top-20 by I, binomial + Bonferroni -- the rank test we trust
  known        where L27H17 and L11H10 land under the causal score
  DLA          agreement of direct-logit attribution with the full first-order effect
  loopback     Phase 2: Sim_S - Sim_N per head at contrastive events, and RefineScore =
               loop-back x OV-helpfulness, the paper's product on mechanical positions

No scipy, by convention.
"""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from per_example_heads import t_sf  # noqa: E402  (hand-rolled Student t tail)

BINS = (3, 8, 16, 40, 100)
KNOWN = ("L27H17", "L11H10")


def binom_ge(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def bh_reject(p, q):
    p = np.asarray(p, float); m = p.size; order = np.argsort(p); ps = p[order]
    ok = ps <= q * np.arange(1, m + 1) / m
    rej = np.zeros(m, bool)
    if ok.any():
        rej[order[: np.max(np.nonzero(ok)[0]) + 1]] = True
    return rej


class Note:
    def __init__(self, d: Path):
        self.name = d.name
        z = np.load(d / "attr.npz")
        self.A, self.DLA, self.kind = z["A"], z["DLA"], z["kind"].astype(str)
        self.EX = z["EX"] if "EX" in z.files else np.full_like(self.A, np.nan)
        self.M = np.where(np.isfinite(self.EX), self.EX, self.A)      # exact where measured, else first-order
        self.margin = z["margin"]
        self.labels = [f"L{l}H{h}" for l, h in z["layer_head"]]
        self.ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()]
        assert len(self.ev) == len(self.kind), f"{d}: events.jsonl {len(self.ev)} vs attr.npz {len(self.kind)}"
        self.site = np.array([e.get("site") or "" for e in self.ev])  # DT-004 MuSiQue: final / trace ("" for NULL and ICD)
        self.patch = [json.loads(l) for l in (d / "patch.jsonl").read_text().splitlines()] \
            if (d / "patch.jsonl").exists() else []
        self.qk = np.load(d / "qk.npz") if (d / "qk.npz").exists() else None

    def importance(self, kind, sel=None, source="merged"):
        """Mean over this note's events of the given kind of I = -Δmargin, exact where it was
        measured and first-order elsewhere ("merged"), or first-order only ("A"). (H,) or None."""
        m = self.kind == kind
        if sel is not None:
            m &= sel
        if not m.any():
            return None
        X = self.M if source == "merged" else self.A
        return (-X[m]).mean(0)


def bootstrap_ci(per_note, n_boot=1000, seed=0):
    """per_note: (n, H). Returns mean (H,), bootstrap 2.5/97.5 percentiles, and a one-sided
    p-value for mean > 0 from a one-sample t across notes (notes are independent; bootstrap
    percentile p-values are too coarse at n ~ 10-100 to feed BH)."""
    rng = np.random.default_rng(seed)
    n = per_note.shape[0]
    means = np.stack([per_note[rng.integers(0, n, n)].mean(0) for _ in range(n_boot)])
    mu = per_note.mean(0); sd = per_note.std(0, ddof=1) + 1e-12
    t = mu / (sd / math.sqrt(n))
    return mu, np.percentile(means, 2.5, 0), np.percentile(means, 97.5, 0), np.asarray(t_sf(t, n - 1))


def rank_table(labels, I, lo, hi, p, k=16, title=""):
    order = np.argsort(-I)
    print(f"  {title}")
    print(f"    {'rank':>4} {'head':8s} {'I':>9} {'95% CI':>19} {'p(t)':>8}")
    for r, j in enumerate(order[:k], 1):
        print(f"    {r:4d} {labels[j]:8s} {I[j]:+9.4f} [{lo[j]:+8.4f},{hi[j]:+8.4f}] {p[j]:8.3f}")
    return order


def softmax_weights(I, order, k, tau=None):
    top = I[order[:k]]
    tau = tau or max(float(np.std(top)), 1e-6)
    w = np.exp((top - top.max()) / tau); w /= w.sum()
    return {int(j): float(x) for j, x in zip(order[:k], w)}, tau


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", default="", help="write head_sets.json here")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run_dir)
    dirs = [d for d in sorted(run.iterdir()) if (d / "attr.npz").exists()]
    if args.limit:
        dirs = dirs[: args.limit]
    notes = [Note(d) for d in dirs]
    n = len(notes)
    if not notes:
        print("no attributed notes"); return 1
    labels = notes[0].labels; H = len(labels)
    ex_cov = {k: np.mean([np.isfinite(nt.EX[nt.kind == k]).sum(1).mean() for nt in notes if (nt.kind == k).any()])
              for k in ("P1", "P2", "P2C", "NULL")}
    print(f"{n} notes, {H} heads; exact single-head patches per event: " + ", ".join(f"{k} {v:.0f}" for k, v in ex_cov.items()) + "\n")

    # ------------------------------------------------------------------ audit
    print("=" * 78 + "\nAUDIT: is the chapter letter a live decision?")
    for kind in ("P1", "NULL", "P2", "P2C"):
        mg = [e["margin"] for nt in notes for e in nt.ev if e["kind"] == kind and "margin" in e]
        en = [e["entropy"] for nt in notes for e in nt.ev if e["kind"] == kind and "entropy" in e]
        if mg:
            q = np.percentile(mg, [10, 50, 90])
            print(f"  {kind:5s} n={len(mg):5d}  margin p10 {q[0]:+6.2f} median {q[1]:+6.2f} p90 {q[2]:+6.2f}  "
                  f"entropy median {median(en):.2f}  frac margin<5: {np.mean(np.array(mg) < 5):.2f}  "
                  f"frac margin<0: {np.mean(np.array(mg) < 0):.2f}")

    # ------------------------------------------------------------------ ranking per phase
    sets = {}
    for kind in ("P1", "P2", "P2C"):
        per = [nt.importance(kind) for nt in notes]
        per = np.stack([x for x in per if x is not None])
        if per.shape[0] < 5:
            continue
        I, lo, hi, p = bootstrap_ci(per)
        print("\n" + "=" * 78 + f"\nRANKING {kind} -- importance I = margin lost when the head is mean-ablated "
              f"(mean over {per.shape[0]} notes)")
        order = rank_table(labels, I, lo, hi, p, k=args.topk, title=f"top {args.topk} by I")
        disc = bh_reject(p, args.q)
        print(f"  heads with I > 0 at BH q={args.q} over {H}: {int(disc.sum())}   "
              f"(negative tail, I < 0 at same q: {int(bh_reject(1 - p, args.q).sum())})")
        I0g = np.stack([x for x in (nt.importance("NULL") for nt in notes) if x is not None]).mean(0)
        floor = float(np.percentile(np.abs(I0g), 95))
        above = I[I > floor]
        share = np.cumsum(np.sort(above)[::-1]) / max(above.sum(), 1e-9)
        n80 = int(np.searchsorted(share, 0.8) + 1) if above.size else 0
        print(f"  heads above the NULL noise floor ({floor:.4f}): {above.size}; for 80% of their importance: {n80}")
        for lab in (x for x in KNOWN if x in labels):
            j = labels.index(lab); r = int(np.nonzero(order == j)[0][0]) + 1
            print(f"  known head {lab}: rank {r}/{H}, I {I[j]:+.4f} [{lo[j]:+.4f},{hi[j]:+.4f}]")
        sets[kind] = {"ranking": [labels[j] for j in order], "I": I.tolist(), "ci_lo": lo.tolist(),
                      "ci_hi": hi.tolist(), "bh_discovered": int(disc.sum()), "n80": n80, "weights": {}}
        for k in BINS:
            w, tau = softmax_weights(I, order, k)
            sets[kind]["weights"][str(k)] = {"tau": tau, "w": {labels[j]: x for j, x in w.items()}}

    # ------------------------------------------------------------------ calibration on NULL
    print("\n" + "=" * 78 + "\nCALIBRATION: the same ranking procedure on NULL events (random letter, prose position)")
    per = np.stack([x for x in (nt.importance("NULL") for nt in notes) if x is not None])
    I0, lo0, hi0, p0 = bootstrap_ci(per)
    d0 = int(bh_reject(p0, args.q).sum()); d0n = int(bh_reject(1 - p0, args.q).sum())
    print(f"  BH discoveries at q={args.q}: positive {d0}, negative {d0n}  (complete null -> ~0 expected)")
    p1I = np.stack([x for x in (nt.importance("P1") for nt in notes) if x is not None]).mean(0)
    print(f"  |I| scale: P1 top-16 mean {np.sort(np.abs(p1I))[-16:].mean():.4f} vs NULL top-16 mean "
          f"{np.sort(np.abs(I0))[-16:].mean():.4f}  (ratio {np.sort(np.abs(p1I))[-16:].mean()/max(np.sort(np.abs(I0))[-16:].mean(),1e-9):.1f}x)")
    print(f"  -> {'PASS' if d0 <= max(1, int(args.q * H * 0.05)) else 'FAIL'}: "
          + ("null events discover nothing; P1 discoveries are not procedure artifacts."
             if d0 <= max(1, int(args.q * H * 0.05)) else
             "the procedure discovers heads on positions where no decision is made -- do not read the rankings."))

    # ------------------------------------------------------------------ faithfulness
    if any(nt.patch for nt in notes):
        print("\n" + "=" * 78 + "\nFAITHFULNESS (per-example bins, P1 events): margin destroyed by ablation / retained under sufficiency")
        agg = defaultdict(list); wins = defaultdict(lambda: [0, 0])
        for nt in notes:
            clean = {i: e["margin"] for i, e in enumerate(nt.ev)}
            byk = defaultdict(dict)
            for r in nt.patch:
                byk[(r["event"], r["k"])][r["config"]] = r["margin"]
            per_note = defaultdict(list)
            for (i, k), cfg in byk.items():
                c = clean[i]
                if abs(c) < 1e-6:
                    continue
                for name in ("top", "random", "bottom"):
                    if name in cfg:
                        per_note[(k, name)].append((c - cfg[name]) / abs(c))
                if "suff" in cfg:
                    per_note[(k, "suff")].append(cfg["suff"] / c)
            for key, v in per_note.items():
                agg[key].append(float(np.mean(v)))
            for k in BINS:
                t, r_ = per_note.get((k, "top")), per_note.get((k, "random"))
                if t and r_:
                    wins[k][0] += np.mean(t) > np.mean(r_); wins[k][1] += 1
        print(f"    {'k':>4} {'destroyed: top':>15} {'random':>8} {'bottom':>8} | {'retained: keep top-k only':>26} | top>random notes")
        for k in BINS:
            f = lambda name: f"{median(agg[(k, name)]):+.2f}" if agg.get((k, name)) else "   -"
            w = wins[k]
            print(f"    {k:4d} {f('top'):>15} {f('random'):>8} {f('bottom'):>8} | {f('suff'):>26} | "
                  f"{w[0]}/{w[1]}  sign-test p={min(1.0, 2*binom_ge(max(w[0], w[1]-w[0]), max(w[1],1), 0.5)):.3f}")
        print("    (destroyed: (clean - patched)/|clean|, 1 = margin gone; retained: patched/clean, 1 = margin intact)")

    # ------------------------------------------------------------------ sparsity + recurrence (P1)
    print("\n" + "=" * 78 + "\nSPARSITY and RECURRENCE (P1)")
    n80s, top = [], Counter()
    for nt in notes:
        I = nt.importance("P1"); I0 = nt.importance("NULL")
        if I is None:
            continue
        floor = float(np.percentile(np.abs(I0), 95)) if I0 is not None else 0.0
        pos = np.sort(I[I > floor])[::-1]
        n80s.append(int(np.searchsorted(np.cumsum(pos) / max(pos.sum(), 1e-9), 0.8) + 1) if pos.size else 0)
        top.update(labels[j] for j in np.argsort(-I)[: args.topk])
    print(f"  heads above the note's own NULL noise floor for 80% of importance: median {median(n80s):.0f}  "
          f"[p10 {np.percentile(n80s,10):.0f}, p90 {np.percentile(n80s,90):.0f}]")
    p_null = args.topk / H
    surv = [(lab, k) for lab, k in top.items() if min(1.0, binom_ge(k, n, p_null) * H) < 0.05]
    print(f"  top-{args.topk} recurrence: {len(surv)} heads survive Bonferroni x{H} (expected {p_null*n:.2f}/{n})")
    for lab, k in sorted(surv, key=lambda x: -x[1])[:15]:
        print(f"    {lab:8s} {k:3d}/{n}  bonf={min(1.0, binom_ge(k, n, p_null)*H):.1e}")

    # ------------------------------------------------------------------ DLA agreement
    rs = []
    for nt in notes:
        for i in range(nt.A.shape[0]):
            if nt.kind[i] == "P1" and np.std(nt.A[i]) > 0 and np.std(nt.DLA[i]) > 0:
                rs.append(float(np.corrcoef(nt.A[i], nt.DLA[i])[0, 1]))
    if rs:
        print(f"\n  DLA vs first-order attribution, per P1 event: Pearson median {median(rs):.3f} "
              f"[p10 {np.percentile(rs,10):.3f}, p90 {np.percentile(rs,90):.3f}] -- indirect effects matter where this is low")

    # ------------------------------------------------------------------ loop-back
    lb = [nt.qk["sim"] for nt in notes if nt.qk is not None and nt.qk["sim"].shape[0]]
    if lb:
        sim = np.concatenate(lb, 0)                            # (E, 2, H)
        loop = (sim[:, 0] - sim[:, 1]).mean(0)                 # Sim_S - Sim_N per head
        per = np.stack([(nt.qk["sim"][:, 0] - nt.qk["sim"][:, 1]).mean(0)
                        for nt in notes if nt.qk is not None and nt.qk["sim"].shape[0]])
        Lm, Llo, Lhi, Lp = bootstrap_ci(per)
        print("\n" + "=" * 78 + f"\nPHASE 2 LOOP-BACK (Sim_S - Sim_N at {sim.shape[0]} contrastive events with a shortlist)")
        rank_table(labels, Lm, Llo, Lhi, Lp, k=args.topk, title="top heads by loop-back")
        ov = np.stack([x for x in (nt.importance("P2C") for nt in notes) if x is not None]).mean(0)
        rs_ = Lm * ov
        order = np.argsort(-rs_)
        print("  RefineScore = loop-back x OV-helpfulness (mean I at P2C), top 10:")
        for j in order[:10]:
            print(f"    {labels[j]:8s} RS {rs_[j]:+.5f}  loop {Lm[j]:+.4f}  OV {ov[j]:+.4f}")
        sets["P2C_loopback"] = {"ranking": [labels[j] for j in np.argsort(-Lm)], "loop": Lm.tolist(),
                                "refine_ranking": [labels[j] for j in order], "RS": rs_.tolist()}

    if args.out:
        Path(args.out).write_text(json.dumps(sets, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__" and "--contrast" not in sys.argv:
    raise SystemExit(main())


# ----------------------------------------------------------------------------- contrast
def contrast_main(run_dir, q=0.05, topk=20, out="", site=""):
    """Decision-specific importance: I_kind - I_NULL per head, per note. The NULL events
    carry each head's GENERIC effect on the letter logits (sharpening / flattening the
    output distribution shows up at any position); subtracting it leaves what the head does
    for the decision. Calibrated by splitting NULL events in halves: the same contrast
    between two null halves must discover ~nothing. `site` (DT-004 MuSiQue, 2026-10-24): rank on
    the decision events of that site only (final = the answer line); the NULL baseline is unchanged."""
    run = Path(run_dir)
    notes = [Note(d) for d in sorted(run.iterdir()) if (d / "attr.npz").exists()]
    labels = notes[0].labels; H = len(labels); n = len(notes)
    print(f"CONTRAST readout: {n} notes; decision events {'of site ' + site + ' only' if site else 'of every site'}\n")
    I0 = np.stack([nt.importance("NULL") for nt in notes])                        # (n, H)
    # split-half null calibration
    halves = []
    for nt in notes:
        idx = np.nonzero(nt.kind == "NULL")[0]
        a = np.zeros(len(nt.kind), bool); a[idx[0::2]] = True
        b = np.zeros(len(nt.kind), bool); b[idx[1::2]] = True
        halves.append(nt.importance("NULL", sel=a) - nt.importance("NULL", sel=b))
    Hc, lo, hi, p = bootstrap_ci(np.stack(halves))
    dpos, dneg = int(bh_reject(p, q).sum()), int(bh_reject(1 - p, q).sum())
    print(f"  calibration: NULL-half-A minus NULL-half-B, BH q={q}: positive {dpos}, negative {dneg} "
          f"(complete null -> ~0)  -> {'PASS' if dpos + dneg <= max(2, int(0.01 * H)) else 'FAIL'}")
    sets = {}
    for kind in ("P1", "P2", "P2C"):
        per = [nt.importance(kind, sel=(nt.site == site) if site else None) for nt in notes]
        keep = [i for i, x in enumerate(per) if x is not None]
        if not keep:                                                  # a task without this kind (DT-004 MuSiQue: no P1)
            print(f"\n{kind}: no attributed events in any note; no ranking written for it"); continue
        raw = np.stack([per[i] for i in keep]); nul = I0[keep]
        Ir, _, _, _ = bootstrap_ci(raw)
        Ic, lo, hi, p = bootstrap_ci(raw - nul)
        rank_r, rank_n = np.argsort(-Ir), np.argsort(-nul.mean(0))
        rho = float(np.corrcoef(np.argsort(np.argsort(Ir)), np.argsort(np.argsort(nul.mean(0))))[0, 1])
        print("\n" + "=" * 78 + f"\nCONTRAST {kind}: raw-vs-NULL ranking Spearman {rho:.3f}; top-16 overlap raw/NULL "
              f"{len(set(rank_r[:16]) & set(rank_n[:16]))}/16; top-40 {len(set(rank_r[:40]) & set(rank_n[:40]))}/40")
        order = rank_table(labels, Ic, lo, hi, p, k=topk, title=f"top {topk} by decision-specific I (= I_{kind} - I_NULL)")
        dpos, dneg = int(bh_reject(p, q).sum()), int(bh_reject(1 - p, q).sum())
        print(f"  BH at q={q}: positive {dpos}, negative {dneg}")
        floor = float(np.percentile(np.abs(Hc), 95))
        above = Ic[Ic > floor]; share = np.cumsum(np.sort(above)[::-1]) / max(above.sum(), 1e-9)
        print(f"  heads above the split-half noise floor ({floor:.4f}): {above.size}; for 80% of their importance: "
              f"{int(np.searchsorted(share, 0.8) + 1) if above.size else 0}")
        rr = {labels[j]: int(np.nonzero(order == j)[0][0]) + 1 for j in rank_r[:10]}
        print(f"  where the raw top-10 land under contrast: " + ", ".join(f"{k}->{v}" for k, v in rr.items()))
        for lab in (x for x in KNOWN if x in labels):
            j = labels.index(lab); print(f"  known {lab}: contrast rank {int(np.nonzero(order == j)[0][0]) + 1}, I_c {Ic[j]:+.4f}")
        layers = Counter(int(labels[j][1:].split("H")[0]) for j in order[:40])
        print(f"  layer histogram of contrast top-40: " + ", ".join(f"L{l}:{c}" for l, c in sorted(layers.items())))
        sets[kind] = {"ranking_contrast": [labels[j] for j in order], "I_contrast": Ic.tolist(),
                      "ci_lo": lo.tolist(), "ci_hi": hi.tolist(), "bh_pos": dpos, "bh_neg": dneg,
                      "raw_vs_null_spearman": rho,
                      "weights": {str(k): softmax_weights(Ic, order, k)[0] and
                                  {"tau": softmax_weights(Ic, order, k)[1],
                                   "w": {labels[j]: x for j, x in softmax_weights(Ic, order, k)[0].items()}}
                                  for k in BINS}}
    if out:
        if site:
            sets["_site_filter"] = site
        Path(out).write_text(json.dumps(sets, indent=1)); print(f"\nwrote {out}")


if __name__ == "__main__" and "--contrast" in sys.argv:
    a = sys.argv; rd = a[a.index("--run-dir") + 1]
    outp = a[a.index("--out") + 1] if "--out" in a else ""
    site = a[a.index("--site") + 1] if "--site" in a else ""
    raise SystemExit(contrast_main(rd, out=outp, site=site))
