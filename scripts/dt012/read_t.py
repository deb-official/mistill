#!/usr/bin/env python3
"""DT-012 Part T read: PLAN/DT-012-T.md §3, as fixed before any Part T output; committed before the read.

Quantity: own-heads normalised P2C recovery at k 40 (M4, `M6-<run>/`, the 150 test notes), per note exactly as
scripts/m4_paired.py computes it (per_note, cfg "global", min-range 1.0).

Per student (option C: bf16, λ 0.1, seeds 0-2; MISTILL = <ST>__mech__s<s>, CoT-KD = <ST>__vanilla_bf16__s<s>):

* PRECONDITION: MISTILL − CoT-KD, seed-matched pairs, note-clustered (per note the mean of the available pairs'
  differences), mean with the 10,000-draw bootstrap over notes (m4_paired --cluster-notes; the paper's statistic).
  Interval above 0 → the student is read; otherwise every variant on it is NOT READ and only the raw paired
  differences are reported, labelled descriptive.
* share_s = Δ(variant_s − CoT-KD_s) / Δ(MISTILL_s − CoT-KD_s), each Δ the mean per-note paired difference on the notes
  the two cells share. A denominator ≤ 0 makes share_s undefined (and "supported" impossible).
  Pooled share = note-clustered mean of (variant − CoT-KD) over seed-matched pairs / the same for (MISTILL − CoT-KD).
* "below every MISTILL seed" (DT-009's rule, m4_paired's sign test): fixed here, before any output, for three variant
  seeds as the literal per-cell rule: EVERY variant seed cell is below EVERY MISTILL seed (all 9 pairs have more notes
  lower, sign p < 0.05). "Not below any MISTILL seed" = none of the 9 pairs is below. Reported beside, deciding
  nothing: the seed-matched 3 pairs and the note-clustered variant against each MISTILL seed.
* SUPPORTED: share_s ≤ 0.30 on all three seeds AND below every MISTILL seed.
  NOT NEEDED: pooled share ≥ 0.80 AND not below any MISTILL seed.  PARTIAL: otherwise.

Beside, deciding nothing: k 8; P2 at k 40; each variant against RandHeads at λ 0.1 (seed-matched where the cell exists)
and against the untrained student; the task (per-note F1, seed-averaged per note, variant − MISTILL, paired bootstrap as
the paper's read_dt: mistill.metrics.paired_bootstrap, 1,000 draws, seed 0) and the valid-answer rate.

  python scripts/dt012/read_t.py --artifacts $A --lock <read lock> --out $A/DT-012/T_RESULT
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from m4_paired import per_note  # noqa: E402
from read_mech import sign_p  # noqa: E402
from boot_corpus_f1 import load_evals  # noqa: E402
from mistill.metrics import paired_bootstrap  # noqa: E402

STUDENTS = ("SmolLM3-3B", "Qwen3-4B")
SEEDS = (0, 1, 2)
VARIANTS = {"T-even": "mech_tteven_bf16_l0.1", "T-const": "mech_ttconst_bf16_l0.1", "T-shuffle": "mech_ttshuf_bf16_l0.1",
            "T-attn": "mech_ttattn_bf16_l0.1", "T-equal": "mech_ttequal_bf16_l0.1", "RandHeads-L": "mech_randl_lm0_bf16_l0.1"}
RANDHEADS = {"SmolLM3-3B": {0: "mech_randheads_t1__s0"},
             "Qwen3-4B": {0: "mech_randheads_t1__s0", 1: "mech_randheads_pool0_t1__s1", 2: "mech_randheads_pool0_t1__s2"}}
B = 10000


def boot_mean_ci(x, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    idx = np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], "n": int(len(x))}


class Cells:
    def __init__(self, root: Path):
        self.root, self.cache = root, {}

    def get(self, run, kind="P2C", k=40):
        key = (run, kind, k)
        if key not in self.cache:
            d = self.root / f"M6-{run}"
            if not (d / "faithfulness2.json").exists():
                raise SystemExit(f"missing M6 cell (chain not finished): {d}")
            self.cache[key] = per_note(d, kind, k, "global", 1.0)
        return self.cache[key]


def pair(cells, a, b, kind="P2C", k=40):
    pa, pb = cells.get(a, kind, k), cells.get(b, kind, k)
    sh = sorted(set(pa) & set(pb))
    d = [pa[n] - pb[n] for n in sh]
    w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
    p = sign_p(max(w, l), w + l) if (w + l) else 1.0
    return {"a": a, "b": b, "notes": len(sh), "mean_delta": float(np.mean(d)) if d else None,
            "median_delta": float(np.median(d)) if d else None, "higher": w, "lower": l, "sign_p": p,
            "below": bool(l > w and p < 0.05), "above": bool(w > l and p < 0.05), "_d": dict(zip(sh, d))}


def clustered(pairs):
    by = defaultdict(list)
    for pr in pairs:
        for n, x in pr["_d"].items():
            by[n].append(x)
    cl = [float(np.mean(v)) for v in by.values()]
    w, l = sum(x > 0 for x in cl), sum(x < 0 for x in cl)
    r = boot_mean_ci(cl)
    r.update({"higher": w, "lower": l, "sign_p": sign_p(max(w, l), w + l) if (w + l) else 1.0})
    return r


def strip(p):
    return {k: v for k, v in p.items() if k != "_d"}


def task(evals, st, arm_a, arm_b):
    """Per-note F1, seed-averaged per note, arm_a − arm_b over the seeds both have (the paper's read_dt convention)."""
    A, Bm = evals.get((st, arm_a), {}), evals.get((st, arm_b), {})
    seeds = sorted(set(A) & set(Bm))
    if not seeds:
        return None
    ids = A[seeds[0]]["ids"]
    for s in seeds:
        assert A[s]["ids"] == ids and Bm[s]["ids"] == ids, "note order differs"
    fa = np.mean([A[s]["f1_note"] for s in seeds], axis=0); fb = np.mean([Bm[s]["f1_note"] for s in seeds], axis=0)
    r = paired_bootstrap(fb, fa, n_boot=1000, seed=0)   # delta = fa − fb
    return {"seeds": seeds, "delta": r["delta"], "ci95": [r["ci_lo"], r["ci_hi"]]}


def valid_rate(art, run):
    f = art / "DT-001" / "eval" / run / "metrics.json"
    return json.loads(f.read_text()).get("answer_valid_rate") if f.exists() else None


def read_student(cells, evals, art, st):
    mis = {s: f"{st}__mech__s{s}" for s in SEEDS}; ref = {s: f"{st}__vanilla_bf16__s{s}" for s in SEEDS}
    den_pairs = [pair(cells, mis[s], ref[s]) for s in SEEDS]
    pre = clustered(den_pairs)
    read = pre["ci95"][0] is not None and pre["ci95"][0] > 0
    out = {"precondition": {"statistic": "MISTILL − CoT-KD, P2C k40, note-clustered, 10,000-draw bootstrap", **pre,
                            "per_seed": [strip(p) for p in den_pairs], "met": read}, "variants": {}}
    for name, arm in VARIANTS.items():
        var = {s: f"{st}__{arm}__s{s}" for s in SEEDS}
        num_pairs = [pair(cells, var[s], ref[s]) for s in SEEDS]
        vs_mis_matched = [pair(cells, var[s], mis[s]) for s in SEEDS]
        vs_mis_all = [pair(cells, var[s], mis[t]) for s in SEEDS for t in SEEDS]
        v = {"runs": list(var.values()),
             "variant_minus_cotkd": {"per_seed": [strip(p) for p in num_pairs], "clustered": clustered(num_pairs)},
             "variant_minus_mistill": {"per_seed_matched": [strip(p) for p in vs_mis_matched],
                                       "clustered": clustered(vs_mis_matched),
                                       "all_9_pairs": [strip(p) for p in vs_mis_all]},
             "beside": {}}
        below_every = all(p["below"] for p in vs_mis_all)
        below_any = any(p["below"] for p in vs_mis_all)
        v["below_every_mistill_seed"] = below_every
        v["below_any_mistill_seed"] = below_any
        v["beside"]["clustered_variant_vs_each_mistill_seed"] = {
            f"mech__s{t}": clustered([pair(cells, var[s], mis[t]) for s in SEEDS]) for t in SEEDS}
        if read:
            shares = []
            for s in SEEDS:
                dn, nu = den_pairs[s]["mean_delta"], num_pairs[s]["mean_delta"]
                shares.append(None if (dn is None or dn <= 0 or nu is None) else nu / dn)
            pooled = (v["variant_minus_cotkd"]["clustered"]["mean"] / pre["mean"]) if pre["mean"] and pre["mean"] > 0 else None
            v["share_per_seed"], v["share_pooled"] = shares, pooled
            sup = all(x is not None and x <= 0.30 for x in shares) and below_every
            nn = pooled is not None and pooled >= 0.80 and not below_any
            v["reading"] = "supported" if sup else ("not needed" if nn else "partial")
        else:
            v["share_per_seed"], v["share_pooled"] = None, None
            v["reading"] = "NOT READ (MISTILL's gain not detected)"
        # beside, deciding nothing
        bes = v["beside"]
        bes["k8_variant_minus_cotkd"] = clustered([pair(cells, var[s], ref[s], "P2C", 8) for s in SEEDS])
        bes["k8_variant_minus_mistill"] = clustered([pair(cells, var[s], mis[s], "P2C", 8) for s in SEEDS])
        bes["P2_k40_variant_minus_cotkd"] = clustered([pair(cells, var[s], ref[s], "P2", 40) for s in SEEDS])
        bes["P2_k40_variant_minus_mistill"] = clustered([pair(cells, var[s], mis[s], "P2", 40) for s in SEEDS])
        rh = [pair(cells, var[s], f"{st}__{RANDHEADS[st][s]}") for s in SEEDS if s in RANDHEADS[st]
              and (art / f"M6-{st}__{RANDHEADS[st][s]}" / "faithfulness2.json").exists()]
        bes["vs_randheads_l0.1"] = {"pairs": [strip(p) for p in rh], "clustered": clustered(rh) if rh else None}
        bes["vs_untrained"] = clustered([pair(cells, var[s], f"{st}__base") for s in SEEDS])
        bes["task_f1_variant_minus_mistill"] = task(evals, st, arm, "mech")
        bes["task_f1_variant_minus_cotkd"] = task(evals, st, arm, "vanilla_bf16")
        bes["valid_answer_rate"] = {r: valid_rate(art, r) for r in var.values()}
        out["variants"][name] = v
    out["task_f1_mistill_minus_cotkd"] = task(evals, st, "mech", "vanilla_bf16")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--lock", required=True)
    ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo],
                   check=True)
    art = Path(a.artifacts); cells = Cells(art); evals = load_evals(art, 150)
    res = {"rule": "PLAN/DT-012-T.md §3 (option C); 'below every MISTILL seed' = all 9 variant-seed × MISTILL-seed pairs",
           "lock": a.lock, "students": {st: read_student(cells, evals, art, st) for st in STUDENTS}}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["| Student | Variant | share s0 / s1 / s2 | pooled share | below every MISTILL seed (9) | reading |", "|---|---|---|---|---|---|"]
    for st, r in res["students"].items():
        pre = r["precondition"]
        lines.append(f"| {st} | precondition MISTILL − CoT-KD | | {pre['mean']:+.4f} [{pre['ci95'][0]:+.4f}, {pre['ci95'][1]:+.4f}] | | {'met' if pre['met'] else 'NOT MET'} |")
        for n, v in r["variants"].items():
            f = lambda x: "undef" if x is None else f"{x:.2f}"
            sh = " / ".join(f(x) for x in v["share_per_seed"]) if v["share_per_seed"] else "-"
            lines.append(f"| {st} | {n} | {sh} | {f(v['share_pooled'])} | {v['below_every_mistill_seed']} | {v['reading']} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
