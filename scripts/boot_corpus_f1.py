#!/usr/bin/env python3
"""Corpus-level (pooled) micro-F1 paired bootstrap over the 150 test notes.

The paper's task intervals (read_dt.py, Table 2 / Table 28) are paired bootstraps of the *per-note* F1 difference,
seed-averaged per note. The headline number, however, is the corpus-level micro-F1: TP / predicted / gold pooled over
notes, then F1 (mistill.metrics.micro_f1). This script reports the uncertainty of that pooled quantity: resample the
150 notes with replacement, recompute pooled TP / n_pred / n_gold per replicate per arm and seed, take the micro-F1
difference, and report the percentile 95% interval -- seed-averaged (each replicate: mean over seeds of the per-seed
pooled F1, arm minus reference) and per matched seed pair. The per-note interval is recomputed beside it with the
same resamples and, for the record, with read_dt's own paired_bootstrap (1,000 replicates, seed 0) so the paper's
numbers are reproduced in the same output.

Inputs: every complete 150-note test evaluation under <artifacts>/DT-000/eval and DT-001/eval (DT-000 wins on a name
clash, as paper_numbers.py does): predictions.jsonl (per-note pred / gold lists, set semantics as set_prf) and
metrics.json (its micro_f1 is reproduced from the predictions before anything else is computed).

  python scripts/boot_corpus_f1.py --artifacts $MISTILL_DURABLE/artifacts --out artifacts/W0.1/boot_corpus_f1.json
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.metrics import micro_f1, paired_bootstrap, set_prf  # noqa: E402

# (student, arm, reference): the headline pairs of the paper's Table 2 (names as read_dt / paper_numbers use them).
DEFAULT_PAIRS = [("Qwen3-4B", "mech", "vanilla_bf16"), ("Qwen3-4B", "mech", "vanilla"),
                 ("Qwen3-4B", "mech_fp32", "vanilla"), ("Qwen3-4B", "mech_fp32", "vanilla_bf16"),
                 ("Qwen3-4B", "mech_fp32_l0.01", "vanilla"), ("Qwen3-4B", "mech_fp32_l0.01", "vanilla_bf16"),   # DT-003 A0.5a / A3: the selected fp32 setting
                 ("Qwen3-4B", "mech_fp32", "mech"),
                 ("SmolLM3-3B", "mech", "vanilla_bf16"), ("SmolLM3-3B", "mech", "vanilla")]


def load_evals(artifacts: Path, n_expected: int):
    """(student, arm) -> seed -> {"ids": [...], "tp","np","ng": arrays, "f1_note": array, "micro_f1_reported": float}."""
    runs = defaultdict(dict)
    seen = set()
    for root in ("DT-000/eval", "DT-001/eval"):
        base = artifacts / root
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            parts = d.name.split("__")
            if len(parts) != 3 or d.name.startswith("_"):
                continue
            m = re.fullmatch(r"s(\d+)(_test)?", parts[2])    # `_test`: an arm whose unsuffixed dir holds its VAL eval (fp32 lambda 0.01 s0, W1.2)
            if not m:
                continue                                       # tagged runs (_pilot, _gh200, ...) are not table cells
            if d.name in seen:
                continue                                       # DT-000 copy wins
            pf, mf = d / "predictions.jsonl", d / "metrics.json"
            if not (pf.exists() and mf.exists()):
                continue
            met = json.loads(mf.read_text())
            if met.get("split") != "test" or met.get("n") != n_expected:
                continue
            rows = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
            if len(rows) != n_expected:
                continue
            rows.sort(key=lambda r: r["example_id"])
            tp, np_, ng, f1 = [], [], [], []
            for r in rows:
                t, a, b, _, _, f = set_prf(r["pred"], r["gold"])
                tp.append(t); np_.append(a); ng.append(b); f1.append(f)
            rep = micro_f1([r["pred"] for r in rows], [r["gold"] for r in rows])["micro_f1"]
            if abs(rep - met["micro_f1"]) > 1e-9:
                raise SystemExit(f"{d}: recomputed micro-F1 {rep:.6f} != metrics.json {met['micro_f1']:.6f}")
            seen.add(d.name)
            runs[(parts[0], parts[1])][int(m.group(1))] = {
                "dir": str(d), "ids": [r["example_id"] for r in rows], "tp": np.array(tp, float),
                "np": np.array(np_, float), "ng": np.array(ng, float), "f1_note": np.array(f1, float),
                "micro_f1_reported": met["micro_f1"]}
    return runs


def pooled_f1(tp, np_, ng, idx):
    t, a, b = tp[idx].sum(), np_[idx].sum(), ng[idx].sum()
    p = t / a if a else 0.0
    r = t / b if b else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def one_pair(arm_seeds, ref_seeds, n_boot, seed):
    ids = next(iter(arm_seeds.values()))["ids"]
    for s in list(arm_seeds.values()) + list(ref_seeds.values()):
        if s["ids"] != ids:
            raise SystemExit("note sets differ between runs")
    n = len(ids)
    rng = np.random.default_rng(seed)
    idx_all = np.arange(n)
    draws = rng.integers(0, n, (n_boot, n))
    A, R = sorted(arm_seeds), sorted(ref_seeds)

    def per_seed_pooled(run):
        return np.array([pooled_f1(run["tp"], run["np"], run["ng"], ix) for ix in draws])
    pa = {s: per_seed_pooled(arm_seeds[s]) for s in A}
    pr = {s: per_seed_pooled(ref_seeds[s]) for s in R}
    out = {"n_notes": n, "n_boot": n_boot, "seed": seed, "arm_seeds": A, "ref_seeds": R}
    # corpus-level, seed-averaged: mean over seeds of the per-seed pooled F1, arm minus reference
    point_arm = float(np.mean([pooled_f1(arm_seeds[s]["tp"], arm_seeds[s]["np"], arm_seeds[s]["ng"], idx_all) for s in A]))
    point_ref = float(np.mean([pooled_f1(ref_seeds[s]["tp"], ref_seeds[s]["np"], ref_seeds[s]["ng"], idx_all) for s in R]))
    boots = np.mean([pa[s] for s in A], 0) - np.mean([pr[s] for s in R], 0)
    lo, hi = ci(boots)
    out["corpus_seed_avg"] = {"arm_f1": point_arm, "ref_f1": point_ref, "delta": point_arm - point_ref, "ci_lo": lo, "ci_hi": hi,
                              "p_boot_two_sided": float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))}
    # corpus-level, per matched seed pair (same seed index on both sides; the fixed-checkpoint uncertainty)
    out["corpus_per_seed_pair"] = {}
    for s in A:
        if s not in ref_seeds:
            continue
        d_point = pooled_f1(arm_seeds[s]["tp"], arm_seeds[s]["np"], arm_seeds[s]["ng"], idx_all) - \
            pooled_f1(ref_seeds[s]["tp"], ref_seeds[s]["np"], ref_seeds[s]["ng"], idx_all)
        b = pa[s] - pr[s]
        lo, hi = ci(b)
        out["corpus_per_seed_pair"][f"s{s}"] = {"delta": float(d_point), "ci_lo": lo, "ci_hi": hi}
    # per-note (the paper's estimand), same resamples, seed-averaged per note
    fa = np.mean([arm_seeds[s]["f1_note"] for s in A], 0)
    fr = np.mean([ref_seeds[s]["f1_note"] for s in R], 0)
    d = fa - fr
    b = np.array([d[ix].mean() for ix in draws])
    lo, hi = ci(b)
    out["per_note_seed_avg"] = {"delta": float(d.mean()), "ci_lo": lo, "ci_hi": hi}
    out["per_note_read_dt"] = paired_bootstrap(fr, fa)          # read_dt's call: 1,000 replicates, seed 0 -> the paper's cells
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-notes", type=int, default=150)
    ap.add_argument("--pairs", default="", help="student:arm:ref,... (default: the paper's headline pairs)")
    ap.add_argument("--all", action="store_true", help="every arm vs every reference present, per student")
    args = ap.parse_args()
    runs = load_evals(Path(args.artifacts), args.n_notes)
    print(f"evaluations read: {sum(len(v) for v in runs.values())} runs, {len(runs)} (student, arm) cells; "
          f"every metrics.json micro-F1 reproduced from predictions.jsonl")
    for (st, arm), seeds in sorted(runs.items()):
        print(f"  {st:12s} {arm:24s} seeds {sorted(seeds)}")
    if args.all:
        pairs = [(st, arm, ref) for (st, arm) in runs for (st2, ref) in runs
                 if st2 == st and ref != arm and ref in ("vanilla", "vanilla_bf16", "mech", "base")]
    elif args.pairs:
        pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    else:
        pairs = DEFAULT_PAIRS
    res = {"pairs": {}, "n_boot": args.n_boot, "seed": args.seed}
    print(f"\n{'student':10s} {'arm - ref':28s} {'per-note (paper, B=1000)':>26s} {'per-note (B=%d)' % args.n_boot:>22s} "
          f"{'corpus seed-avg':>24s} {'p':>6s}  per seed pair (corpus)")
    for st, arm, ref in pairs:
        a, r = runs.get((st, arm)), runs.get((st, ref))
        if not a or not r:
            print(f"{st:10s} {arm + ' - ' + ref:28s} missing ({'arm' if not a else 'ref'})")
            continue
        o = one_pair(a, r, args.n_boot, args.seed)
        res["pairs"][f"{st}__{arm}__vs__{ref}"] = o
        pn, pn2, c = o["per_note_read_dt"], o["per_note_seed_avg"], o["corpus_seed_avg"]
        pairs_s = " ".join(f"s{k[1:]} {v['delta']:+.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}]" for k, v in o["corpus_per_seed_pair"].items())
        print(f"{st:10s} {arm + ' - ' + ref:28s} {pn['delta']:+.3f} [{pn['ci_lo']:+.3f},{pn['ci_hi']:+.3f}]"
              f"   {pn2['delta']:+.3f} [{pn2['ci_lo']:+.3f},{pn2['ci_hi']:+.3f}]"
              f"   {c['delta']:+.3f} [{c['ci_lo']:+.3f},{c['ci_hi']:+.3f}] {c['p_boot_two_sided']:6.3f}  {pairs_s}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
