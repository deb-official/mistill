#!/usr/bin/env python3
"""DT-012 Parts P, S and I read: PLAN/DT-012-CONTROLS.md §2.3-2.5, §3, §4, as fixed before any output; committed before the read.

Quantity: own-heads normalised P2C recovery at k 40 (M4, `M6-<run>/`, the 150 test notes), per note exactly as
scripts/m4_paired.py computes it (per_note, cfg "global", min-range 1.0). Every contrast is over seed-matched pairs and
note-clustered (per note the mean of the available pairs' differences), mean with the 10,000-draw bootstrap over notes
(m4_paired --cluster-notes; the paper's statistic). Task: per-note F1, seed-averaged per note, paired bootstrap
(mistill.metrics.paired_bootstrap, 1,000 draws, seed 0), as the paper's read_dt. Helpers are the Part T reader's
(scripts/dt012/read_t.py on branch dt012t), copied verbatim, not re-implemented.

Part P (§2.3-2.5), SmolLM3-3B fp32 master weights:
  PRIMARY  fp32 MISTILL at λ* = 0.001 (the five-cell reselection's pick, run log 2026-12-16 / cd56544) seeds 0-2
           − fp32 CoT-KD (`vanilla`) seeds 0-2.  DETECTED = interval above 0.
           MEANINGFUL = detected AND point ≥ +0.10 AND every seed pair's point (mean paired difference) > 0.
  Task     MISTILL − CoT-KD micro-F1 per note; NON-INFERIOR = lower 95% bound above −0.02. Valid-answer rate per arm.
  Second.  k 8; P2 recovery at k 40; against the untrained student.  M1 and the own-trace read are not run here
           (M1 needs the supervised probe pass; the own-trace read is conditional on ≥ 50% closed reasoning, and the
           valid-answer rates printed here are the evidence for that condition).
  Beside, deciding nothing: the same contrasts for fp32 MISTILL at λ 0.003 (the pick before the grid was extended),
           so the paper can disclose both edge picks.
Part S (§3): bf16 MISTILL (`mech`, λ 0.1) − bf16 CoT-KD (`vanilla_bf16`) on SmolLM3-3B, three seed pairs, k 40 and k 8;
  reported as measured (no decision label). Task beside.
Part I (§4), each student: interaction-only (`mech_interonly_t1`) − bf16 CoT-KD and − MISTILL at k 40 and k 8; task
  interaction-only − MISTILL. SUPPORTED iff (i) − CoT-KD k40 interval above 0, (ii) − MISTILL k40 point above −0.02,
  (iii) task − MISTILL lower bound above −0.02; otherwise NOT SUPPORTED. "Point" in (ii) = the note-clustered mean.

  python scripts/dt012/read_psi.py --artifacts $A --lock <read lock> --out $A/DT-012/PSI_RESULT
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

SEEDS = (0, 1, 2)
B = 10000
SM = "SmolLM3-3B"


# ---- helpers: verbatim from scripts/dt012/read_t.py (dt012t b1a860f) ----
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
# ---- end of verbatim helpers ----


def valid_rate(evals, st, arm):
    """answer_valid_rate from each seed's test evaluation (the dir load_evals used)."""
    out = {}
    for s, e in sorted(evals.get((st, arm), {}).items()):
        m = json.loads((Path(e["dir"]) / "metrics.json").read_text())
        out[f"s{s}"] = m.get("answer_valid_rate")
    return out


def micro(evals, st, arm):
    return {f"s{s}": e["micro_f1_reported"] for s, e in sorted(evals.get((st, arm), {}).items())}


def contrast(cells, st, arm_a, arm_b, kind="P2C", k=40, label=""):
    """Flat record: a − b over seed-matched pairs, note-clustered."""
    prs = [pair(cells, f"{st}__{arm_a}__s{s}", f"{st}__{arm_b}__s{s}", kind, k) for s in SEEDS]
    c = clustered(prs)
    return {"label": label, "student": st, "a": arm_a, "b": arm_b, "kind": kind, "k": k,
            "point": c["mean"], "lo": c["ci95"][0], "hi": c["ci95"][1], "n_notes": c["n"],
            "notes_higher": c["higher"], "notes_lower": c["lower"], "sign_p": c["sign_p"],
            "per_seed_pair_points": [p["mean_delta"] for p in prs], "per_seed_pair_notes": [p["notes"] for p in prs],
            "per_seed_pair_higher_lower_p": [[p["higher"], p["lower"], p["sign_p"]] for p in prs]}


def vs_base(cells, st, arm, kind="P2C", k=40, label=""):
    prs = [pair(cells, f"{st}__{arm}__s{s}", f"{st}__base", kind, k) for s in SEEDS]
    c = clustered(prs)
    return {"label": label, "student": st, "a": arm, "b": "base", "kind": kind, "k": k,
            "point": c["mean"], "lo": c["ci95"][0], "hi": c["ci95"][1], "n_notes": c["n"],
            "per_seed_pair_points": [p["mean_delta"] for p in prs]}


def task_rec(evals, st, a, b, label):
    t = task(evals, st, a, b)
    if t is None:
        return {"label": label, "student": st, "a": a, "b": b, "point": None, "lo": None, "hi": None, "seeds": []}
    return {"label": label, "student": st, "a": a, "b": b, "point": t["delta"], "lo": t["ci95"][0], "hi": t["ci95"][1],
            "seeds": t["seeds"]}


def part_p(cells, evals, lam):
    arm = f"mech_fp32_l{lam}"
    pre = f"P.l{lam}"
    prim = contrast(cells, SM, arm, "vanilla", label=f"{pre}.primary_P2C_k40")
    det = prim["lo"] is not None and prim["lo"] > 0
    mean = det and prim["point"] >= 0.10 and all(x is not None and x > 0 for x in prim["per_seed_pair_points"])
    tk = task_rec(evals, SM, arm, "vanilla", f"{pre}.task_f1")
    ni = tk["lo"] is not None and tk["lo"] > -0.02
    return {"arm": arm,
            "primary": prim, "detected": bool(det), "meaningful": bool(mean),
            "task": tk, "task_noninferior_m0.02": bool(ni),
            "valid_answer_rate": {"mistill": valid_rate(evals, SM, arm), "cotkd": valid_rate(evals, SM, "vanilla")},
            "micro_f1": {"mistill": micro(evals, SM, arm), "cotkd": micro(evals, SM, "vanilla")},
            "secondary": {"P2C_k8": contrast(cells, SM, arm, "vanilla", "P2C", 8, f"{pre}.P2C_k8"),
                          "P2_k40": contrast(cells, SM, arm, "vanilla", "P2", 40, f"{pre}.P2_k40"),
                          "mistill_vs_untrained": vs_base(cells, SM, arm, label=f"{pre}.mistill_minus_base"),
                          "cotkd_vs_untrained": vs_base(cells, SM, "vanilla", label=f"{pre}.cotkd_minus_base"),
                          "M1": "not run (needs the supervised probe pass)",
                          "own_trace": "not run (conditional on >= 50% closed reasoning; see valid_answer_rate)"}}


def part_s(cells, evals):
    return {"k40": contrast(cells, SM, "mech", "vanilla_bf16", "P2C", 40, "S.P2C_k40"),
            "k8": contrast(cells, SM, "mech", "vanilla_bf16", "P2C", 8, "S.P2C_k8"),
            "task": task_rec(evals, SM, "mech", "vanilla_bf16", "S.task_f1"),
            "valid_answer_rate": {"mistill": valid_rate(evals, SM, "mech"), "cotkd": valid_rate(evals, SM, "vanilla_bf16")}}


def part_i(cells, evals, st):
    io = "mech_interonly_t1"
    t = f"I.{st}"
    r = {"vs_cotkd_k40": contrast(cells, st, io, "vanilla_bf16", "P2C", 40, f"{t}.io_minus_cotkd_k40"),
         "vs_cotkd_k8": contrast(cells, st, io, "vanilla_bf16", "P2C", 8, f"{t}.io_minus_cotkd_k8"),
         "vs_mistill_k40": contrast(cells, st, io, "mech", "P2C", 40, f"{t}.io_minus_mistill_k40"),
         "vs_mistill_k8": contrast(cells, st, io, "mech", "P2C", 8, f"{t}.io_minus_mistill_k8"),
         "mistill_vs_cotkd_k40": contrast(cells, st, "mech", "vanilla_bf16", "P2C", 40, f"{t}.mistill_minus_cotkd_k40"),
         "task_vs_mistill": task_rec(evals, st, io, "mech", f"{t}.task_io_minus_mistill"),
         "task_vs_cotkd": task_rec(evals, st, io, "vanilla_bf16", f"{t}.task_io_minus_cotkd"),
         "valid_answer_rate": {"interonly": valid_rate(evals, st, io), "mistill": valid_rate(evals, st, "mech")}}
    c1 = r["vs_cotkd_k40"]["lo"] is not None and r["vs_cotkd_k40"]["lo"] > 0
    c2 = r["vs_mistill_k40"]["point"] is not None and r["vs_mistill_k40"]["point"] > -0.02
    c3 = r["task_vs_mistill"]["lo"] is not None and r["task_vs_mistill"]["lo"] > -0.02
    r["conditions"] = {"io_minus_cotkd_k40_interval_above_0": bool(c1), "io_minus_mistill_k40_point_above_-0.02": bool(c2),
                       "task_io_minus_mistill_lower_above_-0.02": bool(c3)}
    r["reading"] = "supported" if (c1 and c2 and c3) else "not supported"
    return r


def f(x, d=4):
    return "-" if x is None else f"{x:+.{d}f}"


def row(c):
    return f"{f(c['point'])} [{f(c['lo'])}, {f(c['hi'])}] (n {c.get('n_notes', '-')}; pairs {' / '.join(f(x, 3) for x in c['per_seed_pair_points'])})"


def trow(t):
    return f"{f(t['point'])} [{f(t['lo'])}, {f(t['hi'])}] (seeds {t['seeds']})"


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
    res = {"rule": "PLAN/DT-012-CONTROLS.md §2.3-2.5 (P, λ* 0.001), §3 (S), §4 (I); λ 0.003 beside", "lock": a.lock,
           "P": part_p(cells, evals, "0.001"), "P_beside_l0.003": part_p(cells, evals, "0.003"),
           "S": part_s(cells, evals),
           "I": {st: part_i(cells, evals, st) for st in (SM, "Qwen3-4B")}}
    for lam in ("P", "P_beside_l0.003"):
        assert res[lam]["task"]["seeds"] == [0, 1, 2], f"{lam}: task seeds {res[lam]['task']['seeds']}"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    L = []
    for key, name in (("P", "Part P (fp32, λ* 0.001) PRIMARY"), ("P_beside_l0.003", "Part P beside (fp32, λ 0.003)")):
        p = res[key]
        L += [f"## {name}", f"- MISTILL − CoT-KD P2C k40: {row(p['primary'])}; detected {p['detected']}; MEANINGFUL {p['meaningful']}",
              f"- task: {trow(p['task'])}; non-inferior (−0.02) {p['task_noninferior_m0.02']}",
              f"- k8: {row(p['secondary']['P2C_k8'])}", f"- P2 k40: {row(p['secondary']['P2_k40'])}",
              f"- MISTILL − untrained: {row(p['secondary']['mistill_vs_untrained'])}",
              f"- valid-answer rate: {p['valid_answer_rate']}", f"- micro-F1: {p['micro_f1']}", ""]
    s = res["S"]
    L += ["## Part S (bf16, SmolLM3-3B, three seeds)", f"- MISTILL − CoT-KD k40: {row(s['k40'])}", f"- k8: {row(s['k8'])}",
          f"- task: {trow(s['task'])}", f"- valid-answer rate: {s['valid_answer_rate']}", ""]
    for st, r in res["I"].items():
        L += [f"## Part I {st}: {r['reading'].upper()}", f"- io − CoT-KD k40: {row(r['vs_cotkd_k40'])}",
              f"- io − CoT-KD k8: {row(r['vs_cotkd_k8'])}", f"- io − MISTILL k40: {row(r['vs_mistill_k40'])}",
              f"- io − MISTILL k8: {row(r['vs_mistill_k8'])}", f"- task io − MISTILL: {trow(r['task_vs_mistill'])}",
              f"- task io − CoT-KD: {trow(r['task_vs_cotkd'])}", f"- conditions: {r['conditions']}",
              f"- valid-answer rate: {r['valid_answer_rate']}", ""]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
