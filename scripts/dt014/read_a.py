#!/usr/bin/env python3
"""DT-014 run A read (PLAN/DT-014-R2-RUNS.md §A.3, fixed before any corrected cell exists): does the target-key fix move the
headline? Per student (SmolLM3-3B, Qwen3-4B), bf16, seed 0.

  Corrected cell  <st>__mech_keyfix__s0  (the s0 recipe with --target-key nearmiss)
  Original cell   <st>__mech__s0         (legacy key)
  PRIMARY own-heads: D_own = corrected - original, normalised P2C recovery at k 40 (M6-<run>/, 150 test notes), paired per
           note (scripts/m4_paired.per_note, cfg global, min-range 1.0), mean with the 10,000-draw note bootstrap.
           eps_own = the largest |paired mean difference| between two existing MISTILL seeds (s0-s1, s0-s2, s1-s2): the
           seed-to-seed spread of the same recipe under the legacy key.
           MOVED  = the 95% interval of D_own excludes 0 AND |D_own| > eps_own  (MOVED_UP / MOVED_DOWN by its sign);
           otherwise NOT_MOVED.
  PRIMARY task: D_task = corrected - original per-note F1 (mistill.metrics.paired_bootstrap, 1,000 draws, seed 0);
           eps_task = the largest |mean per-note F1 difference| between two existing MISTILL seeds; same MOVED rule.
           Beside: non-inferiority to bf16 CoT-KD s0 (lower 95% bound of corrected - CoT-KD above -0.02), and the original's.
  Secondary (reported, decide nothing): k 8; P2 at k 40; the corrected cell's gain over bf16 CoT-KD s0 beside the three
           existing seed-pair gains; SmolLM3-3B only: corrected - PC-T (SmolLM3-3B__mech_pctrain_t1__s0, legacy key at the
           current code, DT-010) and PC-T - original (rerun noise), which separate the fix from code drift / GPU nondeterminism.
  Amendment 1 (2026-12-19, lead; before any lock): Qwen3-4B has a legacy-key control at the current code,
           Qwen3-4B__mech_pctrain_t1__s0. A Qwen3-4B primary counts as MOVED only if corrected - original AND
           corrected - control both pass the MOVED rule (same eps, same sign); control - original is reported beside.
  A MOVES iff any PRIMARY (own-heads or task, either student) is MOVED. What follows is PLAN §A.3's table.

  python scripts/dt014/read_a.py --artifacts <tree>/artifacts --preview --out <dir>/A_PREVIEW      # eps only; no corrected cell
  python scripts/dt014/read_a.py --artifacts <tree>/artifacts --lock <read lock> --out <tree>/artifacts/DT-014/A_RESULT
"""
from __future__ import annotations

import argparse, itertools, json, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "dt012"))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from read_psi import Cells, pair, boot_mean_ci  # noqa: E402  (the DT-012 reader's helpers: the paper's statistics)
from boot_corpus_f1 import load_evals  # noqa: E402
from mistill.metrics import paired_bootstrap  # noqa: E402

STUDENTS = ("SmolLM3-3B", "Qwen3-4B")
FIX, ORIG, COT, PCT = "mech_keyfix", "mech", "vanilla_bf16", "mech_pctrain_t1"
CONTROLLED = ("Qwen3-4B",)                                  # amendment 1


def own(cells, a, b, kind="P2C", k=40):
    p = pair(cells, a, b, kind, k)
    ci = boot_mean_ci(list(p["_d"].values()))
    return {"a": a, "b": b, "kind": kind, "k": k, "point": p["mean_delta"], "lo": ci["ci95"][0], "hi": ci["ci95"][1],
            "notes": p["notes"], "higher": p["higher"], "lower": p["lower"], "sign_p": p["sign_p"]}


def eps_own(cells, st, kind="P2C", k=40):
    vals = {f"s{i}-s{j}": pair(cells, f"{st}__{ORIG}__s{i}", f"{st}__{ORIG}__s{j}", kind, k)["mean_delta"]
            for i, j in itertools.combinations((0, 1, 2), 2)}
    return {"pairs": vals, "eps": max(abs(v) for v in vals.values())}


def f1(evals, st, arm, s):
    e = evals.get((st, arm), {}).get(s)
    if e is None:
        raise SystemExit(f"missing test evaluation {st}__{arm}__s{s}")
    return e["ids"], e["f1_note"]


def task(evals, st, a, sa, b, sb):
    ia, fa = f1(evals, st, a, sa); ib, fb = f1(evals, st, b, sb)
    assert ia == ib, "note order differs"
    r = paired_bootstrap(fb, fa, n_boot=1000, seed=0)            # delta = fa - fb
    return {"a": f"{a}__s{sa}", "b": f"{b}__s{sb}", "point": r["delta"], "lo": r["ci_lo"], "hi": r["ci_hi"]}


def eps_task(evals, st):
    vals = {}
    for i, j in itertools.combinations((0, 1, 2), 2):
        _, fi = f1(evals, st, ORIG, i); _, fj = f1(evals, st, ORIG, j)
        vals[f"s{i}-s{j}"] = float(np.mean(fi) - np.mean(fj))
    return {"pairs": vals, "eps": max(abs(v) for v in vals.values())}


def moved(d, eps):
    if d["point"] is None:
        return "MISSING"
    if (d["lo"] > 0 or d["hi"] < 0) and abs(d["point"]) > eps:
        return "MOVED_UP" if d["point"] > 0 else "MOVED_DOWN"
    return "NOT_MOVED"


def student(cells, evals, st, preview):
    r = {"eps_own_P2C_k40": eps_own(cells, st), "eps_own_P2C_k8": eps_own(cells, st, "P2C", 8),
         "eps_task": eps_task(evals, st),
         "existing_gains_P2C_k40": {f"s{s}": pair(cells, f"{st}__{ORIG}__s{s}", f"{st}__{COT}__s{s}")["mean_delta"] for s in (0, 1, 2)},
         "original_noninferior": task(evals, st, ORIG, 0, COT, 0)}
    if st == "SmolLM3-3B":
        r["pct_minus_original_P2C_k40"] = own(cells, f"{st}__{PCT}__s0", f"{st}__{ORIG}__s0")
    if preview:
        return r
    fx, og = f"{st}__{FIX}__s0", f"{st}__{ORIG}__s0"
    r["D_own_P2C_k40"] = own(cells, fx, og)
    r["D_task"] = task(evals, st, FIX, 0, ORIG, 0)
    r["outcome_own"] = moved(r["D_own_P2C_k40"], r["eps_own_P2C_k40"]["eps"])
    r["outcome_task"] = moved(r["D_task"], r["eps_task"]["eps"])
    r["secondary"] = {"D_own_P2C_k8": own(cells, fx, og, "P2C", 8), "outcome_k8": None,
                      "D_own_P2_k40": own(cells, fx, og, "P2", 40),
                      "corrected_gain_P2C_k40": pair(cells, fx, f"{st}__{COT}__s0")["mean_delta"],
                      "corrected_noninferior": task(evals, st, FIX, 0, COT, 0)}
    r["secondary"]["outcome_k8"] = moved(r["secondary"]["D_own_P2C_k8"], r["eps_own_P2C_k8"]["eps"])
    r["secondary"]["corrected_noninferior"]["noninferior_m0.02"] = bool(r["secondary"]["corrected_noninferior"]["lo"] > -0.02)
    if st == "SmolLM3-3B":
        r["secondary"]["corrected_minus_pct_P2C_k40"] = own(cells, fx, f"{st}__{PCT}__s0")
    if st in CONTROLLED:                                   # amendment 1: the control must be passed too
        ct = f"{st}__{PCT}__s0"
        r["control"] = {"D_own_vs_control": own(cells, fx, ct), "D_task_vs_control": task(evals, st, FIX, 0, PCT, 0),
                        "control_minus_original_own": own(cells, ct, og), "control_minus_original_task": task(evals, st, PCT, 0, ORIG, 0)}
        r["control"]["outcome_own_vs_control"] = moved(r["control"]["D_own_vs_control"], r["eps_own_P2C_k40"]["eps"])
        r["control"]["outcome_task_vs_control"] = moved(r["control"]["D_task_vs_control"], r["eps_task"]["eps"])
        r["outcome_own_uncontrolled"], r["outcome_task_uncontrolled"] = r["outcome_own"], r["outcome_task"]
        r["outcome_own"] = both(r["outcome_own"], r["control"]["outcome_own_vs_control"])
        r["outcome_task"] = both(r["outcome_task"], r["control"]["outcome_task_vs_control"])
    return r


def both(vs_original, vs_control):
    """Amendment 1: MOVED only when the move against the original also holds against the legacy-key control, same sign."""
    if "MISSING" in (vs_original, vs_control):
        return "MISSING"
    if vs_original.startswith("MOVED") and vs_original == vs_control:
        return vs_original
    return "NOT_MOVED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lock", default=""); ap.add_argument("--repo", default=str(HERE.parents[2]))
    ap.add_argument("--preview", action="store_true", help="the seed-spread thresholds only, from existing cells (no corrected cell)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    if not a.preview:
        if not a.lock:
            raise SystemExit("the read needs --lock")
        subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    art = Path(a.artifacts)
    cells, evals = Cells(art), load_evals(art, 150)
    res = {"rule": "PLAN/DT-014-R2-RUNS.md §A.3", "preview": a.preview, "lock": a.lock,
           "students": {st: student(cells, evals, st, a.preview) for st in STUDENTS}}
    if not a.preview:
        outs = [res["students"][st][q] for st in STUDENTS for q in ("outcome_own", "outcome_task")]
        res["A_MOVES"] = any(o.startswith("MOVED") for o in outs)
        res["any_missing"] = any(o == "MISSING" for o in outs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
