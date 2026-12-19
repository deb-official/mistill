#!/usr/bin/env python3
"""DT-013 read: PLAN/DT-013-MCD.md §5, as fixed before any stage-2 output; committed before the read.

Statistic (§5, DT-012's): own-heads normalised P2C recovery at k 40 (M4, `M6-<run>/`, 150 test notes), per note exactly as
scripts/m4_paired.py computes it, seed-matched pairs, note-clustered (per note the mean of the available pairs'
differences), mean with the 10,000-draw bootstrap over notes. Task non-inferiority: lower 95% bound of the per-note
bootstrap of F1 (seed-averaged per note; mistill.metrics.paired_bootstrap, 1,000 draws, seed 0, as read_dt) above −0.02.

§5.1 arm 1 (PRIMARY), Qwen3-4B, seeds 0-2:
  (a) cotkd_mcd − vanilla_bf16: "MCD installs the mechanism on our instrument" = interval above 0.
  (b) mech − cotkd_mcd: "MISTILL ahead of MCD" = interval above 0 AND every seed pair's point > 0.
  Task: cotkd_mcd − vanilla_bf16 non-inferior at −0.02; valid-answer rate reported. Secondaries: k 8; P2 k 40.
  Sensitivity (§5.3): cotkd_mcd_lenmatched__s0 − vanilla_bf16__s0 and mech__s0 − cotkd_mcd_lenmatched__s0 (one pair).
§5.2 arm 2: mcd_events__s0 − vanilla_bf16__s0, one pair; detected = interval above 0 (seed 0 only either way here).
§5.4 arm 3: mech_mcd__s0 − mech__s0 ("adds" = interval above 0; "does not interfere" = point ≥ −0.02) and
  mech_mcd__s0 − cotkd_mcd__s0; task non-inferiority against MISTILL.
§5.5 guards: mcd_none = 0 in every logged training record of every MCD cell; stage-1 transcoders' final normalised MSE
  below their first-step value (each side, each transcoder).

  python scripts/dt013/read_dt013.py --artifacts $A --lock <read lock> --out $A/DT-013/RESULT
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

ST = "Qwen3-4B"
B = 10000
MCD_CELLS = ["cotkd_mcd__s0", "cotkd_mcd__s1", "cotkd_mcd__s2", "cotkd_mcd_lenmatched__s0", "mcd_events__s0", "mech_mcd__s0"]


def boot_mean_ci(x, seed=0):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], "n": int(len(x))}


def contrast(art, pairs, kind="P2C", k=40):
    cache = {}
    def pn(run):
        if run not in cache:
            d = art / f"M6-{ST}__{run}"
            if not (d / "faithfulness2.json").exists():
                raise SystemExit(f"missing M6 cell: {d}")
            cache[run] = per_note(d, kind, k, "global", 1.0)
        return cache[run]
    by, per = defaultdict(list), []
    for a, b in pairs:
        pa, pb = pn(a), pn(b); sh = sorted(set(pa) & set(pb)); d = [pa[n] - pb[n] for n in sh]
        w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
        per.append({"a": a, "b": b, "notes": len(sh), "mean_delta": float(np.mean(d)), "higher": w, "lower": l,
                    "sign_p": sign_p(max(w, l), w + l) if (w + l) else 1.0})
        for n, x in zip(sh, d):
            by[n].append(x)
    cl = [float(np.mean(v)) for v in by.values()]
    r = boot_mean_ci(cl); r["per_pair"] = per
    r["interval_above_0"] = r["ci95"][0] > 0
    return r


def task(evals, arm_a, arm_b, seeds):
    A, Bm = evals[(ST, arm_a)], evals[(ST, arm_b)]
    ids = A[seeds[0]]["ids"]
    for s in seeds:
        assert A[s]["ids"] == ids and Bm[s]["ids"] == ids, "note order differs"
    fa = np.mean([A[s]["f1_note"] for s in seeds], axis=0); fb = np.mean([Bm[s]["f1_note"] for s in seeds], axis=0)
    r = paired_bootstrap(fb, fa, n_boot=1000, seed=0)
    return {"seeds": seeds, "delta": r["delta"], "ci95": [r["ci_lo"], r["ci_hi"]], "non_inferior_at_-0.02": r["ci_lo"] > -0.02}


def valid(art, run):
    f = art / "DT-001" / "eval" / f"{ST}__{run}" / "metrics.json"
    return json.loads(f.read_text()).get("answer_valid_rate") if f.exists() else None


def guards(art):
    g = {"mcd_none": {}, "stage1": {}}
    for c in MCD_CELLS:
        recs = [json.loads(l) for l in (art / "DT-001" / "runs" / f"{ST}__{c}" / "metrics.jsonl").read_text().splitlines() if l.strip()]
        vals = [r["mcd_none"] for r in recs if "mcd_none" in r]
        g["mcd_none"][c] = {"records": len(vals), "max": max(vals) if vals else None, "ok": bool(vals) and max(vals) == 0}
    for side in ("teacher", "student"):
        f = art / "DT-013" / "mcd_stage1" / ST / f"metrics_{side}.jsonl"
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        for tc in ("first", "last"):
            a, z = recs[0][f"{tc}_mse_loss"], recs[-1][f"{tc}_mse_loss"]
            g["stage1"][f"{side}_{tc}"] = {"first_step": a, "final": z, "records": len(recs), "ok": z < a}
    g["all_ok"] = all(v["ok"] for v in g["mcd_none"].values()) and all(v["ok"] for v in g["stage1"].values())
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--lock", required=True)
    ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    art = Path(a.artifacts); evals = load_evals(art, 150); S = [0, 1, 2]
    pa = [(f"cotkd_mcd__s{s}", f"vanilla_bf16__s{s}") for s in S]
    pb = [(f"mech__s{s}", f"cotkd_mcd__s{s}") for s in S]
    arm1 = {"a_cotkd_mcd_minus_cotkd": contrast(art, pa), "b_mistill_minus_cotkd_mcd": contrast(art, pb)}
    arm1["mcd_installs"] = arm1["a_cotkd_mcd_minus_cotkd"]["interval_above_0"]
    arm1["mistill_ahead"] = arm1["b_mistill_minus_cotkd_mcd"]["interval_above_0"] and all(
        p["mean_delta"] > 0 for p in arm1["b_mistill_minus_cotkd_mcd"]["per_pair"])
    arm1["task_cotkd_mcd_minus_cotkd"] = task(evals, "cotkd_mcd", "vanilla_bf16", S)
    arm1["valid_answer_rate"] = {f"cotkd_mcd__s{s}": valid(art, f"cotkd_mcd__s{s}") for s in S} | {
        f"vanilla_bf16__s{s}": valid(art, f"vanilla_bf16__s{s}") for s in S}
    arm1["secondary"] = {"k8_a": contrast(art, pa, "P2C", 8), "k8_b": contrast(art, pb, "P2C", 8),
                         "P2_k40_a": contrast(art, pa, "P2", 40), "P2_k40_b": contrast(art, pb, "P2", 40)}
    arm1["lenmatched_sensitivity"] = {"lenmatched_minus_cotkd": contrast(art, [("cotkd_mcd_lenmatched__s0", "vanilla_bf16__s0")]),
                                      "mistill_minus_lenmatched": contrast(art, [("mech__s0", "cotkd_mcd_lenmatched__s0")]),
                                      "task_lenmatched_minus_cotkd": task(evals, "cotkd_mcd_lenmatched", "vanilla_bf16", [0])}
    arm2 = {"events_minus_cotkd": contrast(art, [("mcd_events__s0", "vanilla_bf16__s0")])}
    arm2["detected"] = arm2["events_minus_cotkd"]["interval_above_0"]
    arm2["task_events_minus_cotkd"] = task(evals, "mcd_events", "vanilla_bf16", [0])
    arm3 = {"mech_mcd_minus_mistill": contrast(art, [("mech_mcd__s0", "mech__s0")]),
            "mech_mcd_minus_cotkd_mcd": contrast(art, [("mech_mcd__s0", "cotkd_mcd__s0")])}
    arm3["adds_to_mistill"] = arm3["mech_mcd_minus_mistill"]["interval_above_0"]
    arm3["does_not_interfere"] = arm3["mech_mcd_minus_mistill"]["mean"] >= -0.02
    arm3["task_mech_mcd_minus_mistill"] = task(evals, "mech_mcd", "mech", [0])
    res = {"rule": "PLAN/DT-013-MCD.md §5", "lock": a.lock, "arm1": arm1, "arm2": arm2, "arm3": arm3, "guards": guards(art)}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    f = lambda r: f"{r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
    t = lambda r: f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
    lines = [f"arm1 (a) CoT-KD+MCD − CoT-KD: {f(arm1['a_cotkd_mcd_minus_cotkd'])}  installs={arm1['mcd_installs']}",
             f"arm1 (b) MISTILL − CoT-KD+MCD: {f(arm1['b_mistill_minus_cotkd_mcd'])}  ahead={arm1['mistill_ahead']}",
             f"arm1 task CoT-KD+MCD − CoT-KD: {t(arm1['task_cotkd_mcd_minus_cotkd'])}",
             f"lenmatched − CoT-KD (s0): {f(arm1['lenmatched_sensitivity']['lenmatched_minus_cotkd'])}",
             f"arm2 events − CoT-KD (s0): {f(arm2['events_minus_cotkd'])}  detected={arm2['detected']}",
             f"arm3 MISTILL+MCD − MISTILL (s0): {f(arm3['mech_mcd_minus_mistill'])}  adds={arm3['adds_to_mistill']} no_interference={arm3['does_not_interfere']}",
             f"arm3 task − MISTILL: {t(arm3['task_mech_mcd_minus_mistill'])}",
             f"guards all ok: {res['guards']['all_ok']}"]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
