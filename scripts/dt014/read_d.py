#!/usr/bin/env python3
"""DT-014 run D (PLAN/DT-014-R2-RUNS.md §D, fixed before either chain runs): does the best task baseline already carry
MISTILL's own-heads property? Qwen3-4B OPD s0 and DistiLLM-2 s0, own-heads chain (HD-S on the 100 validation traces, M4 on
the 150 test notes at k 8 / 40), each compared PAIRED PER NOTE with its precision-matched CoT-KD and MISTILL.

  Precision match (from the dumped configs, PLAN §D.1):
    OPD s0        bf16 weights, no fp32 master (TRL, model_init dtype bfloat16)  ->  bf16 CoT-KD  Qwen3-4B__vanilla_bf16__s{0,1,2}
                                                                                     bf16 MISTILL Qwen3-4B__mech__s{0,1,2}           (lambda 0.1)
    DistiLLM-2 s0 fp32 master weights                                            ->  fp32 CoT-KD  Qwen3-4B__vanilla__s{0,1,2}
                                                                                     fp32 MISTILL Qwen3-4B__mech_fp32_l0.01__s{0,1,2} (lambda 0.01, its pick)
  PRIMARY per arm X: X - CoT-KD and MISTILL - X at P2C k 40, X's one seed against the reference's three seeds, note-clustered
  (per note the mean of X - ref_s over s = 0, 1, 2), mean with the 10,000-draw note bootstrap; the s0-only pair beside.
  Reading per arm:
    CARRIES   X - CoT-KD interval above 0 AND X - MISTILL point >= -0.02   (the baseline reaches MISTILL's level)
    PARTIAL   X - CoT-KD interval above 0 AND MISTILL - X interval above 0
    NONE      X - CoT-KD interval includes 0 or lies below it
    otherwise reported cell by cell (MIXED)
  Secondary: k 8; P2 at k 40; X - untrained Qwen3-4B (M6-Qwen3-4B__base) where that cell exists.

  Explorer (where the OPD / DistiLLM-2 weights and chains are):   read_d.py dump --artifacts <explorer tree>/artifacts --out d_dump.json
  AICR (references):  read_d.py read --artifacts <tree>/artifacts --dump d_dump.json --lock <read lock> --out <tree>/artifacts/DT-014/D_RESULT
The dump holds per-note numbers keyed by example id (no text), so it may be copied between clusters.
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "dt012"))
from m4_paired import per_note  # noqa: E402
from read_psi import boot_mean_ci  # noqa: E402
from read_mech import sign_p  # noqa: E402

ST = "Qwen3-4B"
ARMS = {"opd": {"cotkd": "vanilla_bf16", "mistill": "mech", "precision": "bf16"},
        "distillm2": {"cotkd": "vanilla", "mistill": "mech_fp32_l0.01", "precision": "fp32"}}
QUANT = (("P2C", 40), ("P2C", 8), ("P2", 40))


def q(kind, k):
    return f"{kind}_k{k}"


def cells(art, run):
    d = Path(art) / f"M6-{run}"
    if not (d / "faithfulness2.json").exists():
        raise SystemExit(f"missing M6 cell (chain not finished): {d}")
    return {q(kind, k): per_note(d, kind, k, "global", 1.0) for kind, k in QUANT}


def contrast(x, refs, sign=+1):
    """sign +1: x - mean_s(ref_s) per note; -1: mean_s(ref_s) - x. Note-clustered over the references' seeds."""
    by = {}
    for r in refs:
        for n in set(x) & set(r):
            by.setdefault(n, []).append(sign * (x[n] - r[n]))
    cl = [float(np.mean(v)) for v in by.values()]
    ci = boot_mean_ci(cl)
    w, l = sum(v > 0 for v in cl), sum(v < 0 for v in cl)
    return {"point": ci["mean"], "lo": ci["ci95"][0], "hi": ci["ci95"][1], "n_notes": ci["n"], "higher": w, "lower": l,
            "sign_p": sign_p(max(w, l), w + l) if (w + l) else 1.0}


def reading(vs_cot, mist_minus_x):
    above = vs_cot["lo"] > 0
    if not above:
        return "NONE" if vs_cot["lo"] <= 0 else "MIXED"
    if -mist_minus_x["point"] >= -0.02:
        return "CARRIES"
    if mist_minus_x["lo"] > 0:
        return "PARTIAL"
    return "MIXED"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump"); d.add_argument("--artifacts", required=True); d.add_argument("--out", required=True)
    r = sub.add_parser("read"); r.add_argument("--artifacts", required=True); r.add_argument("--dump", required=True)
    r.add_argument("--lock", required=True); r.add_argument("--repo", default=str(HERE.parents[2])); r.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "dump":
        res = {arm: cells(a.artifacts, f"{ST}__{arm}__s0") for arm in ARMS}
        Path(a.out).write_text(json.dumps(res, indent=1))
        print({arm: {k: len(v) for k, v in c.items()} for arm, c in res.items()})
        return
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    dump = json.loads(Path(a.dump).read_text())
    res = {"rule": "PLAN/DT-014-R2-RUNS.md §D.3", "lock": a.lock, "arms": {}}
    base = None
    if (Path(a.artifacts) / f"M6-{ST}__base" / "faithfulness2.json").exists():
        base = cells(a.artifacts, f"{ST}__base")
    for arm, m in ARMS.items():
        x = dump[arm]
        cot = [cells(a.artifacts, f"{ST}__{m['cotkd']}__s{s}") for s in (0, 1, 2)]
        mis = [cells(a.artifacts, f"{ST}__{m['mistill']}__s{s}") for s in (0, 1, 2)]
        rr = {"precision": m["precision"], "cotkd": m["cotkd"], "mistill": m["mistill"]}
        for kind, k in QUANT:
            Q = q(kind, k)
            rr[Q] = {"x_minus_cotkd": contrast(x[Q], [c[Q] for c in cot]),
                     "mistill_minus_x": contrast(x[Q], [c[Q] for c in mis], -1),
                     "x_minus_cotkd_s0": contrast(x[Q], [cot[0][Q]]),
                     "mistill_s0_minus_x": contrast(x[Q], [mis[0][Q]], -1)}
            if base is not None:
                rr[Q]["x_minus_untrained"] = contrast(x[Q], [base[Q]])
        rr["reading"] = reading(rr["P2C_k40"]["x_minus_cotkd"], rr["P2C_k40"]["mistill_minus_x"])
        res["arms"][arm] = rr
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
