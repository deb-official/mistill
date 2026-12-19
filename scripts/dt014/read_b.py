#!/usr/bin/env python3
"""DT-014 run B read (PLAN/DT-014-R2-RUNS.md §B.3, fixed before any test output of the new cells exists). Runs only after
select_b.py wrote the selection and the read lock names it.

  Read (seed 0, test, 150 notes): the selected arm - fp32 CoT-KD s0, own-heads normalised P2C recovery at k 40 (M6-<run>/,
  heads ranked on the 100 validation traces), paired per note, 10,000-draw note bootstrap; k 8 beside. Task: per-note F1,
  paired bootstrap (1,000 draws, seed 0); non-inferior = lower 95% bound above -0.02.
  Outcome (PLAN §B.3):
    NO_PICK              no arm met the validation task constraint
    SAME_AS_EXISTING     pick 0.001 = the existing lambda* (DT-012 A1): its three-seed result stands, nothing new
    ALREADY_READ         pick 0.003: its test read exists (DT-012 PSI, +0.064 at three seeds; seen 2026-12-19), so no
                         fresh read; it is below +0.10, so nothing is trained
    FAVOURABLE           interior pick (0.01 or 0.03) with test gain >= +0.10, interval above 0, task non-inferior
                         -> seeds 1-2 at that lambda are RECOMMENDED (the lead / author decide; nothing is launched here)
    EDGE                 pick 0.1 (the grid's upper edge): the same numbers are reported; seeds 1-2 only on the author's decision
    UNFAVOURABLE         an interior pick that fails any FAVOURABLE condition
  Beside, deciding nothing: the descriptive curve, every lambda's seed-0 test contrasts (k 40, k 8, task, valid rate).

  python scripts/dt014/read_b.py --artifacts <tree>/artifacts --selection <tree>/artifacts/DT-014/B_SELECTION.json \
      --lock <read lock> --out <tree>/artifacts/DT-014/B_RESULT
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
from read_a import own, task  # noqa: E402  (same statistics as run A)
from read_psi import Cells  # noqa: E402
from boot_corpus_f1 import load_evals  # noqa: E402

LAMBDAS = ("0.001", "0.003", "0.01", "0.03", "0.1")
ST, COT = "SmolLM3-3B", "vanilla"


def cell(cells, evals, l):
    a = f"mech_fp32_l{l}"
    r = {"lambda": l, "P2C_k40": own(cells, f"{ST}__{a}__s0", f"{ST}__{COT}__s0"),
         "P2C_k8": own(cells, f"{ST}__{a}__s0", f"{ST}__{COT}__s0", "P2C", 8),
         "task": task(evals, ST, a, 0, COT, 0)}
    r["task"]["noninferior_m0.02"] = bool(r["task"]["lo"] > -0.02)
    m = json.loads((Path(evals[(ST, a)][0]["dir"]) / "metrics.json").read_text())
    r["valid_answer_rate"] = m.get("answer_valid_rate")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--selection", required=True)
    ap.add_argument("--lock", required=True); ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    lock = json.loads(Path(a.lock).read_text())
    if str(Path(a.selection).resolve()) not in json.dumps(lock):
        raise SystemExit("the read lock does not name the selection file")
    sel = json.loads(Path(a.selection).read_text())
    art = Path(a.artifacts); cells, evals = Cells(art), load_evals(art, 150)
    curve = {l: cell(cells, evals, l) for l in LAMBDAS}
    p = sel["pick"]
    if p is None:
        outcome = "NO_PICK"
    elif p == "0.001":
        outcome = "SAME_AS_EXISTING"
    elif p == "0.003":
        outcome = "ALREADY_READ"
    else:
        c = curve[p]
        fav = c["P2C_k40"]["point"] >= 0.10 and c["P2C_k40"]["lo"] > 0 and c["task"]["noninferior_m0.02"]
        outcome = "EDGE" if p == "0.1" else ("FAVOURABLE" if fav else "UNFAVOURABLE")
        if p == "0.1":
            curve[p]["edge_meets_favourable_numbers"] = bool(fav)
    res = {"rule": "PLAN/DT-014-R2-RUNS.md §B.3", "lock": a.lock, "selection": a.selection, "pick": p,
           "outcome": outcome, "recommend_seeds_1_2": outcome == "FAVOURABLE", "curve_seed0_test": curve,
           "note": "lambda 0.001 / 0.003 test contrasts were read before this rule (DT-012 PSI, 2026-12-19); "
                   "0.01 / 0.03 / 0.1 are fresh reads"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
