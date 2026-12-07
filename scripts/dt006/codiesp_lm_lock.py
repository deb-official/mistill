#!/usr/bin/env python3
"""DT-006 CodiEsp pilot -- the layer-matched random control's own lock (PLAN/DT-006-CODIESP.md §7, pre-registered 2026-10-31 ≈ 20:30), written
AFTER the lm pool is built and BEFORE any control training: pilot/LM_LOCK.json = the sha256 of every code file the control's training,
evaluation and read run (the pilot lock's 17 code files at the current tree -- 16 identical to the pilot lock, codiesp_transfer_read.py at its
§6b version, behaviour-identical for the defaults the comparison uses -- plus the control's own launchers, pool builder, reader and this
file) and of the lm pool; the pilot's ARTIFACTS.lock.json is recorded by hash and left untouched. codiesp_lm_train.sbatch refuses to train
and codiesp_lm_compare.py refuses to read unless this lock matches. Refuses to overwrite an existing lock.

  python scripts/dt006/codiesp_lm_lock.py --pilot $A/DT-006/codiesp/pilot --repo .
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

OWN = ["scripts/dt006/codiesp_lm_pool.py", "scripts/dt006/codiesp_lm_train.sbatch", "scripts/dt006/codiesp_lm_chain.sbatch",
       "scripts/dt006/codiesp_lm_compare.py", "scripts/dt006/codiesp_lm_lock.py"]
POOL = "DT-006/codiesp/pilot/pools_lm0/randheads_lm0.json"
RUNS = ["Qwen3-4B__mech_ce_randheads_lm0_l0.1__s0", "Qwen3-4B__mech_ce_randheads_lm0_l0.1__s1"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True); ap.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    P, repo = Path(a.pilot), Path(a.repo); out = P / "LM_LOCK.json"
    if out.exists():
        print(f"{out} exists -- not rewritten"); return 2
    A = P.parents[2]                                          # .../artifacts
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    pilot_lock = json.loads((P / "ARTIFACTS.lock.json").read_text())
    if not (A / POOL).exists():
        print(f"no lm pool at {A / POOL}: build it first (codiesp_lm_pool.py)"); return 2
    code = {f: sha(repo / f) for f in list(pilot_lock["code_sha256"]) + OWN}
    differs = [f for f, h in pilot_lock["code_sha256"].items() if code[f] != h]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    lock = {"fixed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "written_by": "scripts/dt006/codiesp_lm_lock.py", "code_commit": commit,
            "rule": "PLAN/DT-006-CODIESP.md §7, the layer-matched random control (pre-registered 2026-10-31 ≈ 20:30)",
            "runs": RUNS, "code_sha256": code, "files": {POOL: sha(A / POOL)},
            "pilot_lock_sha256": sha(P / "ARTIFACTS.lock.json"), "differs_from_pilot_lock": differs}
    out.write_text(json.dumps(lock, indent=1))
    print(f"LM_LOCK written: {len(code)} code files ({len(differs)} differ from the pilot lock: {differs}), pool {lock['files'][POOL][:16]}, commit {commit[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
