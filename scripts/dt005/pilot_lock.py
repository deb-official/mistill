#!/usr/bin/env python3
"""DT-005 programming pilot LOCK (the author's gate 3, 2026-10-28; record §6.5), written after the preparation and the reliability test and
before any comparative training: pilot/ARTIFACTS.lock.json (what pilot_train.sbatch refuses to train without: the trainer's and the
launcher's sha256; the pools, the no-event list, the mech config, the target listings, the shared traces' PACK.json and the training
manifest) and pilot/PILOT_LOCK.md (the objective as implemented, the pools and the random pool's overlap with the MISTILL pool, the data,
the recipe, the evaluation, the frozen analysis, the hardware / software, the exact-resume verdict, and the decision thresholds, which the
author fixes before any pilot outcome).
  python scripts/dt005/pilot_lock.py --artifacts $D/artifacts --data $D/data --reliability $A/DT-005/pilot/reliability/<device>
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# the trainer and its launcher (pilot_train.sbatch checks these two at every segment), then the evaluation and the frozen comparison
# (pilot_compare.py refuses to run if any of them differs from the lock): fixed before any comparative training
CODE = ("scripts/train_student.py", "scripts/dt005/pilot_train.sbatch", "scripts/dt005/pilot_chain.sbatch", "scripts/dt005/pilot_eval.sbatch",
        "scripts/dt005/pilot_compare.py", "scripts/attribute_heads.py", "scripts/read_attribution.py", "scripts/knockin_bins.py",
        "scripts/eval_mechanism.py", "scripts/vllm_generate.py", "scripts/dt005/null_view.py", "scripts/dt005/screen_causal_read.py",
        "scripts/dt005/pack_screen.py", "scripts/dt005/bcb/exec_runs.sh", "scripts/dt005/bcb/exec_generated.py",
        "scripts/dt005/bcb/run_generated.py", "scripts/dt005/bcb/sandbox.sh", "src/mistill/tasks/bigcodebench.py", "src/mistill/metrics.py")


def listing(d, out):
    rows = sorted(f"{f.name} {f.stat().st_size}" for f in Path(d).iterdir() if f.is_file())
    Path(out).write_text("\n".join(rows) + "\n"); return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--data", required=True); ap.add_argument("--reliability", required=True)
    a = ap.parse_args()
    A, Dd, Rl = Path(a.artifacts), Path(a.data), Path(a.reliability); P = A / "DT-005" / "pilot"
    repo = Path(__file__).resolve().parents[2]
    checks = {arm: json.loads((Rl / f"RESUME_CHECK_{arm}.json").read_text()) for arm in ("mech", "randheads")}
    if any(c["verdict"] != "PASS" for c in checks.values()):
        print("the exact-resume test did not pass on this device: no lock (pause and diagnose)"); return 1
    n_t = listing(P / "targets_train2k", P / "targets_train2k.LISTING.txt"); n_m = listing(P / "targets_mech_train2k", P / "targets_mech_train2k.LISTING.txt")
    files = ["DT-005/pilot/pools/mistill_hd.json", "DT-005/pilot/pools/randheads_pool0.json", "DT-005/pilot/targets_mech_train2k/no_events.json",
             "DT-005/pilot/targets_mech_train2k/mech_config.json", "DT-005/pilot/targets_train2k.LISTING.txt", "DT-005/pilot/targets_mech_train2k.LISTING.txt",
             "DT-005/pilot/TR-train2k/PACK.json", "../data/bigcodebench/kodcode/train2k/manifest.jsonl"]
    lock = {"fixed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "written_by": "scripts/dt005/pilot_lock.py",
            "code_commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "code_sha256": {f: sha(repo / f) for f in CODE},
            "files": {f: sha(A / f) for f in files}}
    (P / "ARTIFACTS.lock.json").write_text(json.dumps(lock, indent=1))
    mh = json.loads((P / "pools" / "mistill_hd.json").read_text())["pools"]; rp = json.loads((P / "pools" / "randheads_pool0.json").read_text())["pools"]
    ov = {k: len(set(mh[k]) & set(rp.get(k, {}))) for k in mh}
    ne = json.loads((P / "targets_mech_train2k" / "no_events.json").read_text())
    ev = json.loads((P / "EVENTS_train2k.json").read_text())["rows"]
    p2c = sum(1 for r in ev if r.get("P2C_trace", 0) > 0); p2 = sum(1 for r in ev if r.get("P2_trace", 0) > 0)
    cfg = json.loads((Rl / "config_U_mech.json").read_text()) if (Rl / "config_U_mech.json").exists() else {}
    md = f"""# Programming pilot lock — written {lock['fixed_at']} (code `{lock['code_commit'][:7]}`), before any comparative training

**Objective as implemented.** CoT-KD: cross-entropy on the teacher's KodCode traces plus the top-32 KL to the teacher. MISTILL: the same
plus λ = 0.01 × (attention + interaction terms; `--terms attn,inter --write-norm znote`) at the teacher's **first-mention events of the
P2 phase, which comprises both P2 and P2C events** (`phase_of`: P2 → P2, P2C → P2; `--phases p2`); each event uses its kind's pool
(`pool_of`: P2 → the P2 pool, P2C → the P2C pool). It is not P2C-only supervision. Teacher targets: the teacher's r1 first-mention top-40 per
kind (gate 1's `bigcodebench_tci_r1/HD-rank-b02`), softmax weights τ = 1.0. Student pools: the untrained Qwen3-4B's own r1 first-mention
ranking (`pilot/eval/base/HD-rank-b02`), top-40 per kind, the same weighting (`pools/mistill_hd.json`). Random-head arm: the same targets and
flags; its pool is the MISTILL pool's weight profile on heads drawn once (seed 0) from the student's whole ranking, frozen across seeds
(`pools/randheads_pool0.json`); **overlap with the MISTILL pool: {ov}** (heads per kind). One random pool: a configuration comparison, not
superiority over random pools in general.

**Data.** `kodcode/train2k` (2,000 items; KodCode-V1 revision 97d81f06, CC BY-NC; the declared eligibility rule, Stage A overlap < 0.5;
seed 20261029; manifest sha256 `{lock['files']['../data/bigcodebench/kodcode/train2k/manifest.jsonl'][:12]}…`), the shared teacher traces
`TR-train2k`; actual r1 first-mention yield: P2C in {p2c} items, P2 in {p2}; **{len(ne['ids'])} of {ne['n_usable']} usable items carry no
first-mention event and train on L_CoT only, in every arm** (`no_events.json`); targets {n_t} logit and {n_m} mech files.

**Recipe.** Full fine-tune of Qwen3-4B, bf16 params, AdamW, lr 1e-5, warmup 0.05 then cosine, global batch 8, 2 epochs = 500 updates,
weight decay 0, clip 1.0, thinking on; `final/` is the model of record. Arms CoT-KD / MISTILL / random-head × seeds 0 / 1; a seed fixes
the data order in every arm (paired). Exact-resume segments where the attention arms' in-process memory growth requires them.

**Evaluation.** Each model (6 trained + the untrained base): its own r1 first-mention ranking on the `b0` + `b2` view (inputs without a
NULL baseline left out, counted), knock-in / necessity on `b1` at k = 40 (primary) and 29 (sensitivity) against count-matched random and
bottom heads; M1 margins on `b1`; native generations on `b0` + `b1` + `b2` (180 tasks), pass@1 in the AICR sandbox.

**Analysis (frozen; one route).** Primary contrast: MISTILL − CoT-KD own-heads P2C recovery at k = 40 — per input the mean over its
evaluable events; per input the average over the two seed pairs of the MISTILL − CoT-KD difference; the median over inputs. **The sign
test is the primary test**, the Wilcoxon signed-rank supporting, the bootstrap mean [95%] a separate summary. Common support: inputs
evaluable in both arms of both seed pairs (its size reported); each seed pair's paired comparison reported separately. Random-head vs
CoT-KD and MISTILL vs random-head on their declared supports, with a three-arm intersection sensitivity; resampling keeps arms and seed
pairs together and respects near-duplicate groups; with two seeds the intervals are conditional on these runs. Coverage, raw margins and
seed-specific results beside the normalised recovery; pass@1 as paired changes with intervals, no non-inferiority claim. The route is
code: `scripts/dt005/pilot_compare.py`, hashed here with the evaluation pipeline ({len(CODE)} files in `code_sha256`); it refuses to run if any
differs from this lock or before the author's `pilot/THRESHOLDS.json` exists.

**Hardware / software.** All six runs on one device type: {Rl.name}; torch / transformers as recorded in the runs' `config.json`
({ {k: cfg.get(k) for k in ('torch', 'transformers') if k in cfg} or 'see config.json'}). **Exact-resume test on this device:**
MISTILL {checks['mech']['verdict']}, random-head {checks['randheads']['verdict']} (`reliability/{Rl.name}/RESUME_CHECK_*.md`).

**Decision thresholds (gate 5) — to be fixed by the author before any pilot outcome is read.** Proposed (2026-10-28): meaningful = the
seed-averaged median MISTILL − CoT-KD gain at k = 40 ≥ +0.03 with both seed pairs positive, and MISTILL − random-head ≥ +0.015 with both
seed pairs positive; acceptable = the paired pass@1 change MISTILL − CoT-KD ≥ −0.03 (≈ 5 of 180 tasks). Significance alone does not decide.
"""
    (P / "PILOT_LOCK.md").write_text(md); print(md); print("ARTIFACTS.lock.json written"); return 0


if __name__ == "__main__":
    sys.exit(main())
