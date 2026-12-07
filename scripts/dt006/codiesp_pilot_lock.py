#!/usr/bin/env python3
"""DT-006 CodiEsp pilot LOCK (PLAN/DT-006-CODIESP.md §7; the programming pilot's scripts/dt005/pilot_lock.py on the codiesp paths),
written after the preparation (codiesp_pilot_prep.sbatch: DT006_PILOT_PREP_DONE) and before any comparative training:
pilot/ARTIFACTS.lock.json (what codiesp_pilot_train.sbatch refuses to train without: the trainer's and the launcher's sha256; the pools,
the no-event list, the mech config, the target listings, the shared traces' PACK.json and the train manifest; and what
codiesp_pilot_compare.py refuses to read without: the evaluation / analysis code hashes) and pilot/PILOT_LOCK.md (the objective as
implemented, the pools and the random pool's overlap with the MISTILL pool, the data with the leakage fix, the recipe, the evaluation,
the frozen analysis, the hardware / software, the exact-resume verdict, and the decision thresholds, which the author fixes before any
pilot outcome in pilot/THRESHOLDS.json).

--reliability <dir> is OPTIONAL: with it, the device's RESUME_CHECK_{mech,randheads}.json must both be PASS (as DT-005's gate 3);
without it the lock records "not run on this device" -- the author decides whether the DT-005 H200 verdict (MISTILL and random-head
PASS, the same trainer) carries, or runs scripts/dt005/pilot_reliability.sbatch on the pilot's device first.
  python scripts/dt006/codiesp_pilot_lock.py --artifacts $D/artifacts --data $D/data [--reliability $A/DT-006/codiesp/pilot/reliability/<device>]
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# the trainer and its launcher (codiesp_pilot_train.sbatch checks these two at every segment), then the evaluation and the frozen
# comparison (codiesp_pilot_compare.py refuses to run if any of them differs from the lock): fixed before any comparative training
CODE = ("scripts/train_student.py", "scripts/dt006/codiesp_pilot_train.sbatch", "scripts/dt006/codiesp_pilot_chain.sbatch",
        "scripts/dt006/codiesp_pilot_eval.sbatch", "scripts/dt006/codiesp_pilot_compare.py", "scripts/dt006/codiesp_transfer_read.py",
        "scripts/dt005/pilot_compare.py", "scripts/attribute_heads.py", "scripts/read_attribution.py", "scripts/knockin_bins.py",
        "scripts/vllm_generate.py", "scripts/dt005/null_view.py", "scripts/dt005/screen_causal_read.py", "scripts/dt005/pack_screen.py",
        "scripts/dt005/screen_native.py", "src/mistill/tasks/codiesp.py", "src/mistill/metrics.py")
SET = "train500"


def listing(d, out):
    rows = sorted(f"{f.name} {f.stat().st_size}" for f in Path(d).iterdir() if f.is_file())
    Path(out).write_text("\n".join(rows) + "\n"); return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--reliability", default="", help="optional: the device's reliability dir (RESUME_CHECK_{mech,randheads}.json must be PASS)")
    a = ap.parse_args()
    A, Dd = Path(a.artifacts), Path(a.data); P = A / "DT-006" / "codiesp" / "pilot"; Rl = Path(a.reliability) if a.reliability else None
    repo = Path(__file__).resolve().parents[2]
    checks = {}
    if Rl is not None:
        checks = {arm: json.loads((Rl / f"RESUME_CHECK_{arm}.json").read_text()) for arm in ("mech", "randheads")}
        if any(c["verdict"] != "PASS" for c in checks.values()):
            print("the exact-resume test did not pass on this device: no lock (pause and diagnose)"); return 1
    man = Dd / "codiesp" / "screen" / SET / "manifest.jsonl"
    need = [P / "pools" / "mistill_hd.json", P / "pools" / "randheads_pool0.json", P / f"targets_mech_{SET}" / "no_events.json",
            P / f"targets_mech_{SET}" / "mech_config.json", P / f"TR-{SET}" / "PACK.json", P / f"EVENTS_{SET}.json", man,
            P / "HD-S-Qwen3-4B-b0" / "head_sets_contrast_trace.json"]
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        print("preparation incomplete; no lock:", missing); return 1
    n_t = listing(P / f"targets_{SET}", P / f"targets_{SET}.LISTING.txt"); n_m = listing(P / f"targets_mech_{SET}", P / f"targets_mech_{SET}.LISTING.txt")
    files = [f"DT-006/codiesp/pilot/pools/mistill_hd.json", "DT-006/codiesp/pilot/pools/randheads_pool0.json",
             f"DT-006/codiesp/pilot/targets_mech_{SET}/no_events.json", f"DT-006/codiesp/pilot/targets_mech_{SET}/mech_config.json",
             f"DT-006/codiesp/pilot/targets_{SET}.LISTING.txt", f"DT-006/codiesp/pilot/targets_mech_{SET}.LISTING.txt",
             f"DT-006/codiesp/pilot/TR-{SET}/PACK.json", "DT-006/codiesp/pilot/HD-S-Qwen3-4B-b0/head_sets_contrast_trace.json",
             f"../data/codiesp/screen/{SET}/manifest.jsonl", "../data/codiesp/stageA/retrieval_v1/train_heldout_top500.jsonl"]
    lock = {"fixed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "written_by": "scripts/dt006/codiesp_pilot_lock.py", "task": "codiesp", "set": SET,
            "code_commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "code_sha256": {f: sha(repo / f) for f in CODE},
            "files": {f: sha(A / f) for f in files},
            "reliability": {"device": Rl.name, "verdicts": {k: v["verdict"] for k, v in checks.items()}} if Rl is not None else "not run on this device (the author decides)"}
    (P / "ARTIFACTS.lock.json").write_text(json.dumps(lock, indent=1))
    mh = json.loads((P / "pools" / "mistill_hd.json").read_text())["pools"]; rp = json.loads((P / "pools" / "randheads_pool0.json").read_text())["pools"]
    ov = {k: len(set(mh[k]) & set(rp.get(k, {}))) for k in mh}
    ne = json.loads((P / f"targets_mech_{SET}" / "no_events.json").read_text())
    ev = json.loads((P / f"EVENTS_{SET}.json").read_text())["rows"]
    p2c = sum(1 for r in ev if r.get("P2C_trace", 0) > 0); p2 = sum(1 for r in ev if r.get("P2_trace", 0) > 0)
    cfg = json.loads((Rl / "config_U_mech.json").read_text()) if Rl is not None and (Rl / "config_U_mech.json").exists() else {}
    rel = (f"{Rl.name}; **exact-resume test on this device:** MISTILL {checks['mech']['verdict']}, random-head {checks['randheads']['verdict']} "
           f"(`reliability/{Rl.name}/RESUME_CHECK_*.md`)") if Rl is not None else \
          "the pilot's AICR device; **exact-resume test: not run on this device** (the DT-005 H200 verdict -- MISTILL and random-head PASS with the same trainer -- is the author's call to carry)"
    md = f"""# CodiEsp pilot lock — written {lock['fixed_at']} (code `{lock['code_commit'][:7]}`), before any comparative training

**Objective as implemented.** CoT-KD: cross-entropy on the teacher's CodiEsp train500 traces plus the top-32 KL to the teacher. MISTILL: the
same plus λ = 0.1 × (attention + interaction terms; `--terms attn,inter --write-norm znote`; the clinical recipe's selected bf16 value, not
re-tuned) at the teacher's **trace-site first-mention events of the P2 phase, which comprises both P2 and P2C events** (`phase_of`: P2 → P2,
P2C → P2; `--phases p2`); each event uses its kind's pool (`pool_of`: P2 → the P2 pool, P2C → the P2C pool). It is not P2C-only supervision.
Teacher targets: the teacher's trace-site contrast top-40 per kind (gate 1's `DT-005/codiesp/HD-rank-b0`), softmax weights τ = 1.0. Student
pools: the untrained Qwen3-4B's own trace-site ranking on b0 (`pilot/HD-S-Qwen3-4B-b0`, the NULL view), top-40 per kind, the same weighting
(`pools/mistill_hd.json`). Random-head arm: the same targets and flags; its pool is the MISTILL pool's weight profile on heads drawn once
(seed 0) from the student's whole ranking, frozen across seeds (`pools/randheads_pool0.json`); **overlap with the MISTILL pool: {ov}**
(heads per kind). One random pool: a configuration comparison, not superiority over random pools in general.

**Data.** `codiesp/screen/train500` (the 500 CodiEsp train documents, Spanish originals, in the frozen `split_dev_v1/order.json` train order;
public, CC BY 4.0; manifest sha256 `{lock['files'][f'../data/codiesp/screen/{SET}/manifest.jsonl'][:12]}…`), rendered with the dev batches' rule
(k 300 + category completion of the top-50, 3,000 document tokens, the per-example shuffle) from **held-out candidate lists** —
`retrieval_v1/train_heldout_top500.jsonl` (sha256 `{lock['files']['../data/codiesp/stageA/retrieval_v1/train_heldout_top500.jsonl'][:12]}…`): fold 0 = ret_val's
frozen lists verbatim, folds 1–4 = 100-document blocks each ranked by a retriever fitted on the other 400 train documents, so no training prompt's
shortlist was voted by its own gold codes (the kNN self-match a 500-document fit would leak). The shared teacher traces `TR-{SET}` (Qwen3-14B,
thinking, 16,384 cap, YaRN 2.0); actual trace-site first-mention yield: P2C in {p2c} items, P2 in {p2}; **{len(ne['ids'])} of {ne['n_usable']} usable
items carry no first-mention event and train on L_CoT only, in every arm** (`no_events.json`); targets {n_t} logit and {n_m} mech files.

**Recipe.** Full fine-tune of Qwen3-4B, bf16 params, AdamW, lr 1e-5, warmup 0.05 then cosine, global batch 8, 2 epochs, weight decay 0,
clip 1.0, thinking on, YaRN 2.0, char events; `final/` is the model of record (trained into scratch, symlinked from `pilot/runs/<RUN>`).
Arms CoT-KD / MISTILL / random-head × seeds 0 / 1 (`Qwen3-4B__{{vanilla_ce, mech_ce_l0.1, mech_ce_randheads_pool0_l0.1}}__s<SEED>`); a seed fixes
the data order in every arm (paired). Exact-resume segments where the attention arms' in-process memory growth requires them.

**Evaluation.** Each model (6 trained + the untrained base): its own trace-site ranking on `b0` (inputs without a NULL baseline left out,
counted), knock-in / necessity on `b1` at k = 40 (primary) and 8 (sensitivity) against count-matched random and bottom heads; native
generations on `conf` (100 fresh documents; the teacher's 0.300 and the reference top-11 0.355 exist there) with the frozen decoding.

**Analysis (frozen; one route).** Primary contrast: MISTILL − CoT-KD own-heads P2C recovery at k = 40 — per input the mean over its
evaluable events; per input the average over the two seed pairs of the difference; the median over inputs. **The sign test is the primary
test**, the Wilcoxon signed-rank supporting, the bootstrap mean [95 %] a separate summary (inputs resampled; no near-duplicate groups).
Common support: inputs evaluable in both arms of both seed pairs (its size reported); each seed pair's paired comparison reported
separately. Random-head vs CoT-KD and MISTILL vs random-head on their declared supports, with a three-arm intersection sensitivity; with
two seeds the intervals are conditional on these runs. Coverage, raw margins and seed-specific results beside the normalised recovery;
micro-F1 on conf as paired seed-averaged pooled changes with intervals, no non-inferiority claim. **The §1 prediction** (MISTILL > matched
RandHeads: median ≥ the vs-random minimum, both seed pairs positive) is read from the same table. The route is code:
`scripts/dt006/codiesp_pilot_compare.py` (pilot_compare.py's statistics imported), hashed here with the evaluation pipeline ({len(CODE)} files in
`code_sha256`); it refuses to run if any differs from this lock or before the author's `pilot/THRESHOLDS.json` exists.

**Hardware / software.** {rel}; torch / transformers as recorded in the runs' `config.json`
({ {k: cfg.get(k) for k in ('torch', 'transformers') if k in cfg} or 'see config.json'}).

**Decision thresholds — to be fixed by the author in `pilot/THRESHOLDS.json` before any pilot outcome is read.** The DT-005 pilot's
(`PLAN/locks/DT-005-THRESHOLDS.json`): meaningful = the seed-averaged median MISTILL − CoT-KD gain at k = 40 ≥ +0.03 with both seed pairs
positive, and MISTILL − random-head ≥ +0.015 with both seed pairs positive; acceptable = the seed-averaged paired micro-F1 change MISTILL −
CoT-KD on conf ≥ −0.03 (`acceptable.microF1_change_min`). Significance alone does not decide. The confound of §1 stands: a positive here is a
replication on the same domain; the informative outcome would be a null.
"""
    (P / "PILOT_LOCK.md").write_text(md); print(md); print("ARTIFACTS.lock.json written"); return 0


if __name__ == "__main__":
    sys.exit(main())
