# DT-012 Part T + DT-013: AICR backlog run on Lambda boxes dt012-H and dt012-H2 (run log)

Why: on 2026-12-17 AICR held 120 of these jobs pending with none running (rtx-devel had 1 usable node; b200-batch backlog since
Dec 16). The AICR evaluation and own-heads chain jobs for Part T (36 runs) and DT-013 (6 runs) were moved to two rented
8xH100 boxes. Each task runs what the AICR job runs:
- eval: `slurm/dt_eval_body.sh`, test split, dtk / TR-008, THINKING=1, STOP_AFTER=0 (one pass = both AICR resume jobs).
- chain: `slurm/lambda_dt001_chain.sh` STAGES "hds m4" LANES 3 (the Lambda twin of `dt001_s6_arm.sbatch`).
- Code = 45f4c91 (git archive). It is identical, for slurm/ src/ scripts/*.py, to DT-013's 6188d19 tree.
The `ctl-*` jobs (empty-trap/icml/code-signal) are another project and were not moved.

- dt012-H (6a03c8cd…, 8xH100, us-southeast-1, $36.72/hr): billed 2026-12-17 18:33 to 2026-12-18 22:06 UTC.
  - Lock `artifacts/DT-012/LOCK_H.json` 5b89f7d5… (188 code / 2,574 inputs), written 19:06:36 before any output.
  - Base inputs: 11 paths, digest equal to AICR. Runs gated per run: the box-side digest of `runs/<run>` must equal the
    AICR staging digest (`staged_ok/<run>`) before every task.
  - Workers: `dt012h_worker.sh` (sha256 d5dc2144…), fixed task list `dt012h_tasks.txt` (8495a856…).
  - Did 30 chains + 2 evals.
  - Pull: `/scratch/saharoy_d_neu/dt012_pull/boxH/tree`, 33,746/33,746 files, sha256 rc 0, ALL_PULLED_OK.
  - Content check: 30 chains with 100 attributed notes, head sets, faithfulness2.json and 150/150 pass2; evals with 150
    generations and n_notes 147.
- dt012-H2 (f19e58bb…, 8xH100, us-south-2): billed 2026-12-18 04:51 to 2026-12-19 00:23 UTC.
  - Disjoint tail split of H's running queue: H's queue was edited under flock; the locked task list was unchanged.
  - Lock `LOCK_H2.json` 821abc24… (188 / 2,574), written 05:08:56 before any output.
  - Staged in the cpu partition (job 2247628).
  - Did 12 chains + 28 evals; 2 evals were moved back to H's idle GPU.
  - Pull: `.../boxH2/tree`, 17,775/17,775 files, sha256 rc 0, ALL_PULLED_OK.
  - Content check: 12 chains complete (as above), 28 evals complete.
- Two chains failed in HD-S attribution with CUDA OOM: one lane of 3 on one H100 asked for 11.7–12.9 GiB while the other
  two lanes held about 50 GB.
  - Runs: Qwen3-4B__mech_ttshuf_bf16_l0.1__s0 (H, 97/100 notes done) and Qwen3-4B__mech_mcd__s0 (H2, 89/100).
  - attribute_heads.py resumes per note (attr.npz). The missing notes were finished in ONE lane (`hd001_attribute.sbatch`,
    SHARD unset) on a GPU with no other work (`dt012h_rerun.sh`).
  - After 100/100, the chain was re-queued under flock and the locked worker ran readout + M4. Both are complete.
- AICR jobs cancelled only after the verified pull of the matching output:
  - 72 cancelled: H 32 (30 ch- + 2 ev-), H2 40 (12 ch- + 28 ev-).
  - Left pending because an AICR copy of that evaluation finished meanwhile (race): 15 resume jobs (2226895; 2226803, 2226831,
    2226867, 2228236, 2232932, 2232979, 2233072, 2233117, 2233174, 2233219, 2233414, 2233436, 2233464, 2226773). For those 15
    runs both an AICR and a Lambda evaluation exist.
  - Also left: the 2 resume jobs of SmolLM3 randl_lm0 s0 / tteven s1 (their AICR evaluations were complete before this run).
- The Lambda outputs sit in the new pull dirs above. They are NOT yet copied into the canonical `artifacts/` dirs on AICR.

## Duplicate evaluations: which copy is primary (author decision 2026-12-19, before any read)

Fifteen runs have two complete evaluations, because an AICR evaluation finished while the Lambda boxes ran. **The AICR copy is
primary; the Lambda copy is a replicate** (reproducibility check only, never pooled or substituted). Every AICR copy was checked
complete before this decision: `metrics.json` n = 150, `las.json` present, `mechanism.json` n_notes = 147.

Runs (AICR primary in `artifacts/DT-001/eval/<run>`; Lambda replicate kept under `artifacts/DT-001/eval_lambda_replicate/<run>`):
SmolLM3-3B__mech_{randl_lm0,ttattn,ttconst,ttequal,ttshuf}_bf16_l0.1__s1; Qwen3-4B__mech_mcd__s0;
Qwen3-4B__mech_randl_lm0_bf16_l0.1__s1; Qwen3-4B__mech_{ttattn,ttconst,ttequal}_bf16_l0.1__s{0,1};
Qwen3-4B__mech_{tteven,ttshuf}_bf16_l0.1__s0.

The other 15 evaluated runs exist only on Lambda; those copies are the primary for them.

## Canonical copy (2026-12-19, AICR cpu job 2260074)

All 51,521 pulled files (boxH 33,746 + boxH2 17,775) copied into `artifacts/` with no overwrite (0 clashes) and sha256 equal
source/destination (0 bad): HD-S-* and M6-* → `artifacts/`; Lambda-only evaluations → `DT-001/eval/`; the 15 Lambda replicates →
`DT-001/eval_lambda_replicate/`; box locks → `DT-012/lambda_H{,2}/`; box logs → `DT-012/lambda_H{,2}_logs/`. Scratch pull copies
remain until the 30-day purge.
