# DT-006 step 3 Stage 1 — the 8B student regime: HANDOFF to a new session (written 2026-10-30 ≈ 13:00 ET)

**Status 2026-10-31 09:48 EDT: COMPLETE — every read done, outcome (C), plan only (PLAN/DT-006-EVIDENCE.md log entry 09:48; reading: stamp `review simulation/dt006_8b_reading_2026-10-31.md`); seed 0's trained cells backed up to Explorer (sha256 two-sided); the sweep cron deleted. The text below is the state as of the handoff (Oct 30 ≈ 13:00 ET).**

Written for: a fresh coding-assistant session that takes over the 8B Stage 1 run end to end (the originating session keeps the CodiEsp pilot and
the transfer evaluation; it will not touch the 8B jobs). Read `PLAN/DT-006-EVIDENCE.md` in full first (§1 the question, §3 the pre-registration,
§5 the status log), then this file. Everything below is state as of writing; verify on the cluster before acting.

## 1. What this is, in six lines

The paper's mechanism → behaviour test (the evidence-flip test, App. evflip; DT-003 A1) is null for every Qwen3-4B student because of a
PRODUCTION floor: the students read the flipped evidence (A1-FC: ≥ 0.91 in a forced choice) but cannot produce the newly supported code from
the 5,660-code inventory (0.08–0.17 vs the teacher's 0.45). Stage 1 asks whether an 8B student clears that floor. Three arms × two seeds of the
paper's clinical recipe with `STUDENT=Qwen3-8B` are TRAINING on AICR now. Reads come in a fixed order (§3 below); the primary is read only if the
regime check passes. Prior (stated in the plan): detection well under 1 in 5; outcomes (B) or (C) most likely. The author approved the run
2026-10-30 ("do both"); GPU hours are not a constraint (the author, 2026-10-28); the author reviews everything before any paper text.

## 2. What is submitted (AICR; `ssh aicr-jump`; `source ${AICR_DURABLE}/repo/slurm/site-aicr.sh`; `$D` = MISTILL_DURABLE, `$A=$D/artifacts`)

| cell (run name under `$A/DT-001/runs/`) | train job (b200-devel, `--array=1-5%1`, 3 h 40 min exact-resume segments, 1 B200, `--mem 184G`) | chained test eval (rtx-devel, `afterok`) |
|---|---|---|
| `Qwen3-8B__mech_l0.1__s0` (MISTILL) | 1592728 | 1592729 |
| `Qwen3-8B__vanilla_bf16__s0` (CoT-KD) | 1592730 | 1592731 |
| `Qwen3-8B__mech_randheads_pool0_l0.1__s0` (RandHeads, frozen pool 0) | 1592732 | 1592733 |
| `Qwen3-8B__mech_l0.1__s1` | 1592734 | 1592735 |
| `Qwen3-8B__vanilla_bf16__s1` | 1592736 | 1592737 |
| `Qwen3-8B__mech_randheads_pool0_l0.1__s1` | 1592738 | 1592739 |

- Submit script: `~/stage1_8b_submit.sh` on AICR (idempotent: skips a cell whose `done` exists). Recipe = the paper's bf16 cells' recorded
  `config.json` verbatim (lr 1e-5, global batch 8, warmup 0.05, 2 epochs = 124 steps on the 493 train notes, bf16 params, thinking, YaRN 2.0, top-k
  KL, probe-mode answer; MISTILL: `--terms attn,inter --write-norm znote --k 40 --tau-scale 1.0 --lambda-p1 0.1 --lambda-p2 0.1` on
  `$A/HD-S-Qwen3-8B/head_sets_contrast.json` + `$A/DT-001/targets_mech_dtk`; RandHeads: `--heads random --pool-seed 0`). λ 0.1 is fixed, not re-tuned.
- Run dirs are SYMLINKS into `/scratch/$USER/mistill/DT-006-runs/<RUN>` (the /work project quota is 1 TB; scratch purges by mtime after 30 days
  — back every `final/` up to Explorer `${EXPLORER_DURABLE}/artifacts/DT-001/runs/<RUN>/final` via `${EXPLORER_XFER_HOST}` after the reads,
  sha256 two-sided; see memory `aicr-explorer-backup`).
- Queue at submission: 164–167 pending on b200-devel (4-h wall, 2 GPUs per user → two cells at a time). The smoke (1589370, 2 × RTX, `--student-devices 2`)
  measured 3.7 min / step → ≈ 7.5 h per cell on RTX; a B200 is faster, so expect 1–2 segments per cell. `slurm/dt_train_body.sh` → `scripts/train_student.py`
  resumes from its checkpoint; the trainer skips when `done` + `final/config.json` exist, so a finished array element exits at once.
- The chained evals (`slurm/dt_eval.sbatch`: generations via vLLM, M1, LAS on the 150 locked test notes, `SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test`)
  run on rtx-devel because vLLM does not start on the B200 partitions (`ninja` not on PATH there). **rtx-devel has a 2-GPU user cap shared with the
  CodiEsp session's jobs**; if an eval sits behind that cap for hours, move it to rtx-batch (`scancel` + resubmit with `-p rtx-batch`, same env; the
  env is in `stage1_8b_submit.sh`). An eval can exit 0 with LAS / M1 skipped (playbook rule 37): check `$A/DT-001/eval/<RUN>/` for `mechanism.json`,
  `las.json` and the generations count, never the job state.

## 3. The reads, in the locked order (`PLAN/DT-006-EVIDENCE.md` §3 item 4 and §5) — nothing read out of order

1. **Training health, every cell, before its eval is trusted:** `$A/DT-001/runs/<RUN>/metrics.jsonl` — CE, KL, P1 / P2 attention + interaction
   terms, the probe; a NaN, a rising term or a probe collapse STOPS the cell (the DT-000 GOLD rule; memory `check-loss-trajectories`). The smoke's
   first-step values for reference: CE 0.526, KL 0.244, P1 1.062, P2 1.504, peak 34.6 GiB per device on the 2-way split.
2. **Task:** micro-F1 / validity / M1 P2C on the 150 locked test notes — `python scripts/read_dt.py --eval-dir $A/DT-001/eval` reads the DT-001
   eval tree (the 4B rows come out beside the 8B rows); report the 8B rows beside the paper's 4B rows. A cell with validity < 0.5 is excluded before
   the EF read (stated in §3).
3. **Regime check, then the behavioural primary (fixed):** the locked A1 instrument on the 6 checkpoints —
   `STAGE=gen TAG=efconf PREFIX=ef_conf N=4 ARM=<RUN> sbatch -p rtx-devel --export=ALL scripts/rebuttal/plan3/ef_arm.sbatch` (the `*)` case resolves
   `$A/DT-001/runs/<RUN>/final` with YaRN 2.0; 528 generations per arm, ≈ 20–30 min for a 4B on an RTX, an 8B somewhat more). Outputs
   `$A/REBUTTAL/A1/efconf/gen/<RUN>/`. **Do not write into the locked `efconf/` read files** (`read_ef.*`, `pooled_pairs.*` of the 14 locked arms):
   read the 8B arms under a NEW tag by copying the locked `cases.jsonl` and the approval ledger byte-for-byte into `REBUTTAL/A1/efconf8B/` (as
   Stage 0 did for `efconf_base/`, §2 of the plan) and generating there (`TAG=efconf8B`). Read with `scripts/rebuttal/plan3/ef_read.sh efconf8B ef_conf
   <the frozen ledger>` on cpu (the exact ledger path and the guarded-read pattern are in `~/fc_read.sbatch` on AICR), then
   `scripts/rebuttal/plan3/ef_pooled_pairs.py` — **its groups are name-based (the 4B names); add an `8B` group (bf16 MISTILL-8B s0/s1 vs bf16 CoT-KD-8B
   s0/s1) in code BEFORE any 8B output is read, commit it, and record the amendment in §5** (δ 0.10, case-clustered bootstrap + sign test, the A1
   rule verbatim). Regime check first: the 8B MISTILL arm's follow-flip rate ≥ 0.25 with its clustered interval above 0.17; if not met, the primary
   is read as a second scoped non-detection (outcome C), not as a test of the link.
4. **A1-FC on the same 6 checkpoints** (secondary): `STAGE=gen TAG=efconfFC PREFIX=ef_confFC N=4 ARM=<RUN>` likewise under a new tag
   (`efconfFC8B/`, byte copies of the FC `cases.jsonl` / ledger), read with `ef_read.sh efconfFC8B ef_confFC <ledger>` + the pooled-pairs script.
5. **The causal half** (KeyMask on the students' own P2C top-40 vs sham) ONLY if step 3 detects — it needs HD-S of each trained 8B checkpoint
   (`slurm/hds_trained_chain.sh`: check its checkpoint root — its default reads `DT-000/runs`; the DT-001 arms were run with the path adjusted —
   2 attribution shards per model on rtx-devel as the untrained 8B gate did, 1584929 / 1584930 → readout 1584931). Not run otherwise.
6. **Outcomes** (§3 item 5): (A) regime off the floor and ΔD ≥ δ with the interval above 0 → first behavioural detection, causal half runs, one
   paper sentence drafted for the author; (B) regime off the floor, not detected → the strongest null this campaign can produce, a limitation
   sentence drafted; (C) regime not off the floor → the floor is not a 4B-vs-8B matter at this recipe, plan only; (D) training / validity failure →
   inconclusive. Readings go to stamp `review simulation/dt006_8b_reading_<date>.md` (rates, intervals, counts only — never note text).

## 4. Rules that bind this session (non-negotiable)

- **No MIMIC-derived text in the session** (memory `no-mimic-text-in-session`): aggregates, counts, rates, head indices only; never open a trace, a
  note, a generation or a case file's text. The EF readers print rates; keep it that way.
- Nothing enters the paper unreviewed; readings and drafted sentences go to the author in stamp `review simulation/` and `reviews/results/`.
- Read only through the locked readers; pre-register any new reader or group in the plan before an output exists; outputs, not markers.
- Pull everything off any rented box before terminating it (if Lambda is used: x86 only; ask before renting on Runpod).
- Records on every mark change: `PLAN/DT-006-EVIDENCE.md` §5 (dated entries) and its status line, `LOGBOOK.md` §1 (newest first, append-only),
  the stamp board `reviews/rebuttal-schedule.md` row "3 Evidence floor — A1-FC + the 8B regime", memory `dt006-direction`; commits with explicit
  paths and the co-author line; push `main`, then `git pull` in `$D/repo` on AICR (Slurm snapshots the
  sbatch, not the repo).
- Clusters: `ssh aicr-jump` (via explorer); CPU work on `-p cpu` via sbatch (an interactive srun held by ssh hangs); long transfers as Slurm jobs
  (the login-node reaper); mirror pattern `~/fc_mirror.sbatch` / `~/codiesp_mirror.sbatch` on AICR (rsync to `${EXPLORER_XFER_HOST}`, loop to 0
  pending, then count + sha256 both sides).
- The other session owns rtx-devel's CodiEsp jobs (`dt006tx*`, `dt006cpp*`, `dt006cpt*`, `dt006cpe*`); do not cancel or reorder them.

## 5. Open items the author knows about

- The 8B evals' partition (rtx-devel vs rtx-batch) if the cap bites — your call, record it.
- `ef_pooled_pairs.py` needs the 8B group (code, before the read) — see §3 item 3.
- Backups of the six `final/` dirs to Explorer after the reads (scratch purge), then free scratch.
- The reading for the author at the end; the drafted sentence (A or B) for review only.
