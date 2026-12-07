# DT-006 step 1 — when does ranked-head supervision beat matched random supervision? (an analysis of artifacts in hand)

**Status: STARTED 2026-10-29** (the author's decision, stamp `review simulation/dt006_direction_assessment_2026-10-29.md` §3).
No new GPU run. Reads only existing knock-in and head-set artifacts on the cluster. Nothing here enters the paper unreviewed.

## 1. The question

Across four tasks the ranked heads beat count-matched random heads on *characterization* every time (clinical, EURLEX57K,
BigCodeBench, MuSiQue). As *supervision targets* the ranked heads beat matched random supervision only on clinical
(own-heads P2C recovery at k = 40: MISTILL − RandHeads +0.065 [+0.053, +0.077], App. matched); on MuSiQue the frozen random
pool recovered more (−0.068 [−0.103, −0.035], App. musique) and in the programming pilot it recovered marginally more
(−0.006 median, App. tasks2). Which measurable property of a task's events separates the clinical case from the other two?

## 2. The candidate account (stated before the table is read)

**Head concentration of the teacher's decision.** On clinical the teacher's P2C decision is carried by few heads: its top-40
recovers 0.85 of a small range (median all-heads − corrupt ≈ 3–4 nats; the corrupted context is near-indifferent, 0.4 nats),
and the untrained student already shows the same concentration (own top-40 0.79). On the public tasks the decision is diffuse:
the teacher's top-40 recovers 0.31–0.45 of a 12–25-nat range (k = 100: 0.56–0.70), and the untrained student matches it
(0.23–0.33; MuSiQue 0.28 vs the teacher's 0.35). Under this account: where the decision is concentrated, the ranking identifies
the heads that carry it and their event positions matter (the clinical randpos ablation pushes recovery below the untrained
student); where it is diffuse, supervising *any* 40 heads concentrates the student's decision onto them, which the own-heads
assay then reads as recovery, and a random pool does this at least as well as the ranked one.

**The artifact-level signature.** After training, the RandHeads student's own re-ranked top-40 should coincide with its random
pool on the diffuse tasks (the pool captured the decision) and not on clinical (there, its own top-40 overlaps MISTILL's by
34 / 40: the decision stayed on the native heads). Likewise each trained arm's own top-40 should overlap the untrained student's
top-40 heavily on clinical and weakly on the diffuse tasks.

**The prediction for a new task (to be locked before the CodiEsp-D pilot, DT-006 step 2).** Measure at the screen, on the
teacher and the untrained student: top-40 recovery (and k = 100), the median event range in nats, and the top-40 share of the
contrast importance. The thresholds come from the three tasks in §4 (set after this table, before CodiEsp). MISTILL is
predicted to beat matched random supervision only if CodiEsp sits on the clinical side of them.

## 3. What is computed (`scripts/dt006/split_read.py`; CPU; `$A/DT-006/SPLIT.{json,md}`)

One reader over the common formats (per-input `patch2.jsonl` written by `knockin_bins.py` / the DT-005 assess pass; per-kind
`ranking_contrast` + `I_contrast` + `weights` in `head_sets_contrast*.json`; `pools/*.json`).

Per task and checkpoint (teacher, untrained student, every trained arm × seed), on the task's primary kind (P2C; MuSiQue P2,
the final-line event the DT-004 lock names), events with a donor and all − corrupt ≥ 1 nat (the readers' rule):
- A. **Recovery** at every k the pass ran: (ki_global@k − corr) / (all − corr); random and bottom sets the same; per input the
  mean over its evaluable events; median over inputs and the bootstrap mean [95 %] (10,000, seed 0). Coverage counts.
- B. **Raw margins** in nats: clean, corrupt, all-heads, range = all − corrupt, the knock-in gain ki_global@k − corr.
- C. **Within-task contrasts** on seed-matched common support (per input the mean over seed pairs; median; bootstrap mean):
  MISTILL − CoT-KD, RandHeads − CoT-KD, MISTILL − RandHeads, and every arm − the untrained student. Self-check against the
  paper's values (clinical +0.065 matched; MuSiQue −0.002 / −0.068; programming −0.023 / −0.001 / −0.006 medians).
- D. **Head-set overlaps** (|∩| out of 40, and out of 8): each checkpoint's own top-k with the MISTILL pool, the random pool,
  the untrained student's own top-k and (same head space only) the teacher's top-k.
- E. **Concentration of the contrast importance**: the top-40 (and top-8) share of the positive `I_contrast` mass, and n80 (heads
  for 80 % of it), teacher and untrained student per task.
- Self-checks: the random pool0 recomputed from the untrained student's ranking with the trainer's draw equals the stored
  DT-004 and DT-005 pools; the clinical base / teacher k = 40 medians equal the paper's 0.788 / 0.847.

Inputs (AICR `$A` = `${AICR_DURABLE}/artifacts`): clinical `HD-002`, `M6-Qwen3-4B__{base,vanilla__s*,
vanilla_bf16__s*,mech__s*,mech_l0.03__s*,mech_randheads_pool0_l0.3__s*,mech_randheads_pool0_t1__s{1,2},mech_randpos_t1__s0,
mech_randboth_t1__s0,mech_uniform_t1__s0,mech_bottom_t1__s0}` with `HD-S-<cell>/head_sets_contrast.json` and
`HD-S-Qwen3-4B/` (untrained); MuSiQue `HD-MQ`, `HD-MQ-base`, `HD-S-Qwen3-4B__{vanilla_mq,mech_mq_l0.01,
mech_mq_randheads_pool0_l0.01}__s{0,1,2}` (`head_sets_contrast_final.json`), `DT-004/pools/`; programming
`DT-005/bigcodebench_tci_r1/HD-assess-{b1,conf}`, `DT-005/pilot/eval/{base,<6 runs>}/HD-assess-b1` with `HD-rank-b02/
head_sets_contrast_trace.json`, `DT-005/pilot/pools/`; EURLEX `DT-005/eurlex_to_r1/HD-assess-{b1,conf}` (teacher only; no
student or pools exist under r1).

Caveats carried into the reading: the kind differs on MuSiQue (P2); the pilot student ran k = 29 / 40 and the clinical and
MuSiQue students k = 8 / 40, so k = 100 exists for teachers only; head spaces differ between teacher and student on every task
(teacher overlaps are reported only where they match); the clinical RandHeads_t1 s0/s1 pools are unrecoverable (pool0 runs only).

## 4. Outputs and next

**Status 2026-10-29 03:05: the table is read; the account's mechanism (§2) is falsified, its task-level correlate holds.**
`artifacts/DT-006/SPLIT.{json,md}` (reader 2ea2af5, AICR job 1576720; sha256 0703fccb… / 37f87749…); the reading for the
author: stamp `review simulation/dt006_split_reading_2026-10-29.md`. Self-checks all pass (nine paper values within 0.02;
both stored random pools equal the recomputed draw). Findings: (1) the random pool never enters a trained student's own top-40
(3 / 0–1 / 4 of 40 on clinical / MuSiQue / programming; every arm keeps 25–35 of the untrained top-40), so "random supervision
concentrates the decision onto the supervised heads" is out; (2) two separate effects — ranked supervision gains over CoT-KD on
clinical only (+0.033 bf16), random supervision gains over CoT-KD on MuSiQue only (+0.066), both null or negative elsewhere;
(3) at k = 8 MISTILL beats RandHeads on both tasks that have it (+0.111 clinical, +0.074 MuSiQue; at k = 40 +0.069 / −0.068):
the ranked supervision's effect sits in the top-ranked few heads, and the k = 40 readout shows it only where the top few carry
much of the decision (untrained rec@8 0.497 vs 0.038); (4) on the public tasks every trained arm's range shrinks (MuSiQue
30.7 → 15.6–18.1 nats) and only RandHeads gains in nats there; (5) clinical sits apart on every task-level quantity (teacher
rec@40 0.84 vs 0.29–0.35; range 6 vs 12–33 nats; top-40 importance share 0.60 vs 0.43–0.52). Proposed to the author: a k = 8
knock-in pass on the programming pilot's existing checkpoints (the one gap; ~1–2 H200 hours) before any CodiEsp prediction
is locked; nats beside ratios in every further reading.

### 4.1 Step 1b — the programming k = 8 pass (the author's go 2026-10-29; pre-registered before any output)

**Run.** `scripts/dt006/pilot_k8.sbatch` per checkpoint (`base` + the six pilot runs), Explorer H200: the locked pilot assessment
(`pilot_eval.sbatch` step `assess`) with bins 8,40 instead of 29,40 — same model, b1 inputs, teacher traces, the run's locked own
head sets, flags and event mode — into a new `HD-assess-b1-k8/` + `CAUSAL-b1-k8_<kind>.json` beside the locked dirs (untouched).

**Primary reading (locked now).** P2C, k = 8, own heads, `rec_global@8` per input (the readers' rule: donor present, range ≥ 1 nat;
per input the mean over its events), on the common support of the six runs: MISTILL − RandHeads, per input the mean over the two
seed pairs (s0−s0, s1−s1), **median > 0 and both seed-pair medians > 0** = the top-heads concentration holds 3 / 3 tasks; otherwise
it stays a two-task reading and programming is unexplained. Reported beside it, not deciding: the bootstrap mean [95 %] (10,000,
seed 0, over inputs), MISTILL − CoT-KD and RandHeads − CoT-KD at k = 8, every checkpoint's k = 8 level (base included), and the
gains in nats. **Replication check:** each checkpoint's `rec_global@40` per input on the new pass against the locked
`CAUSAL-b1_P2C.json` (same inputs; |difference| within the device's run-to-run floor; the random set is a fresh draw and is not
compared). The reader: `scripts/dt006/pilot_k8_read.py` → `DT-006/PILOT_K8.{json,md}`.

**Cost.** Seven single-GPU jobs on Explorer H200 (`-p gpu --gres=gpu:h200:1`, the locked pass's device); the locked assess step
took 210–302 s per run (DT-005/TIMING.jsonl), so the pass is under one H200-hour in total.

**Device deviation (recorded 2026-10-29 04:35, before any output).** The seven Explorer jobs (11464907–13) sat PENDING for
90 min with 81 H200 requests ahead and start estimates of 19:02 to 02:00 next day; `sbatch --test-only` put a fresh A100 or H200
slot at 11:17–11:39, and AICR (330 pending on b200-batch) does not hold the pilot checkpoints. Under the author's GPU routing rule
(cluster wait > 30–45 min → Lambda) the pass runs on a rented Lambda `gpu_1x_a100_sxm4` (A100 40 GB, x86): the locked
assess peaked at 11.2 GiB of GPU memory (its logs), so the card fits. Same code (1bf2dc3), same inputs, same locked head sets;
the same `pilot_k8.sbatch` run as a plain script with the cluster layout under `~/mistill`. Consequence for the reading: the
primary (MISTILL − RandHeads at k = 8) is a within-pass contrast and is unaffected; the **replication check of k = 40 against
the locked `CAUSAL-b1_P2C.json` becomes a cross-device check (A100 vs H200)**, so its floor is the device-to-device bf16 floor,
not the run-to-run one — a |difference| of a few hundredths per input is expected and is reported, not interpreted. The Explorer
jobs are cancelled once the Lambda pass is verified, so nothing writes the same directories twice.

**Outcome 2026-10-29 05:30: the primary DOES NOT HOLD.** `artifacts/DT-006/PILOT_K8.{json,md}` (Lambda A100 box e16a88d8, 7 lanes
rc = 0, 80 / 80 inputs each, ≈ 12.5 min per lane at 3 concurrent; pulled to Explorer with a containment check (0 differing
files), Explorer jobs 11464907–13 cancelled before start). MISTILL − RandHeads at k = 8: seed-averaged median **−0.003**, seed pairs
−0.005 / −0.004 (n 40), mean −0.007 [−0.014, −0.000], 13 / 40 above. So the top-heads concentration is a two-task reading (clinical
+0.111, MuSiQue +0.074) and **programming is unexplained**. Beside it: every trained arm raises own-top-8 recovery alike (untrained
0.063 → CoT-KD 0.099, MISTILL 0.102–0.103, RandHeads 0.103–0.106); at k = 40 the locked ordering stands (RandHeads 0.347–0.350 >
CoT-KD 0.339–0.341 > MISTILL 0.316–0.317; MISTILL − CoT-KD −0.023 replicates the locked −0.023). Replication check: k = 40 medians
within 0.011 of the locked H200 pass (trained arms within 0.004), per-input device differences up to 0.13 on single inputs. The
reading for the author: stamp `review simulation/dt006_k8_reading_2026-10-29.md`. **Step 1 is closed:** the §2 account is out at
both levels; what survives is the task-level correlate (finding 5), n = 1 vs 2 tasks, no tested mechanism. A CodiEsp prediction can
be locked only on those task-level quantities, and must state the domain confound (CodiEsp is clinical coding: clinical-side
quantities + MISTILL > RandHeads discriminates nothing; the off-diagonal outcomes do).

The table `SPLIT.md` (§3 A–E per task), read by the author. If the account holds, the thresholds for §2's prediction are
written into the CodiEsp screen plan before any CodiEsp pilot; if it does not, the next candidate separator is read from the
same table (event margin alone; pool overlap; the student's native deficit) and recorded here. Either way the reading, not the
account, is what goes to the paper draft for review.
