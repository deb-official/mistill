# DT-010 — the positive control: MISTILL on SmolLM3-3B through the current code

> **In the paper (2026-11-18 23:52 EST):** Section 4.5 (one clause: MISTILL retrained through the same code keeps its gain) and Appendix V ("Positive control", Table 71), result id R-D60; merged at stamp a2d55de; the numbers are written by `scripts/paper_numbers_dt009.py`.
> **Status (2026-11-18 08:18 EST; recorded complete at 08:15, commit 182b05f): COMPLETE — both cells REPRODUCE** (PC-R 0.778, PC-T 0.793; all nine DT-008 / DT-009 cells below each per note), so by Section 2 the DT-008 and DT-009 readings stand as recorded (Section 6). Nothing runs. Pre-registered at 7eade76, locked at 8f4276d, before any job. Two cells: MISTILL seed 0's stored checkpoint read again through
> the current chain (PC-R), and MISTILL seed 0 retrained at the current commit (PC-T). Section 2 is fixed before any
> DT-010 job, in the commit that adds this file, and is never edited. Lock: `PLAN/locks/DT-010.lock.json`. Log:
> Section 5. What enters the paper or a response is the author's decision.

## 0. Why

DT-008 and DT-009 trained and read nine cells on SmolLM3-3B with the code of 2026-11-16: RandBoth (seeds 0 and 1),
TU-A (seeds 0 and 1), TU-F, TR0-F, TR1-F, TR0-A and TR1-A. All nine read 0.385 to 0.464 (own-heads P2C knock-in
recovery at k = 40, medians), and each was compared with the three MISTILL seeds (0.789, 0.774, 0.750). Those seeds were
trained in September (seed 0 finished 2026-09-21 04:07) and read in DT-001 §6 with the code of then. No MISTILL seed has
been trained or read through the current code. A change in the training or read code since September that lowers
recovery would lower all nine cells too, and their "below" would then be partly the code's. Both readers of the link
test's round 4 (stamp `reviews/presentation-pass-linktest-round4-2026-11-17.md`) list this as not excluded; Reader 1 ranks
it first ("a failure would undo both runs"). The author asked for both runs on 2026-11-18 (≈ 00:05 EST).

What already argues against drift (DT-009 Section 6, post-hoc point 6): at step 5 TU-A s0 reproduces MISTILL s0's CE,
token KL, interaction loss and row count; TR1-F's logged row counts equal MISTILL s0's at every window; P2 at k = 40 is
level with MISTILL in every new cell; `tests/test_task_icd_regression.py` passes 4 of 4. None of these runs MISTILL
itself through the current code.

## 1. The two cells

| | run name | what | differs from the stored MISTILL s0 cell in |
|---|---|---|---|
| **PC-R** | `SmolLM3-3B__mech_pcread__s0` | MISTILL s0's stored run (`DT-001/runs/SmolLM3-3B__mech__s0`; every file's sha256 in the lock, equal on AICR and Explorer), copied under a new name and read through the current chain: HD-S on the 100 validation traces, then M4 on the 150 test notes | the read code (HD-S and M4) and the card of the read |
| **PC-T** | `SmolLM3-3B__mech_pctrain_t1__s0` | MISTILL s0's recipe retrained at the current commit from the stored targets (`DT-001/targets_mech_dtk`, hash in the lock), seed 0, then the same chain | the training and read code; and, since training is not bitwise reproducible, the draw of GPU nondeterminism |

PC-T's recipe is MISTILL s0's `config.json`: `--arm mech --terms attn,inter`, λ_P1 = λ_P2 = 0.1, k = 40, the student's
ranked heads at the teacher's events, all 493 training notes, two epochs, global batch 8, bf16 weights, `--kl-mode uld`,
`stop_after` 13,500 on an RTX PRO 6000 (MISTILL s0 trained at 117 s per step there, in two segments). It is submitted
through the launcher of every tier-1 cell (`slurm/dt001_grid.sh`, the line of DT-009's AICR copies with `MECH_TARGETS`
the stored set). The chains are DT-009's (`slurm/dt001_s6_arm.sbatch`, `STAGES="hds m4"`, LANES 3, 160 GB).

## 2. Pre-registered outcomes (fixed before any DT-010 job, in the commit that adds this file; never edited)

**Quantity.** As DT-008 and DT-009: own-heads P2C knock-in recovery at k = 40 (M4) on the 150 test notes, on the cell's
own top-40 as ranked by its own HD-S. **Level**: the readout median (`faithfulness2.json`, `P2C.knockin["40"].global`),
the number the MISTILL seeds and the nine cells are reported by. **Comparisons**: per note, each of the nine cells minus
the PC cell (`scripts/m4_paired.per_note`, the values `m4_paired.py` tests); a cell is **below** the PC cell when more
notes are lower than higher and the two-sided sign test gives p < 0.05.

**Per PC cell**, each read on its own (`scripts/dt010/read_pc.sh`, which runs `scripts/dt010/pc_outcome.py`):

| Outcome | Condition | Reading |
|---|---|---|
| **REPRODUCES** | level ≥ 0.70, and all nine cells below the PC cell | the current code gives MISTILL's level, and the nine cells are below a MISTILL made through the same code |
| **DRIFT** | level ≤ 0.60, or any of the nine cells not below the PC cell | the current code does not give MISTILL's level, or the nine cells are not below a MISTILL made through it |
| **PARTIAL** | otherwise (level between 0.60 and 0.70, all nine below) | the nine cells are below a MISTILL made through the same code, by less than the stored cells show |

0.70 is the readers' threshold for a control (link test round 3); 0.60 sits at RandHeads s0's level (0.585) and above
fp32 chain-of-thought distillation (0.541, 0.523).

**What the outcomes mean for DT-008 and DT-009:**

| PC-R | PC-T | DT-008 / DT-009 |
|---|---|---|
| REPRODUCES | REPRODUCES | their readings stand as recorded: the code since September does not explain the nine cells' level |
| REPRODUCES | PARTIAL or DRIFT | the training code has changed what MISTILL reaches: the readings are re-stated against PC-T; under DRIFT they are withdrawn until then |
| PARTIAL or DRIFT | either | the read code has changed: the readings are re-stated against PC-R (and PC-T); under DRIFT they are withdrawn until then |

**Reported beside, deciding nothing:** each PC cell against each MISTILL seed by the paper's reading rule and per note
(median Δ, sign test; Pearson r with seed 0) at P2C k = 40 and 8 and P2 k = 40; the nine cells minus each PC cell at
k = 8 and for P2 at k = 40; PC-T minus PC-R; each PC cell's head rankings against MISTILL s0's stored HD-S
(`scripts/compare_hd.py`: Spearman and top-8 / 16 / 40 overlap per phase); PC-T's losses at steps 5 to 20 and at the end
against MISTILL s0's logged values, and its `config.json` against MISTILL s0's (allowed: paths, the start time, keys
added since); the card of every training and chain; PC-T's task (micro-F1 against MISTILL's seed-averaged notes, valid
rate; `scripts/dt009/read_task.sh`) if its evaluation finishes.

**Expectation, stated and not binding.** PC-R: the weights are the stored ones; HD-S on another card can reorder heads
near the top-40 boundary (DT-009 check 2 measured the cross-hardware floor), so a level within a few hundredths of 0.789
is expected. PC-T: training is not bitwise reproducible; a level near the seeds' range (0.750 to 0.789) is expected.

**Reported whatever it shows.** What enters the paper or a response is the author's decision.

## 3. Checks

1. Before any job (`scripts/dt010/prep_pc.sh`, in `srun -p cpu`): the stored targets (494 files, 493 targets, the hash
   DT-009's log recorded on both clusters); the student head sets' sha256 and no locus file; no directory of either PC
   cell yet; PC-R's copy equal to MISTILL s0's stored run, file by file. It writes `DT-010/prep_ok.txt`, and
   `scripts/dt010/launch_pc.sh` submits only at the commit that file names.
2. PC-T at its first logged steps: `config.json` against MISTILL s0's; steps 5 to 20 against MISTILL s0's (CE, KL, P1 /
   P2 attention, P2 interaction, rows, peak memory).
3. Chains: HD-S on 100 of 100 validation traces and M4 on 150 of 150 test notes; the read refuses otherwise.
4. Loss trajectories hourly; the evaluation through vLLM with no fallback (`~/dt009_ops/eval_check_read.sh`).

## 4. Compute

AICR (no reservation until 2026-12-15): PC-R's chain and PC-T's training on rtx-devel (two GPUs per user); PC-T's chain on
rtx-devel after its training; PC-T's evaluation on rtx-devel, held until that chain has started. Estimates: PC-R's chain
≈ 3.2 h; PC-T's training ≈ 4.1 h, then its chain ≈ 3.2 h. If a job waits more than 45 minutes for a start, the plan is
amended here before anything moves (b200-devel for the training, its card recorded as a difference).

## 5. Log

| When (EST, 2026-11-18) | What |
|---|---|
| 00:14 | Before the pre-registration: MISTILL s0's stored run (`DT-001/runs/SmolLM3-3B__mech__s0`, 9 files, `final/` from 2026-10-31) has every file's sha256 equal on AICR (w0005) and Explorer (c0239); its `metrics.jsonl` gives step 5 at 588.9 s (117.8 s per step: an RTX PRO 6000) and `done` 124 steps, finished 2026-09-21 04:07:31. AICR's next reservation is 2026-12-15. |
| 00:22 | Pre-registration committed (7eade76: this file with Section 2, and `scripts/dt010/`). |
| 00:23 | The reader run end to end at 7eade76 on MISTILL s1 as a stand-in (`read_pc.sh SmolLM3-3B__mech__s1`, output discarded): REPRODUCES, level 0.774, level against MISTILL by the reading rule, Pearson r 0.940 with s0; its per-note pairs equal the DT-009 reads (TU-A s0 minus s1: 15 / 135, p 2.6e-25); P2C top-40 overlap of s1's ranking with s0's 39 of 40. |
| 00:27 | Lock committed (8f4276d: the hashes of 33 code files, the stored checkpoint's nine files, the stored targets, the thresholds, MISTILL s0's step-5 values). Both clusters at 8f4276d. |
| 00:28 | `prep_pc.sh` (srun -p cpu, w0002): stored targets 494 files, 493 targets, hash equal to DT-009's record; student head sets dd4382939121b4b4, no locus file; no directory of either PC cell; PC-R's copy `DT-001/runs/SmolLM3-3B__mech_pcread__s0` equal to MISTILL s0's stored run, 9 of 9 files. `PREP OK` at 8f4276d. |
| 00:29 | Submitted on AICR (`launch_pc.sh`, rtx-devel, RTX PRO 6000): **PC-R** chain 1839848 → continuation 1839849 (afterany); **PC-T** training 1839850 (two-task array, `stop_after` 13,500) → chain 1839852 (afterok) → continuation 1839853; PC-T's evaluation 1839851, held until its chain starts. Arguments as DT-009's AICR copies (`--terms attn,inter --write-norm znote --probe-mode answer --lambda-p1 0.1 --lambda-p2 0.1`, 493 targets, all training notes, no student locus sets). Queue: ours third and fourth among the eligible rtx-devel jobs (priority 160, two of another user's at 601 ahead); all 16 rtx-devel GPUs busy. |
| 00:47–00:49 | **Both started on <node> (RTX PRO 6000), 18 and 20 minutes after submission** (the 45-minute rule of Section 4 did not arise; at 00:40 b200-devel was full with two eligible jobs ahead and rtx-batch had 129, so nothing would have moved). PC-R's chain 1839848 from 00:47:30 (wall 14,400 s, stop_after 12,000, 3 lanes), HD-S first; PC-T's training 1839850_1 from 00:49:12. PC-T's `config.json` at start equals MISTILL s0's except `out`, `started` and keys added since (`event_weight` 1.0, `pool_file` '', `pool_seed` None, `task` icd); `example_ids` equal in set and order; `max_seq` 0 and no `n_skipped` are the trainer's first write of its arguments (line 645 rewrites both after loading; every reference and DT-009 config has 65536 and 0) — checked again after step 5. |
| 01:36 | **Check 2: PC-T reproduces MISTILL s0's logged training at steps 5 to 20** (PC-T / s0): step 5 loss 1.2374 / 1.2373, CE 0.6676 / 0.6676, KL 0.2450 / 0.2451, P1 attention 0.7486 / 0.7486, P2 attention 0.9862 / 0.9859, P2 interaction 1.5114 / 1.5115, rows 549.875 / 549.875, peak 38.379 / 38.379 GiB; step 10 CE 0.6189 / 0.6189, P2 attention 0.6213 / 0.6216; step 15 CE 0.5939 / 0.5939, P2 attention 0.4433 / 0.4433; step 20 loss 1.0181 / 1.0182, CE 0.5649 / 0.5650, P2 attention 0.3648 / 0.3650, P2 interaction 1.5753 / 1.5754, rows 572.475 / 572.475. 116.1 s per step against 115.3. `config.json` after loading: `max_seq` 65536, `n_skipped` 0, `n_examples` 493, as MISTILL s0's. PC-R's chain in HD-S since 00:47. |
| 02:39 | **Check 3 (hourly): PC-T at step 55 still follows MISTILL s0's log.** Over steps 5 to 55 the largest relative difference of any logged term is 0.15% (P1 attention); CE within 0.04%, KL within 0.09%, P2 attention within 0.05%, P2 interaction within 0.01%; rows and peak memory equal at every step (40.551 GiB from step 45, as s0). Step 55 (PC-T / s0): loss 0.9614 / 0.9613, CE 0.5396 / 0.5395, P1 attention 0.5199 / 0.5201, P2 attention 0.2536 / 0.2536, P2 interaction 1.5580 / 1.5581. 117.1 s per step against 116.0. **PC-R's HD-S finished 02:34**: 100 of 100 validation traces (6 full, 94 without the diagnosis, as s0's stored HD-S), contrast calibration PASS (0 / 0). Beside, deciding nothing: its rankings against s0's stored HD-S (`scripts/compare_hd.py`) have Spearman 0.998 / 0.997 / 0.997 (P1 / P2 / P2C), the same top-8 and top-16 in each phase, top-40 overlap 40 / 40 / 39 of 40. M4 from 02:34 (7 of 150 notes at 02:39). One watcher poll failed at 02:01 (ssh); the next succeeded. |
| 03:41–04:01 | **Check 4 (hourly, 03:41): PC-T at step 85 still follows MISTILL s0's log** across the epoch boundary (largest relative difference over steps 5 to 85 still 0.15%, P1 attention; P2 attention 0.07%, P2 interaction 0.03%; rows and peak memory equal; no non-finite value; step 85 CE 0.5412 / 0.5412). 03:42: PC-R's continuation 1839849 held so that it could not re-run the readout during the read; the chain re-runs the readout only when `faithfulness2.json` is missing (`slurm/lambda_dt001_chain.sh`, M4 block), so released at 03:42:53 (dependency and priority as submitted). **PC-R's chain 1839848 COMPLETED** (3:11:22 on <node>): HD-S readout 02:34, M4 readout 03:58:52 on 150 of 150 test notes; no error in its logs. Continuation 1839849 found the readout and ended at once. 04:00: PC-R read (`read_pc.sh` at 7519a6e, w0002) → Section 6. |
| 04:36–04:58 | **PC-T trained.** Segment 1 (1839850_1, COMPLETED 3:47:15) stopped at step 114 at 04:36:18 ("wall budget spent; checkpointed"); segment 2 (1839850_2, <node>) resumed at 04:37:17 (epoch 1, cursor 416, step 114) and saved `final/` at 04:56:24: **124 steps, as MISTILL s0**; `final/` holds s0's six files at the same sizes (`model.safetensors` 6,150,235,096 bytes). Check 5: steps 90 to 110 equal s0's log (over steps 5 to 110 the largest relative difference is 0.15%, P1 attention; loss 0.04%, CE 0.04%, KL 0.09%); no non-finite value. Steps 115 and 120 are not like for like: s0's step-115 line (13,477.6 s, under the 13,500 s budget) is in its first segment, and its second took 932 s against PC-T's 1,146 s for ten steps, so s0's boundary was at step 116 (inferred; its Slurm log is not on scratch). The step-120 lines average different windows (rows 663.3 for s0, 643.3 for PC-T); over them, loss 0.9200 against 0.9127 and CE 0.5196 against 0.5155. PC-T's chain 1839852 eligible at 04:56 and waiting for an rtx-devel GPU (all 16 busy; the scheduler's start estimate 05:22, inside Section 4's 45 minutes); the evaluation 1839851 stays held until the chain starts. |
| 05:00–06:27 | PC-T's chain 1839852 started at 05:00 on <node> (HD-S first; 62 of 100 validation traces at 06:08, PC-R's pace). The evaluation 1839851 released at 05:01 (rtx-devel, 4 h, `dt_eval.sbatch`, no dependency left), started at 05:04 on <node> with vLLM (V1 engine 0.29.0, the Transformers modeling backend for SmolLM3, as DT-009's evaluations 1826754 / 1826755), and COMPLETED at 06:25 (1:20:42; 156 files; `metrics.json`, `las.json`, `mechanism.json` present). Task read at 06:26 → Section 6 (beside). |
| 06:47–08:14 | PC-T's HD-S readout at 06:47:16 (100 of 100 validation traces; contrast calibration PASS, 0 / 0). Beside, its rankings against s0's stored HD-S: Spearman 0.997 / 0.995 / 0.989 (P1 / P2 / P2C), top-16 identical in each phase, top-40 40 / 40 / 40 (against PC-R's 40 / 40 / 39). M4 readout at 08:11:37 on 150 of 150 test notes; **chain 1839852 COMPLETED** (3:11:36 on <node>; no error in its logs); continuation 1839853 found the readout and ended at once. 08:12: PC-T read (`read_pc.sh` at ab6e3c8, w0002) → Section 6. Nothing runs for DT-010. |

## 6. Result against Section 2

### PC-R (`SmolLM3-3B__mech_pcread__s0`): REPRODUCES (read 2026-11-18 04:00 EST)

`scripts/dt010/read_pc.sh` at 7519a6e (srun -p cpu, w0002); the read is `artifacts/DT-010/reads/SmolLM3-3B__mech_pcread__s0.md` on
AICR, with its `.json` and per-note dumps beside it. HD-S and M4 on <node> (RTX PRO 6000). **Level 0.778** (at least 0.70), and
**all nine cells below it per note**:

| cell minus PC-R (P2C, k = 40) | level | higher / lower | sign p | median Δ |
|---|---|---|---|---|
| RandBoth s0 (`mech_randboth_t1__s0`) | 0.385 | 11 / 139 | 2.3e-29 | −0.364 |
| RandBoth s1 (`mech_randboth_t1__s1`) | 0.394 | 15 / 135 | 2.6e-25 | −0.402 |
| TU-A s0 (`mech_tuniA_t1__s0`) | 0.464 | 16 / 134 | 2.2e-24 | −0.291 |
| TU-A s1 (`mech_tuniA_t1__s1`) | 0.460 | 15 / 135 | 2.6e-25 | −0.296 |
| TU-F (`mech_tuni_t1__s0`) | 0.463 | 16 / 134 | 2.2e-24 | −0.298 |
| TR0-F (`mech_trand0_t1__s0`) | 0.407 | 11 / 139 | 2.3e-29 | −0.345 |
| TR1-F (`mech_trand1_t1__s0`) | 0.441 | 12 / 138 | 2.6e-28 | −0.321 |
| TR0-A (`mech_trand0A_t1__s0`) | 0.415 | 13 / 137 | 2.8e-27 | −0.319 |
| TR1-A (`mech_trand1A_t1__s0`) | 0.414 | 12 / 138 | 2.6e-28 | −0.346 |

**Beside, deciding nothing:**

- Against each MISTILL seed (P2C, k = 40; PC-R minus the seed): s0 −0.016 (53 / 97, p 0.0004), s1 −0.008 (63 / 87, p 0.06),
  s2 −0.007 (72 / 78, p 0.68). By the paper's reading rule PC-R is **level** with MISTILL; per-note Pearson r with s0 0.980.
  The stated expectation (a level within a few hundredths of 0.789) holds.
- Post hoc, not a test: against s0 (the same weights), the two reads whose head sets are identical do not differ: P2C k = 8 (top-8
  identical) −0.002 (64 / 85, p 0.10); P2 k = 40 (top-40 identical) −0.000 (74 / 76, p 0.93). The one difference, P2C k = 40
  (−0.016 above), is the read whose top-40 differs from s0's by one head (39 of 40).
- The nine cells minus PC-R at P2C k = 8: all nine lower (median −0.034 to −0.248; sign p at most 0.0008; RandBoth s1 the least).
  At P2 k = 40: none lower; six level, three higher (TU-F +0.014, p 0.007; TR0-F +0.028, p 0.001; TR0-A +0.030, p 0.0001).
- Head rankings against s0's stored HD-S (`scripts/compare_hd.py`): Spearman 0.998 / 0.997 / 0.997 (P1 / P2 / P2C); top-8 and
  top-16 identical in each phase; top-40 40 / 40 / 39 of 40.

### PC-T (`SmolLM3-3B__mech_pctrain_t1__s0`): REPRODUCES (read 2026-11-18 08:12 EST)

`scripts/dt010/read_pc.sh` at ab6e3c8 (srun -p cpu, w0002); the read is `artifacts/DT-010/reads/SmolLM3-3B__mech_pctrain_t1__s0.md`
on AICR, with its `.json` and per-note dumps beside it. Training (two segments, 124 steps), HD-S and M4 on <node> (RTX PRO 6000).
**Level 0.793** (at least 0.70), and **all nine cells below it per note**:

| cell minus PC-T (P2C, k = 40) | level | higher / lower | sign p | median Δ |
|---|---|---|---|---|
| RandBoth s0 (`mech_randboth_t1__s0`) | 0.385 | 9 / 141 | 1.2e-31 | −0.368 |
| RandBoth s1 (`mech_randboth_t1__s1`) | 0.394 | 14 / 136 | 2.8e-26 | −0.389 |
| TU-A s0 (`mech_tuniA_t1__s0`) | 0.464 | 15 / 135 | 2.6e-25 | −0.294 |
| TU-A s1 (`mech_tuniA_t1__s1`) | 0.460 | 15 / 135 | 2.6e-25 | −0.293 |
| TU-F (`mech_tuni_t1__s0`) | 0.463 | 15 / 135 | 2.6e-25 | −0.299 |
| TR0-F (`mech_trand0_t1__s0`) | 0.407 | 6 / 144 | 2.1e-35 | −0.359 |
| TR1-F (`mech_trand1_t1__s0`) | 0.441 | 11 / 139 | 2.3e-29 | −0.334 |
| TR0-A (`mech_trand0A_t1__s0`) | 0.415 | 9 / 141 | 1.2e-31 | −0.322 |
| TR1-A (`mech_trand1A_t1__s0`) | 0.414 | 10 / 140 | 1.8e-30 | −0.343 |

**Beside, deciding nothing:**

- Against each MISTILL seed (P2C, k = 40; PC-T minus the seed): s0 −0.005 (67 / 83, p 0.22), s1 −0.002 (73 / 77, p 0.81), s2 +0.001
  (78 / 72, p 0.68): **level** with every seed; per-note Pearson r with s0 0.980. At P2C k = 8 level with every seed (p at least
  0.06); at P2 k = 40 level with s0 and s2, lower than s1 (−0.004, 60 / 90, p 0.018). The stated expectation (a level near the
  seeds' range, 0.750 to 0.789) holds.
- PC-T minus PC-R: P2C k = 40 +0.009 (86 / 64, p 0.086); k = 8 +0.003 (87 / 63, p 0.06): level.
- The nine cells minus PC-T at P2C k = 8: all nine lower (median −0.042 to −0.249; sign p at most 0.0002; RandBoth s1 the least).
  At P2 k = 40: none lower; seven level, two higher (TR0-F +0.022, p 0.0002; TR0-A +0.025, p 0.001).
- Head rankings against s0's stored HD-S (`scripts/compare_hd.py`): Spearman 0.997 / 0.995 / 0.989 (P1 / P2 / P2C); top-8 7 / 8 / 8;
  top-16 identical in each phase; top-40 40 / 40 / 40 (its P2C top-40, the set M4 reads at k = 40, is s0's).
- Training: equal to s0's logged values to step 110 (largest relative difference 0.15%, P1 attention; Section 5); 124 steps; its
  `config.json` equal to s0's except paths, the start time and keys added since.

**Beside, deciding nothing: its task** (evaluation 1839851 on <node>, vLLM with no fallback or traceback in its logs; 150 test
notes; `~/dt009_ops/eval_check_read.sh` → `scripts/dt009/read_task.sh` at 3719a8d; the read is
`artifacts/DT-009/reads/task_SmolLM3-3B__mech_pctrain_t1__s0.md` on AICR): micro-F1 **0.056** against MISTILL's 0.046 ± 0.013
(three seeds), +0.008 [−0.004, +0.020] against MISTILL's seed-averaged notes (Wilcoxon p 0.31); LAS 0.087 against 0.075 ± 0.010;
valid rate 0.320 against 0.289 ± 0.027; P1 / P2 / P2C position 0.846 / 0.537 / 0.741 against 0.845 / 0.537 / 0.740. Level with
MISTILL.

### Combined reading (Section 2's second table)

**PC-R REPRODUCES and PC-T REPRODUCES: the DT-008 and DT-009 readings stand as recorded; the code since September does not
explain the nine cells' level.** MISTILL's stored checkpoint read through the current chain (0.778) and a MISTILL retrained
through the current code (0.793) are both level with MISTILL by the paper's reading rule, and all nine cells are below each of
them per note (134 to 144 of 150 notes lower). This settles the code question only: what the nine cells show, and its limits,
are DT-008's and DT-009's (their Sections 6). What enters the paper or a response is the author's decision.
