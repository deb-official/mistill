# DT-008 — random heads at random positions on SmolLM3-3B (the fourth cell where the recovery must be built)

> **In the paper (2026-11-18 23:52 EST):** Section 4.5 ("Random heads there do no such harm: they match MISTILL on Qwen3-4B (0.863) but gain nothing on SmolLM3-3B (0.385, 0.394)") and Appendix V, Tables 70 and 71, result id R-D58; merged into the paper's main branch at stamp a2d55de for the final upload of the ICLR 2027 discussion period; the numbers are written by `scripts/paper_numbers_dt009.py`.
> **Status (2026-11-16 15:20 EST): OUTCOME READ — (A2) on both seeds** (Section 6): at P2C, k = 40, RandBoth is below
> every MISTILL seed (medians 0.385 / 0.394 against 0.750–0.789) and below RandHeads on both seeds; the two seeds do not
> differ. Every beside quantity is in (Section 6). Pre-registered and locked at f681816 (04:10
> EST), before any job. Section 2 is never edited. Lock: `PLAN/locks/DT-008.lock.json`. Log: Section 5. What enters the
> paper or a response is the author's decision.

## 0. Why

The paper's ablations ask what carries MISTILL's gain in own-heads recovery of the contrastive decision (P2C): the
teacher's decision positions, the student heads that are supervised, or attention supervision as such
(`PLAN/DT-001-MISTILL.md` §7; paper Sec. 4.5, App. M). The positions × heads square has four cells:

| | at the teacher's events | at random positions |
|---|---|---|
| the student's ranked heads | MISTILL | RandPos |
| forty random heads | RandHeads | **RandBoth** |

On Qwen3-4B all four exist, and RandBoth came out level with MISTILL at k = 40 (0.863; no paired difference from any
MISTILL seed), against its pre-registered expectation. On that student the untrained heads already restore 0.788 and
the k = 40 gain is +0.03 to +0.04 over chain-of-thought distillation. On SmolLM3-3B, where the gain is large (untrained
0.416; bf16 CoT-KD 0.476; MISTILL 0.789 / 0.774 / 0.750), RandBoth was never run. A reviewer's second concern is
that the characterization does not inform the distillation, and two independent readers of the posted reply
(stamp `reviews/presentation-pass-linktest-2026-11-16.md`) both named this cell as a run that would move them. The
author asked for it on 2026-11-16.

## 1. The arms

| | run name | differs from |
|---|---|---|
| **primary** | `SmolLM3-3B__mech_randboth_t1__s0` | `…mech_randheads_t1__s0` in `--positions random` only; `…mech_randpos_t1__s0` in `--heads random` only |
| replicate | `SmolLM3-3B__mech_randboth_t1__s1` | the primary in the seed: another random pool, other random positions, other data order |

Everything else is the SmolLM3-3B recipe of the existing cells (their `config.json`): `--arm mech --terms attn,inter`,
λ_P1 = λ_P2 = 0.1, k = 40, all 493 training notes, two epochs, global batch 8, bf16 weights, `--kl-mode uld`.

- **Random heads** (`mistill.mech.resample_pool`): each pool keeps the ranked pool's weight profile; its heads are
  `random.Random(pool_seed * 104729 + kind offset).sample(ranking, k)`, with `pool_seed` = the training seed. The
  primary therefore draws the pool of RandHeads seed 0 (same function, same seed, same ranking file, whose sha256 is in
  the lock). RandHeads seed 0's `config.json` predates the recording of pools, so the identity is by construction.
- **Random positions** (`train_student.MechArm._randomise`): every supervised row (event or window position) keeps its
  teacher target and is read at a trace position drawn uniformly from the trace tokens, `random.Random(f"{seed}:{example}")`.
  The arm receives as much teacher signal as MISTILL, at the wrong places.

## 2. Pre-registered outcomes (fixed 2026-11-16 04:15 EST, before any job; never edited)

**Primary quantity.** Own-heads P2C knock-in recovery at k = 40 (M4) of the primary arm, on the 150 test notes, on the
arm's own top-40 ranked after training on the 100 validation traces; compared per note with `scripts/m4_paired.py`
(median of the per-note differences, two-sided sign test), as `scripts/read_ablations.sh` reads every tier-A′ cell.

**Reading rule (the paper's, App. M).** A difference from MISTILL is read as an effect only when it holds against
every MISTILL seed (sign test p < 0.05 against each of seeds 0, 1 and 2). A difference from a single-run cell
(RandHeads, RandPos) is read at p < 0.05.

| Outcome at k = 40 | Definition | Reading |
|---|---|---|
| **(A) below MISTILL** | lower than every MISTILL seed | on the student where the recovery must be built, the gain is not reached with random heads at random positions |
| (A1) | (A), and no difference from RandHeads | the positions do not matter for random heads; what RandBoth lacks is the ranked heads at the events |
| (A2) | (A), and below RandHeads | the events matter for random heads too |
| (A3) | (A), and above RandHeads | random positions help random heads; still short of MISTILL |
| **(B) level with MISTILL** | neither lower nor higher than every MISTILL seed | as on Qwen3-4B: the k = 40 gain is reached with neither the events nor the ranked heads; the paper says so for both students |
| **(C) above MISTILL** | higher than every MISTILL seed | as (B), and the ranked configuration is not the best one tested on this student |

**Reported beside the primary, not deciding the outcome.** The same comparisons at k = 8; P2 at k = 40; RandBoth
against RandPos, the untrained student, bf16 CoT-KD (seed 0) and fp32 CoT-KD (seeds 0, 1); the task (micro-F1 against
MISTILL's seed-averaged notes, paired bootstrap) and the valid rate; the M2 lift and the prefix share at P2C.

**The replicate** is read the same way. If its outcome at k = 40 differs from the primary's, the result is reported
as sensitive to the seed and pool, and no outcome is claimed.

**Expectation, stated and not binding.** About RandHeads' level (0.5 to 0.6), outcome (A1): on Qwen3-4B RandBoth did
not differ from RandHeads (−0.006, p 0.46), and SmolLM3-3B's RandHeads restores 0.585. The Qwen3-4B pre-registration
of this arm expected RandPos' level and was wrong.

**Reported whatever it shows.** What enters the paper or a response is the author's decision.

## 3. Checks (each logged in Section 5)

1. Before submission: `DRY=1` prints exactly `--lambda-p1 0.1 --lambda-p2 0.1 --heads random --positions random`.
2. At the first log lines: the run's `config.json` equals RandHeads seed 0's except `positions`, and RandPos seed 0's
   except `heads`, apart from paths, host, start time, the torch build and keys added to the trainer since September.
3. `pools` / `pool_seed_effective` in the new `config.json`: pool seed 0 (primary), 1 (replicate).
4. Loss trajectory: every lane's CE and term losses at steps 5 to 20 and then hourly, against RandHeads' and RandPos'
   recorded `metrics.jsonl` (finite; CE in the family's range).
5. Evaluation: `metrics.json` with n = 150, LAS and M1 present (an evaluation can exit 0 without them).
6. Chain: HD-S on 100 of 100 validation traces; M4 `pass2.done` on 150 of 150 test notes; `faithfulness2.json`.

**Code drift, disclosed.** The reference cells were trained in September (trainer commits of that week); this run
trains at the lock's commit. Trainer changes since then that this configuration passes through: `--pool-seed` /
`--pool-file` and the pool record; the prompt locator's fallback for templates that trim the prompt (regression at
the time: every existing student's offsets unchanged). Run-to-run noise at this size was measured by a same-seed
replicate on other hardware (paper App. L.5: about 0.005 micro-F1; the instrument's cross-hardware floor 0.002 per
note at P2C).

## 4. Compute

Explorer `gpu,multigpu` (H200), which holds every input and every reference cell. AICR, the first choice, estimated
its first start for 2026-11-18 07:42 (`sbatch --test-only`, rtx-devel; rtx-batch 2026-11-18 23:00; b200-devel
2026-11-16 12:36), too late for the paper's 2026-11-18 AoE deadline; Explorer estimated 04:21 to 04:39 today. The
primary is also queued on AICR, as the author asked, and whichever copy finishes training first continues; the other
is cancelled once the winner is verified. Estimated cost per arm from the SmolLM3-3B bottom-40 replicate (AICR,
2026-09-24): training 4 h, evaluation 1.3 h, own-heads chain 3.5 h.

## 5. Log

| When (EST, 2026-11-16) | What |
|---|---|
| 04:10 | Pre-registration and lock committed (f681816) and both cluster checkouts fast-forwarded to it. Check 1: `DRY=1` on both clusters prints `--lambda-p1 0.1 --lambda-p2 0.1 --heads random --positions random` for both seeds. |
| 04:10 | **Explorer** (`gpu,multigpu`, H200; 8 h wall, stop-after 27,000 s): primary train 11903292 → evaluation 11903293; replicate train 11903294 → evaluation 11903295 (`slurm/dt001_grid.sh`, the launcher line of the lock). |
| 04:10 | **AICR** copy of the primary (`b200-devel,rtx-devel`; 4 h wall): train 1816730 → evaluation 1816731. Estimated start 12:36 or later; cancelled once Explorer's training is verified. |
| 04:11 | Primary RUNNING on <node> at commit f681816. Trainer log: 493 examples × 2 epochs, global batch 8, seed 0; pools P1 / P2 / P2C / locus 40 heads each; `heads=random, positions=random, phases=both`. |
| 04:16 | Check 2: the new `config.json` against RandHeads seed 0: the differing keys are `positions` (random / events), `stop_after`, the cluster's paths, and keys added to the trainer since September (`pool_*`, `pools`, `task`, `event_weight`). Against RandPos seed 0: `heads` (random / hd), paths, `probe_every` (0 / 10), `stop_after`, the torch build (2.11.0+cu128 / 2.7.0), and the same added keys. The 493 example ids equal RandHeads'. Check 3: `pool_seed_effective` 0, `pool_source` drawn. |
| 04:27 | Check 4, primary at step 5: loss 2.328, CE 0.667, P1 attention 5.475, P2 attention 7.175, P2 interaction 1.512, peak 41.0 GiB. The reference cells at step 5 (same seed-0 data order): CE 0.667 (RandHeads), 0.668 (RandPos), 0.668 (MISTILL); attention losses 5.787 / 7.494 for RandPos, the other random-position arm. |
| 04:33 | The two dependent evaluations (11903293, 11903295) and the trainings' resume tasks (11903292_2, 11903294_2) cancelled to free Explorer's per-user submit slots for DT-009 (8 per partition). The trainings run in an 8 h wall and need no resume; the evaluations are resubmitted when each training has written `done`. |
| 05:37 | Hourly trajectory check (step 30 of 124, 70 min): primary loss 2.030, CE 0.581 (RandHeads 0.569 and RandPos 0.596 at the same step), attention losses 4.944 / 6.047 and falling as RandPos' did; replicate loss 2.043, CE 0.563. About 2.3 min per step on the H200s: training ends ≈ 09:00. |
| 05:50 | **The AICR copy of the primary is running** (1816730, rtx-devel a-node, since 04:17:15; the scheduler had estimated 2026-11-18). Both copies of the primary now train; the first one verified continues to its evaluation and chain, the other is cancelled or kept as a cross-hardware replicate (`_race_<host>`). |
| 07:04 | **Cell of record, fixed before any output exists.** Section 4's rule stands: the copy of the primary whose training writes `done` first, with its final checkpoint verified, is the cell of record; the other is cancelled if still training, or renamed `…_race_<host>` and left unread. To keep one GPU type within the AICR copy, its resume task (1816730_2) was restricted to rtx-devel (RTX PRO 6000, as task 1). Projection: AICR's task 1 stops at its budget near step 110 at ≈ 08:03 and task 2 finishes ≈ 08:35–08:50 if it starts promptly; Explorer finishes ≈ 09:05 in one segment. |
| 07:04 | Evaluations and chains queued (an independent review of the launch and read plan found the cancelled resume tasks would leave a whole-array dependency unsatisfiable, so the dependencies name task 1): Explorer s1 evaluation 11904914 (gpu-short, `afterok:11903294_1`) and chain 11904915 (gpu, `STAGES="hds m4 m2m3"`, LANES 3, `afterok:11903294_1`); AICR s0 evaluation 1816731 (already queued, `afterok:1816730`) and chain 1817515 (rtx-devel, `afterok:1816730`). Explorer's s0 evaluation and chain are submitted only if the Explorer copy becomes the cell of record. |
| 07:04 | **The read, made explicit (same locked reader).** The review found that `scripts/read_ablations.sh`'s SmolLM3-3B branch pairs against MISTILL seeds 0 and 1 only and lacks RandPos and bf16 CoT-KD as references. Section 2's rule already names all three seeds; the read therefore uses `scripts/m4_paired.py` directly: `--kind P2C --k 40 --pairs <arm>:SmolLM3-3B__mech__s0,<arm>:…__mech__s1,<arm>:…__mech__s2` for the outcome, and the same against `mech_randheads_t1__s0`, `mech_randpos_t1__s0`, `base`, `vanilla_bf16__s0`, `vanilla__s0`, `vanilla__s1` at k = 40 and k = 8 and for P2 at k = 40 beside it; `--m2` for the M2 lift; `read_shares.py` for the prefix share; `read_dt.py` per cell in its own directory for the task. A cell is **below** when all three P2C k = 40 pairs have more notes lower than higher, each with sign-test p < 0.05; **above** the other way; **level** otherwise. |
| 07:09 | The instrument code changed after the reference M6 cells were built (the task registry, Oct 23–24: `attribute_heads.py`, `knockin_bins.py`, `read_attribution.py`, `read_knockin.py`), with the ICD path declared unchanged; `tests/test_task_icd_regression.py` was run on Explorer (CPU): 4 of 4 pass. |
| 08:33 | **The AICR copy of the primary finished training first** (124 steps; task 1 on <node> 03:47:41, task 2 on <node> 00:28:23, both RTX PRO 6000; `final/` with model.safetensors 6.15 GB, bf16; last logged CE 0.533 at step 120). By Section 4's rule it is the cell of record. Its evaluation 1816731 and chain 1817515 started on AICR rtx-devel. |
| 08:36 | The Explorer copy (11903292_1, at step 110 of 124) was cancelled, and its directory renamed `SmolLM3-3B__mech_randboth_t1__s0_race_explorer` after it left the queue; it is not evaluated. The replicate (s1) continues on Explorer (step 105 at 08:34). The DT-008 read is therefore split: s0 on AICR, s1 on Explorer, each against the reference cells on its own cluster (hash-identical on both); the s0–s1 comparison uses the per-note M6 outputs of one cell copied under its own name. |
| 09:06 | The replicate (s1) finished training on Explorer (124 steps); its evaluation 11904914 started on gpu-short (<node>, H200). |
| 09:38 | s0's chain (1817515, rtx-devel, `stop_after` 12,000 s) was at 59 of the 100 validation notes of HD-S after 65 min, so its budget ends ≈ 11:53 inside M4. A continuation was queued (1818157, rtx-devel, `afterany:1817515`); every stage resumes per note and skips what is done. |
| 09:55 | s0's evaluation 1816731 completed (1 h 18 on <node>, RTX PRO 6000). |
| 10:00 | **Where s1's chain runs.** Explorer's chain ticket 11904915 (gpu, 8 h, 96 GB) had no start estimate: the four H200 nodes had at most 20 GB of host memory free each (one held 496 of 500 GB with six GPUs idle). It was cancelled and replaced by three chained two-hour segments on gpu-short (11908423 → 11908424 → 11908425, `afterany`, the same chain, resumable), kept as insurance. The trained run is relayed to AICR (a first relay was stopped at 3.9 GB to give the bandwidth to DT-009's target sets, and its partial copy, which carried a `done` marker beside a truncated model file, was deleted; restarted 10:01), and the chain runs on AICR when a slot frees. If both clusters run it, the chain that finishes first is the cell of record, as for the training. |
| 10:40 | s1's trained run is on AICR (9 files; sha256 of the sorted per-file list equal to Explorer's). Its chain was queued on AICR on whichever devel GPU frees first (1818466 → continuation 1818467, `-p rtx-devel,b200-devel`, `STAGES="hds m4 m2m3"`, LANES 3). Explorer's gpu-short segments (11908423–25) stay queued as insurance. |
| 11:16 | Explorer's first chain segment for s1 (11908423) started on <node> once host memory freed; the AICR copy (1818466) is still queued. The first chain to finish is the cell of record; the other is then cancelled. |
| 11:54 | s0's first chain job reached its budget after M4 (150 / 150 notes at 11:44, readout written) in the m2m3 stage; the freed RTX slot went to s1's AICR chain (1818466, <node>, started 12:03), ahead of s0's continuation 1818157 (m2m3 only, still queued). |
| 12:13 | s1's chain ran on both clusters: AICR at about 1 validation note per minute (9 in its first 9 min), Explorer's gpu-short segment at 0.4 (21 in 56 min). By the author's fairshare rule the Explorer racer was cancelled (11908423–25) and its partial HD-S directory renamed `HD-S-SmolLM3-3B__mech_randboth_t1__s1_race_explorer`, unread; the AICR chain is the cell of record's. AICR's login node timed out on and off between 11:50 and 12:13 (both jump routes); its jobs ran on. |
| 22:15 (Nov 17) | **A time in this file's headers is wrong, found by two independent readers of the results.** The status line of the pre-registered version and Section 2's heading say "04:15 EST"; that time was typed before the commit. Git has the pre-registration commit (f681816, plan and lock) at 04:10:10 EST, and Slurm the first submissions at 04:10:49 (Explorer, 11903292 and 11903294) and 04:10:56 (AICR, 1816730). Section 2 was therefore fixed 39 s before the first job was submitted, and "before any job" holds; Section 2 is not edited. Also for the reading: the replicate (seed 1) is compared with RandHeads seed 0, which is another random pool, so the same-pool comparison with RandHeads is the primary's only. |

Watcher: `poll.sh` on the laptop (detection only; wakes the session on a bad job state, a non-finite loss, a step
threshold, a `done` marker, or hourly).

## 6. Result against Section 2

### Outcome: (A2) on both seeds (read 2026-11-16 15:17 EST)

The primary (s0) and the replicate (s1: another random pool, other random positions, other data order) are each below
every MISTILL seed at P2C, k = 40, and each below RandHeads; they do not differ from each other at that readout. By
Section 2 the outcome is **(A2)**: *on the student where the recovery must be built, the gain is not reached with random
heads at random positions, and the events matter for random heads too.* The stated expectation, (A1), did not hold.
What enters the paper or a response is the author's decision.

### The primary (s0), read 2026-11-16 11:46 EST

Cell of record `SmolLM3-3B__mech_randboth_t1__s0` (trained on AICR, RTX PRO 6000; chain on AICR <node>, RTX PRO 6000;
HD-S finished 10:20, M4 150 / 150 notes 11:44). Read with `scripts/dt009/read_cell.sh` (the explicit `m4_paired.py` lines
of the 07:04 entry) inside `srun -p cpu` on AICR; output `artifacts/DT-008/reads/SmolLM3-3B__mech_randboth_t1__s0.md`
(AICR), per-note dumps beside it.

**Primary quantity, P2C at k = 40, against each MISTILL seed** (RandBoth s0 minus the seed, per note):

| against | notes | median Δ | mean Δ [95% bootstrap] | higher / lower | sign p |
|---|---|---|---|---|---|
| MISTILL s0 | 150 | −0.385 | −0.391 [−0.435, −0.348] | 10 / 140 | 1.8e-30 |
| MISTILL s1 | 150 | −0.373 | −0.393 [−0.436, −0.349] | 12 / 138 | 2.6e-28 |
| MISTILL s2 | 150 | −0.403 | −0.378 [−0.426, −0.329] | 15 / 135 | 2.6e-25 |
| RandHeads s0 (same pool) | 150 | −0.221 | −0.209 [−0.259, −0.158] | 36 / 114 | 1.2e-10 |

Medians over the 150 notes (P2C, k = 40): RandBoth s0 **0.385**; MISTILL 0.789 / 0.774 / 0.750; RandHeads 0.585; RandPos
0.304; untrained 0.416; bf16 CoT-KD 0.476; CoT-KD (fp32) 0.541 / 0.523.

**By Section 2's rule the primary reads (A2):** below every MISTILL seed, and below RandHeads (the events matter for
random heads too). The stated, non-binding expectation was (A1) (about RandHeads' level); it did not hold.

**Beside, deciding nothing** (same file): P2C at k = 8 below every MISTILL seed (124–127 of 150 lower) and below RandHeads
(126 lower); against RandPos +0.067 at k = 40 (87 / 63, p 0.06, not detected) and −0.062 at k = 8 (91 lower, p 0.011);
against the untrained student −0.043 (68 / 82, p 0.29, level); against bf16 CoT-KD −0.097 (103 lower, p 5.6e-06). P2 at
k = 40: not below every MISTILL seed (p 0.06 / 0.011 / 0.12; level by the rule), above RandHeads (+0.125, 122 / 28),
below RandPos (−0.058, 113 lower), above the untrained student (+0.033, 93 / 57). The read side (the chain's m2m3 stage finished inside its first job, 12:02; read 12:16): the M2 lift at P2C is above every MISTILL seed (mean 2.817 against 2.729–2.749; higher on 92 / 95 / 96 of 150, sign p 0.0069 / 0.0014 / 0.00076; medians 2.65 for both); its own top heads put 0.158 of their P2C attention on the trace prefix against MISTILL's 0.439–0.442 (RandHeads 0.284, untrained 0.121, bf16 CoT-KD 0.151), and more on the sink (0.196 against 0.12) and on other chapters' inventory blocks (0.154 against 0.089). the task read (`scripts/dt009/read_task.sh`, read 12:12 on AICR; `artifacts/DT-008/reads/task_SmolLM3-3B__mech_randboth_t1__s0.md`): micro-F1 0.053 against MISTILL's seed-averaged 0.046 (Δ +0.006 [−0.009, +0.023], Wilcoxon p 0.88; RandHeads 0.061, RandPos 0.063, bf16 CoT-KD 0.055); valid rate 0.373 (MISTILL 0.289 ± 0.027); LAS 0.073 (0.075); M1 at P2C 0.729 (0.740).

### The replicate (s1)

Cell of record `SmolLM3-3B__mech_randboth_t1__s1` (trained on Explorer, H200; chain on AICR <node>, RTX PRO 6000; HD-S
12:03–13:50, M4 150 / 150 notes by 15:16). Read 15:17 on AICR (`artifacts/DT-008/reads/SmolLM3-3B__mech_randboth_t1__s1.md`,
`s1_vs_s0.md`).

| against | notes | median Δ | mean Δ [95% bootstrap] | higher / lower | sign p |
|---|---|---|---|---|---|
| MISTILL s0 | 150 | −0.424 | −0.394 [−0.440, −0.348] | 13 / 137 | 2.8e-27 |
| MISTILL s1 | 150 | −0.408 | −0.396 [−0.443, −0.349] | 12 / 138 | 2.6e-28 |
| MISTILL s2 | 150 | −0.396 | −0.381 [−0.429, −0.333] | 13 / 137 | 2.8e-27 |
| RandHeads s0 | 150 | −0.184 | −0.213 [−0.262, −0.164] | 33 / 117 | 3.2e-12 |
| the primary (s0) | 150 | +0.001 | −0.003 [−0.045, +0.040] | 77 / 73 | 0.81 |

Median 0.394 (the primary 0.385). The replicate reads (A2), as the primary does.

Beside, deciding nothing: P2C at k = 8 below every MISTILL seed (96 / 94 / 92 of 150 lower, p ≤ 0.0069) and well above the
primary (0.194 against 0.066 mean; 118 / 32): the top-8 readout differs between the two random pools. P2 at k = 40 not below
every MISTILL seed (p 0.086 / 0.011 / 0.086; level, as the primary). Against RandPos +0.079 (91 / 59, p 0.011), the untrained
student −0.015 (72 / 78, p 0.68, level), bf16 CoT-KD −0.100 (101 lower). The read side (the chain's m2m3 stage finished inside its first job, 15:31; the then-needless continuation 1818467 was cancelled; read 16:24): the M2 lift at P2C is above every MISTILL seed on all 150 notes (mean 3.976 against 2.729–2.749, sign p 1.4e-45 each; median 3.65 against 2.65), far more than the primary's (2.817, 92–96 of 150): the lift differs between the two random pools. Its own top heads put 0.116 of their P2C attention on the trace prefix (the primary 0.158; MISTILL 0.439–0.442).

Beside, the task read (Explorer, 14:51; its evaluation ran there, H200): micro-F1 0.054 against MISTILL's seed-averaged 0.046 (Δ +0.007 [−0.009, +0.023], Wilcoxon p 0.92); valid rate 0.327 (0.289); LAS 0.075; M1 at P2C 0.744 (0.740). `artifacts/DT-008/reads/task_SmolLM3-3B__mech_randboth_t1__s1.md` (Explorer).
