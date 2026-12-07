# DT-009 — the teacher's side of the target: MISTILL on SmolLM3-3B with the teacher's ranked heads replaced

> **In the paper (2026-11-18 23:52 EST):** Section 4.5, its own paragraph ("On SmolLM3-3B, the teacher's ranked heads cannot be replaced by unselected ones"; the identified teacher heads contribute as the source of the target; limits beside it), a clause in the abstract and in Section 1, Appendix V (Tables 70 and 71, "What the control does not show"), a row in the claims table (Table 67); result id R-D59; merged at stamp a2d55de; the numbers are written by `scripts/paper_numbers_dt009.py`.
> **Status (2026-11-17 22:15 EST): COMPLETE — ALL SEVEN CELLS READ — R-attention, R-full and R-selection hold; N and N-attention do not** (Section 6; every cell is below every MISTILL seed at P2C k = 40, medians 0.407–0.464 against 0.750–0.789; reading notes 1–2 beside, and note 1's extension to the random attention-scope arms, added after TR0-A's result). Beside, deciding nothing: all seven task reads in (micro-F1 −0.011 to +0.001 against MISTILL, six of seven below zero, every 95% interval includes zero, the Wilcoxon p below 0.05 for three cells, all lower: TR0-F 0.039, TU-F 0.015, TR0-A 0.026). Post-hoc points beside (Section 6, added 2026-11-17: the two scopes do not differ per note, so the cells are three control targets; no MISTILL seed was run through the current code). Nothing runs. Amendments 1–3 before any training. Section 2 was fixed
> before the control targets existed and is never edited. Lock: `PLAN/locks/DT-009.lock.json`. Log: Section 5.

## 0. Why

Every head control of the paper changes the STUDENT's pool. What the characterization found about the TEACHER enters
the loss only through the targets: the teacher's attention, pooled over its ranked heads (the top-40 of each kind of
decision, softmax weights), read over the span buckets, with the region mass m and the pooled heads' margin
contribution c of the interaction term. No arm varies that pool (paper App. M, "Not run"). Two independent readers of
the answer to a reviewer's second concern (stamp `reviews/presentation-pass-linktest-2026-11-16.md`, rounds 2 and
3) both name this as the run that decides whether the teacher's head-level findings matter to the loss, and gave its
specification before any result. The author asked for the runs on 2026-11-16 (≈ 04:30 EST).

## 1. The control and the arms

**Teacher-side control pools** (`scripts/precompute_targets.py --teacher-heads`, `control_pools`). The event pools P1,
P2 and P2C are replaced; the locus pool of the P1 window (the prose-time set) is kept, so the window rows do not move.

- `uniform`: every head of the ranked pool's own layers, equal weights. No draw. It removes the selection and the
  weighting together.
- `random` (pool seed s): the ranked pool's weight profile carried by forty heads drawn without replacement from the
  ranked pool's own layers, the ranked heads excluded. It removes the selection only.

**Scope of the replacement.** One teacher forward pass per note writes two target sets:

- *attention scope* (`…_attn`): the bucket distribution p through the control pools; m and c through the ranked
  pools, as in MISTILL. Only the attention target changes.
- *full scope*: p, m and c through the control pools. The interaction target changes too; under equal weights c is
  the mean contribution of several hundred heads and is expected to be much smaller than the ranked pool's (reported
  by the divergence check, Section 3).

**Arms.** SmolLM3-3B, the MISTILL recipe of the reference cells (`--arm mech --terms attn,inter`, λ_P1 = λ_P2 = 0.1,
k = 40, the student's ranked heads at the teacher's events, 493 notes, two epochs, batch 8, bf16): only
`--mech-targets` differs.

| | run name | teacher pools | scope | seed |
|---|---|---|---|---|
| **TU-A (primary)** | `SmolLM3-3B__mech_tuniA_t1__s0` | uniform | attention | 0 |
| TU-A replicate | `SmolLM3-3B__mech_tuniA_t1__s1` | uniform | attention | 1 |
| TU-F | `SmolLM3-3B__mech_tuni_t1__s0` | uniform | full | 0 |
| TR0-F | `SmolLM3-3B__mech_trand0_t1__s0` | random, pool seed 0 | full | 0 |
| TR1-F | `SmolLM3-3B__mech_trand1_t1__s0` | random, pool seed 1 | full | 0 |

TU-A is primary because it changes one thing. The full-scope arms are the readers' literal specification ("the
teacher's ranked pool replaced"); TR0-F and TR1-F are the "more than one control pool" both asked for.

## 2. Pre-registered outcomes (fixed 2026-11-16 04:32 EST, commit 443490c, before any control target existed; never edited)

**Quantity.** Own-heads P2C knock-in recovery at k = 40 (M4) on the 150 test notes, on each arm's own top-40 ranked
after training; per-note paired against MISTILL seeds 0, 1 and 2 with `scripts/m4_paired.py`.

**Per cell, by the paper's reading rule** (a difference is read only when it holds against every MISTILL seed, sign
test p < 0.05 against each): **below**, **level** (neither), or **above**.

**Readings.**

| Reading | Condition | What it says |
|---|---|---|
| **R-attention** | TU-A is below on both seeds | the ranked teacher heads' attention is needed as the target |
| **R-full** | TU-F, TR0-F and TR1-F are all below | the teacher's ranking shapes the supervision signal; if R-attention does not also hold, it does so through the interaction target (what the heads write), not through the attention pattern |
| **N** | all five cells are level or above | on this student and at this readout the teacher's ranking is not needed by the loss; the link between the halves is the instrument and the student-side configuration |
| otherwise | | reported cell by cell; no reading is claimed |

The medians are reported against the readers' stated threshold (a control at or below 0.70 against MISTILL's 0.750 to
0.789), which decides nothing here.

**The divergence check, read before any student is trained** (`scripts/dt009/target_divergence.py`). Over the
training notes, per supervised row: total variation and KL(ranked ‖ control) between the bucket distributions; m and
|c| beside. A control **barely differs** from the ranked target when the median KL is below 0.05 nats on both the P2
and the P2C rows (a fifth of the student's remaining P2 attention loss at the end of MISTILL's training, 0.25). For a
control that barely differs, a level cell is read as "the bucket-pooled target is not head-specific at these events",
not as a test of the ranking. The students are trained whatever the check shows.

**Reported beside, deciding nothing:** the same comparisons at k = 8; P2 at k = 40; each cell against RandHeads, the
untrained student and bf16 chain-of-thought distillation; M1 at P2C; the task (micro-F1 against MISTILL's
seed-averaged notes) and the valid rate.

**Expectation, stated and not binding.** None is held with confidence. The student-side controls on this student
(any pool chosen with the instrument recovers 0.67 to 0.84; a random pool 0.585) suggest the student's side matters
more than the target's, which would make N the likelier outcome for the attention scope.

**Reported whatever it shows.** What enters the paper or a response is the author's decision.

## 3. Checks

1. Unit tests of the control pools (`tests/test_dt009_teacher_pools.py`).
2. A two-note GPU pass before the full passes: the second set's m and c reproduce the stored ranked targets
   (`DT-001/targets_mech_dtk`) and its window rows' p equals the ranked set's; the two sets' p agree with each other.
3. The full passes: 493 of 493 notes in each of the six target directories; the same regression over all notes.
4. Each student's `config.json` equals `SmolLM3-3B__mech__s0`'s except `mech_targets`, paths and keys added since.
5. Loss trajectories at steps 5 to 20 and hourly; evaluation and chain outputs as in DT-008.

## 4. Compute

Explorer (`gpu`, `multigpu`, `gpu-short`; H200), where DT-008 runs: AICR's queue starts on 2026-11-18. Per-user limits
(4 running and 8 submitted per partition QOS) are the constraint; the DT-008 evaluations and resume tasks are
cancelled and resubmitted after their trainings to make room.

## 5. Log

| When (EST, 2026-11-16) | What |
|---|---|
| 04:32 | Pre-registration committed (443490c; lock b877245). Unit tests of the control pools: 4 of 4 pass (Explorer, `srun -p short`). |
| 04:36 | Six target jobs submitted on Explorer, two shards per control set: tuni 11903484 / 11903485, trand0 11903486 / 11903487, trand1 11903488 / 11903489. The planned two-note job waited in the same queue, so check 2 is run on the first notes of the full pass instead. |
| 04:40 | The uniform pass started (<node>, <node>): control pools P1 560 heads / 14 layers, P2 560 / 14, P2C 480 / 12; locus 40 / 11 kept; 23 layers captured. |
| 04:46 | **Check 2 on the first six notes.** The recorded ranked pools equal DT-001's; settings equal (k, window, event mode, YaRN, tokenizer, layers, head-set hashes); row layouts equal on every phase; the second set's p equals the first set's exactly. Against the stored DT-001 targets, the values this pass recomputes through the kept pools differ by the forward pass's cross-hardware noise (H200 here, RTX PRO 6000 for the stored set; paper App. L.6 reports the same floor on margins): window rows TV median 0.012; m at most 0.036; \|c\| median 0.025, with rare events up to 3.7 where the margin is near its floor. **Divergence on these six notes** (the full read follows the pass): median KL(ranked ‖ uniform) 0.494 at P1, 0.438 at P2, 0.567 at P2C, against the 0.05 floor; TV medians 0.43 / 0.39 / 0.44. Through the uniform pools the interaction target shrinks as expected: median \|c\| 0.029 / 0.007 / 0.016 against 0.295 / 1.246 / 1.612, region mass 0.038 / 0.068 / 0.117 against 0.086 / 0.284 / 0.483. |

| 05:46 | **Explorer's idle-GPU policy cancelled one target job** (11903485, the uniform set's second shard; `CANCELLED by 0` after 1 h 03 min, 110 of its 250 notes written). The pass is bound by its CPU work: a running target job shows the GPU at 0% utilisation with 100 GB held. Nothing is lost (the pass resumes per note). The remaining notes of that shard were resubmitted as three jobs of at most one hour each (11904218 to 11904220: `SHARD=1/6, 3/6, 5/6`), and a helper on Explorer (`~/dt009_ops/resub.sh`) does the same for any other shard the policy cancels. No workaround that keeps a GPU artificially busy is used. The other five target jobs were still running at 05:51 (1 h 05 to 1 h 12). At 05:51: 235 / 233 / 232 of 493 notes in the three sets. |
| 05:50 | AICR: the copy of DT-008's primary has been training on rtx-devel since 04:17 (the scheduler's estimate of 2026-11-18 was far too late). AICR's `preemptable` partition estimates 23:55 for a target job, so the passes stay on Explorer. |

### Amendment 1 (2026-11-16 04:48 EST, before any student is trained)

The parts of a control target set that the control keeps are copied from the stored DT-001 targets
(`scripts/dt009/splice_kept.py`), so that they are bitwise MISTILL's and the cross-hardware noise of check 2 cannot
enter a comparison: the window rows' p in every control set, and also m and c in the attention scope. The students
train on the spliced sets (`…_sp`). Nothing in Section 2 changes; the divergence check reads the control's own event
rows, which the splice does not touch.

| 05:46–06:40 | Explorer's idle-GPU policy cancelled two target shards (11903485 tuni 1/2 at 05:46, 11903489 trand1 1/2 at 06:40); each remainder was resubmitted as three jobs of at most one hour (`resub.sh`; 11904218–20 and 11904701–03). No note is lost. |
| 06:41 | The stored MISTILL targets are byte-identical on AICR and Explorer (sha256 of the sorted per-file sha256 list, 494 files, `1e4274be…30f1af`), so the splice's stored side equals what the reference seeds trained on. |

### Independent review before any student is trained (2026-11-16, 06:15–06:45 EST)

Three reviewers read the code and the plan independently (no access to the coordinator's conclusions). Reviewer B (the
splice and the divergence check) found nothing blocking: the splice is bitwise right on copied notes (window rows' p equal
to the stored set; in the attention scope m and c equal to the stored set; event rows' p equal to the control); rows are
stored as (pos, pool, ev, w) with P1-phase pools {P1, locus} and P2-phase pools {P2, P2C}, so "pool not in P1/P2/P2C"
selects exactly the window rows; the divergence check's KL direction, grouping and m/c ordering are right. Preview on
partial sets (363–369 notes, 06:31): median KL(ranked ‖ control) at P1 / P2 / P2C = 0.484 / 0.437 / 0.529 (tuni),
0.553 / 0.808 / 1.409 (trand0), 0.531 / 0.976 / 0.657 (trand1): every control clearly differs; no P2 or P2C row falls below
0.05; the window rows' noise floor is KL 0.0013.

### Amendment 2 (2026-11-16 06:42 EST, before any student is trained)

From the review (finding 1, major): nothing stopped a partial splice from reaching training, because the trainer drops
notes without a target file silently. (a) `splice_kept.py` now refuses unless the control's note set equals the stored set
(493 ids) and checks the count it wrote; (b) `target_divergence.py` counts the paths it used to skip silently and takes
`--require-notes 493`, which the pre-registered read uses (it exits 1 on a partial or inconsistent set); (c) the launch
guard: each training is submitted only if its `_sp` directory holds the 493 stored ids and a `mech_config.json` with a
`spliced_from` record; (d) the students train on the spliced sets `DT-009/targets_mech_dtk_tuni_attn_sp`,
`…_tuni_sp`, `…_trand0_sp`, `…_trand1_sp` (Amendment 1), which the lock now names, with the splice script's hash.
Nothing in Section 2 changes.

### Notes for the reading, added before any student is trained (they change nothing in Section 2)

1. **The attention scope is not "one change" in its gradients.** In TU-A the attention target p comes from the uniform
   pools while m and c stay the ranked pools' values. At P2 / P2C the uniform p has a median region mass of 0.074 / 0.110
   against the ranked m of 0.291 / 0.458, so the attention term pulls the student's region mass towards the control while
   the interaction term pulls m_s·c_s towards ranked magnitudes. "Changes one thing" holds for the targets, not the
   gradients.
2. **In the full scope the interaction target nearly vanishes.** Through the control pools the median |c| is 0.003–0.019
   (ranked 1.24–1.58) and m 0.03–0.11 (ranked 0.29–0.46), so in TU-F, TR0-F and TR1-F the interaction term asks the
   student's pooled heads to contribute almost nothing to the margin. A "below" cell under R-full cannot separate "the
   teacher's ranking" from "a near-zero write target"; it shows that the ranked pool is what makes the write target
   meaningful, which is a weaker statement than the attention pattern mattering.
3. **An implementation property of every MISTILL arm (found by Reviewer B; applies to the reference cells too, so it does
   not bias any comparison here).** The row key (kind, code, mention_index, anchor, w) does not name the near-miss, and
   `TG.align` keeps the last row of a repeated key. In the P2 phase of the stored targets, 39,486 of 134,611 rows fall in
   10,422 groups of P2C rows at the same query position that differ in the near-miss mention (sizes 2–26); 29,064 rows
   (21.6% of P2-phase rows) are never used as a teacher target, and each group is supervised with its last row (attention
   target KL(used ‖ own) median 0.012; c differs by a median of 0.17). It is recorded for the author; it is not changed here,
   because changing it would break comparability with the reference cells.

### Amendment 3 (2026-11-16 06:56 EST, before any student is trained): two attention-scope random arms

Reviewer A (control pools, two-scope write path) found nothing blocking: pools, settings, layouts and the default path are
as specified (an end-to-end CPU test on a tiny model passed 31 of 31 checks, including resume and sharding); the stored and
control passes agree in everything but the replaced parts. Its major finding is the one recorded in the reading notes above:
in the full scope the interaction target almost disappears (median |m·c| at P2C: ranked 0.75; tuni 0.0020, trand0 0.00009,
trand1 0.0012), so a "below" under R-full would follow from a near-zero write target alone. The only arm that removes the
selection of heads without collapsing the interaction target is a random pool in the attention scope, and both readers of
the link test asked for at least two random pools for a null. Two arms are therefore added, one seed each:

| | run name | targets |
|---|---|---|
| TR0-A | `SmolLM3-3B__mech_trand0A_t1__s0` | `DT-009/targets_mech_dtk_trand0_attn_sp` (random, pool seed 0, attention scope) |
| TR1-A | `SmolLM3-3B__mech_trand1A_t1__s0` | `DT-009/targets_mech_dtk_trand1_attn_sp` (random, pool seed 1, attention scope) |

**Readings added (fixed now, before any training; the readings of Section 2 are unchanged and are read on their own cells):**

| Reading | Condition | What it says |
|---|---|---|
| **R-selection** | TR0-A and TR1-A both below every MISTILL seed | replacing the teacher's ranked heads by arbitrary heads with the same weight profile harms the attention target; with R-attention also holding, the ranked teacher heads' attention is needed as the target |
| **N-attention** | TU-A (both seeds), TR0-A and TR1-A all level or above | in this setting the attention target is not specific to the teacher's ranked heads |
| otherwise | | reported cell by cell |

**Further notes for the reading (Reviewer A):** a random pool excludes only its own kind's ranked heads, so a few ranked
heads of other kinds fall in (largest: one ranked locus head with weight 0.170 in trand0's P2 pool); this biases a random
control slightly towards the ranked target, so "level" is slightly more likely. The DT-001 targets were computed before two
code changes (d22886e, fp32 reassociation; 1f3c0f0, bounded search in `_buckets_in`); events, rows and keys are identical
and P1 m reproduces within noise, so the stored targets stand.

**Compute.** Evaluations may run on Explorer `gpu-short` (H200, 2 running per user, 2 h wall) as well as `gpu` and
`multigpu`, so that the trainings and own-heads chains keep the longer partitions. Every evaluation records its card type.

### The launch layout (review of the launch plan, 2026-11-16 07:06 EST)

The review found the planned submission would not fit Explorer's per-user limits (8 submitted, 4 running per partition
QOS; a two-partition job counts in both; each launcher arm was a two-task array plus an evaluation), and the launcher stops
at the first refused submission. The layout used: one-task training arrays (`SBATCH_ARRAY_INX=1`; a training fits its 8 h
wall in one segment, ≈ 4.8 h); TU-A s0 and s1, TR0-A and TR1-A on multigpu; TU-F, TR0-F and TR1-F on gpu; every
evaluation on gpu-short (H200, 2 h wall; a SmolLM3-3B MISTILL evaluation took 1 h 02 on an H200); the environment
variables the job bodies read are unset at submission. The chains (`STAGES="hds m4"`, LANES 3, as the reference cells)
follow each training. Check 4's allowed `config.json` differences also include `stop_after` (27,000 against 13,500) and the
seed of TU-A s1. Each training is submitted only through the review's guard (`dt009_guard`: the 493 stored ids, the trainer-read
settings of `mech_config.json` equal to the reference's, the splice record with 493 notes and the expected scope, the
expected teacher control and pool seed, the student head sets' hash, no student locus file).

### The pre-registered divergence check (read 2026-11-16 07:17 EST, before any student is trained; full sets, 493 of 493 notes)

`scripts/dt009/target_divergence.py --require-notes 493` on the raw sets (counts: 493 notes, nothing missing or
mismatched; with `--control-attn`, every attention-scope file loaded once):

| control | median KL(ranked ‖ control) at P1 / P2 / P2C | median TV at P1 / P2 / P2C | m ranked / control at P2C | \|c\| ranked / control at P2C | rule |
|---|---|---|---|---|---|
| tuni | 0.484 / 0.437 / 0.528 | 0.423 / 0.390 / 0.420 | 0.457 / 0.109 | 1.611 / 0.016 | **differs** |
| trand0 | 0.552 / 0.806 / 1.417 | 0.429 / 0.481 / 0.625 | 0.457 / 0.030 | 1.611 / 0.003 | **differs** |
| trand1 | 0.531 / 0.976 / 0.663 | 0.435 / 0.568 / 0.455 | 0.457 / 0.080 | 1.611 / 0.012 | **differs** |

No P2 or P2C row of any control has TV below 0.05. Window rows (pool kept): median TV 0.012 (the cross-hardware floor),
copied from the stored set by the splice. Every control therefore differs clearly from the ranked target, so a level cell
is a test of the ranking, not of a target that did not change. Outputs: `DT-009/divergence_<s>.json`.

### Splice and launch (2026-11-16 07:17 EST)

Six splices (`…_tuni_attn_sp`, `…_tuni_sp`, `…_trand0_sp`, `…_trand1_sp`, `…_trand0_attn_sp`, `…_trand1_attn_sp`): 493
notes each; 155,112 event rows keep the control's p and 164,008 window rows take the stored p; in the attention scope m
and c are the stored ones. Every set passed the guard. Submitted on Explorer (one-task arrays; evaluations on gpu-short):

| arm | training | evaluation |
|---|---|---|
| TU-A s0 / s1 | 11905022 / 11905024 (multigpu) | 11905023 / 11905025 |
| TR0-A | 11905026 (multigpu) | 11905027 |
| TR1-A | 11905028 (multigpu) | 11905029 |
| TU-F | 11905030 (gpu) | 11905031 |
| TR0-F | 11905032 (gpu) | 11905033 |
| TR1-F | 11905034 (gpu) | 11905035 |

The chains (`STAGES="hds m4"`, LANES 3) follow each training.

### Queue (2026-11-16 08:18 EST)

TU-A s0 started 07:55 (step-5 check: CE 0.667 against MISTILL s0's 0.668, P2 interaction 1.512 against 1.511, as expected
with the ranked m and c; P1 / P2 attention 0.809 / 1.021 against 0.749 / 0.986; config.json differs from the reference only
in `stop_after`; 493 notes, ids equal). The six other trainings wait behind eight other users' H200 jobs of higher
priority; one H200 node's memory is fully allocated, so its free GPUs cannot be used; the scheduler's estimates run from
23:48 tonight to tomorrow 11:55. Following the routing rule (queue wait over 30–45 min → Lambda), a Lambda 1×H100 was
listed at 08:16 but had no capacity at launch; the only fitting Lambda type available is the 48 GB A6000, which is likely
slower than the queue (peak memory of these trainings 38–43.5 GiB; step time unmeasured on Ampere). Lambda is polled every
3 min for an x86 H100 / H200 / B200; AICR's B200 queue holds 504 pending jobs. The Explorer tickets are kept: their
priority rises with age (weight 5000).

### AICR copies and the cell of record (2026-11-16 09:26 EST, fixed before any output exists)

At 09:20 the six waiting trainings still had no start on Explorer, Lambda listed no fitting GPU (A10 and A100 40 GB
only; peak memory 38–43.5 GiB), and AICR's batch partitions estimated a one-GPU start on 2026-11-19 (rtx-batch) and
2026-11-20 (b200-batch). AICR's devel partitions (2 GPUs per user on each of b200-devel and rtx-devel, 4 h wall) start
promptly, as DT-008's copy showed. Copies of the waiting arms are therefore trained on AICR, from the same spliced
target sets, relayed Explorer → laptop → AICR and verified by the sha256 of the sorted per-file sha256 list. The two
clusters run the same code (1ee4b03); the trainer reads only `window`, `k` and the teacher's name from
`mech_config.json`, no path. Each AICR copy passes the same guard on AICR (`~/dt009_ops/launch_aicr.sh`); the one
change in AICR's copy of the guard is that `spliced_from.stored` may name Explorer's path of
`DT-001/targets_mech_dtk`, since the two stored sets are byte-identical (06:41). Training on b200-devel (B200) with
`stop_after` 13,500 as the reference cells, both tasks of the two-task resume array on b200-devel (one GPU type per
copy); evaluation and chain on AICR, card type recorded.

**Cell of record (DT-008's rule).** For each arm, the copy whose training writes `done` first, with its final checkpoint
verified, is the cell of record. The other copy is then cancelled if waiting or training, or renamed `…_race_<host>` and
left unread; its evaluation ticket is cancelled. Until an AICR copy has finished, the Explorer tickets are kept.

**Order of the AICR copies** (compute order only; every arm is run and read): TU-A s1 (the primary's replicate), then
the full-scope arms TR0-F, TR1-F and TU-F (R-full and N need all three), then TR0-A and TR1-A. TU-A s0 stays on
Explorer (training since 07:55); its chain runs wherever a slot is first free.

**A rented Lambda copy** (the routing rule: a queue wait over 30–45 min moves a lane to Lambda when a fitting x86 GPU is
listed; a launch loop has polled since 09:35) follows the same rule and the same guard, with two differences recorded
here before any box exists: its training has no time budget (`stop_after` 0, one segment, as a box has no wall), and its
own-heads chain runs on the box (`scripts/dt009/lambda_box_arm.sh`: the same `slurm/lambda_dt001_chain.sh` the cluster
chains run). The trained run, HD-S and M6 outputs are pulled back to AICR and verified by file count and bytes before the
box is torn down; MIMIC inputs leave the box with it.

| When (EST) | AICR copies |
|---|---|
| 09:28 | TU-A s1 submitted on AICR (training 1818114, b200-devel, two-task array; evaluation 1818115, rtx-devel); guard OK. Training started 09:29 on <node> (B200). |
| 09:42 | TU-A s1 step-5 check against MISTILL s1's step 5: CE 0.6519 / 0.6522, KL 0.2407 / 0.2406, P2 interaction 1.6583 / 1.6583 (m and c are the ranked ones in the attention scope), P1 / P2 attention 0.826 / 1.008 against 0.766 / 0.977 (the control target), peak 39 GiB. 85 s per step on the B200 (MISTILL s1's reference: 117 s) → training ends ≈ 12:25. |
| 09:43 | TR0-F targets relayed (sha256 of the sorted list equal, 494 files) and submitted on AICR (training 1818167, b200-devel; evaluation 1818168, rtx-devel); guard OK. The four other sets are being relayed. |
| 09:40 | The reference cells' KNOCKIN logs do not record a card type, and they were produced on several clusters and boxes; chains of the DT-009 cells run on whichever free slot comes first (RTX PRO 6000, B200, H200 or H100); each chain's log records its host, and so its card, and the read lists it. |
| 09:55 | TR0-F step-5 check against MISTILL s0's step 5: CE 0.6675 / 0.6676, KL 0.2451 / 0.2451; P2 interaction 0.0000 against 1.5115 (in the full scope the interaction target nearly vanishes, as the divergence check showed: \|c\| at P2C 0.003 against 1.611); P1 / P2 attention 0.820 / 1.483 against 0.749 / 0.986; peak 38.4 GiB; 88 s per step on a B200. TU-A s1 at step 15 still matches MISTILL s1 where it should (CE 0.5897 / 0.5908, P2 interaction 1.5876 / 1.5871; P2 attention 0.616 / 0.426). |
| 09:56 | TR1-F relayed (hash equal) and submitted on AICR rtx-devel (training 1818283, both tasks of its array on rtx-devel, RTX PRO 6000; evaluation 1818284); guard OK. The devel partitions are shared: at 09:57 all 16 devel GPUs were allocated (rtx-devel: 14 running jobs, 138 pending; b200-devel: 408 pending). Our pending jobs rank near the top by fairshare, but a slot is not guaranteed when one of ours ends. |
| 10:00 | Explorer's evaluation tickets of TU-A s1, TR0-F and TR1-F (11905025, 11905033, 11905035; each waiting on an Explorer training that has not started) were cancelled to free gpu-short submissions; the Explorer training tickets stay as the insurance, and if one of them becomes the cell of record its evaluation is resubmitted. Explorer's H200 nodes are short of host memory (≤ 20 GB free per node), so Explorer evaluations and chains may also wait. |
| 10:00 | TR1-F's training started on <node> (RTX PRO 6000). |
| 10:10 | TU-F relayed (hash equal) and submitted on AICR (training 1818344, b200-devel, both tasks there; evaluation 1818345); guard OK. Chains queued behind their trainings on whichever devel GPU frees first (`-p rtx-devel,b200-devel`, `STAGES="hds m4"`, LANES 3, each with an `afterany` continuation since a chain can outlast the 4 h wall): TU-A s1 1818346 → 1818347, TR0-F 1818348 → 1818349. The AICR evaluations (1818115, 1818168, 1818284, 1818345) are held so that the chains, which carry the pre-registered quantity, take the next slots; they are released as slots allow. Order of the next AICR slots: DT-008 s0's continuation, TU-F's training, the two chains. |
| 10:23 | **A Lambda box for TR0-A.** The launch loop caught a `gpu_1x_h100_pcie` (us-west-3; H100 PCIe 80 GB, driver 570.148.08, 26 CPUs, 221 GB, x86_64). AICR's Lambda public key authorised on it (the box holds no cluster credential); the path MTU to AICR's egress capped at 1500. Staged from AICR: the repo as `git archive` of 8c1688c (no data or weights in it), the student, the dtk and tr006k data, TR-008, TR-007, DT-000's targets, the student head sets, the TR0-A set (guard OK on AICR first) and the teacher's tokenizer files. Environment: the unmodified cluster lock (torch 2.11.0+cu128, transformers 5.16.1; CUDA available). AICR's `push-to-lambda.sh` prints a false "OK" (its awk quoting fails and it compares two empty strings), so the staging is checked independently (`verify_box.sh`: per path the sorted list of files and sizes on both sides; content hashes of the target set and the student's weights). A second loop looks for a box for TR1-A. |
| 10:33 | The box's staging verified independently against AICR: 11 of 11 checks equal (per path the sorted list of files and sizes for the student, dtk, tr006k, TR-008, TR-007, DT-000's targets, the student head sets and the TR0-A set; content hashes of the TR0-A set, the student's weights and the student head sets). |
| 10:34 | TR0-A's training started on the box (`scripts/dt009/lambda_box_arm.sh SmolLM3-3B__mech_trand0A_t1__s0 trand0_attn_sp 0`, `stop_after` 0, commit 8c1688c); same pools and settings lines as the AICR copies; GPU at 98%. Its Explorer ticket 11905026 stays until the box copy finishes (DT-008's rule). |
| 10:39 | **A second Lambda box for TR1-A** (`gpu_1x_h100_pcie`, us-west-3; the same card, driver and image as the first). Set up and staged the same way (repo `git archive` of 22c97d9: code identical to 8c1688c, the commits between them only edit the plans); TR1-A's set passed the guard on AICR; the independent check: 11 of 11 equal. Training started 10:48 (`SmolLM3-3B__mech_trand1A_t1__s0`, `trand1_attn_sp`, seed 0). Its Explorer ticket 11905028 stays until this copy finishes. With both boxes, every DT-009 training is now running or queued: TU-A s0 (Explorer), TU-A s1, TR0-F, TR1-F (AICR, running), TU-F (AICR, next B200), TR0-A and TR1-A (Lambda). |
| 10:49 | TR0-A step-5 check on the box against MISTILL s0's step 5: CE 0.6677 / 0.6676, KL 0.2453 / 0.2451, P2 interaction 1.5116 / 1.5115 (the attention scope keeps the ranked m and c); P1 / P2 attention 0.820 / 1.484, equal to TR0-F's (the same pool seed's attention target); peak 38.4 GiB. 167 s per step on the H100 PCIe (B200 85 s, RTX PRO 6000 117 s): TR0-A's training ends ≈ 16:20 and TR1-A's ≈ 16:35; their chains follow on the boxes (≈ 4 h). |
| 11:05 | Step-5 checks of TR1-A (box 2) and TR1-F (AICR, RTX PRO 6000) against MISTILL s0's step 5: CE 0.6673 / 0.6673 / 0.6676, KL 0.2451 / 0.2452 / 0.2451; P2 interaction 1.5116 for TR1-A (attention scope: ranked m and c) and 0.0001 for TR1-F (full scope); P1 / P2 attention 0.809 / 1.040 in both (pool seed 1's attention target; pool seed 0's gives 0.820 / 1.484); peak 38.4 GiB. TR1-F runs 118 s per step: task 1 stops at its budget ≈ 13:45 near step 114, task 2 finishes ≈ 14:10. |
| 11:10 | **TU-A s0 cancelled by Explorer's idle-GPU policy** (11905022_1, `CANCELLED by 0` at 11:10:25 after 3 h 14 min, at step 80 of 124; the policy that cancelled the target shards this morning). Its evaluation (11905023) and chain (11908087) left the queue with it. The run keeps its end-of-epoch-0 checkpoint (10:22, step 62: model, optimiser, scheduler, RNG and data cursor; the epoch order depends only on seed and epoch), so it resumes there. |
| 11:01–11:10 | H200 capacity opened on Explorer and five Explorer copies started: TU-A s1, TR0-A, TR1-A, TU-F, TR0-F. |
| 11:16 | **The Explorer racers whose primaries were healthy elsewhere were cancelled** (the author's standing rule of 2026-09-23: Explorer fairshare is not spent on insurance copies; cancel an Explorer racer once its primary is past its first logged steps with the loss falling): TU-A s1 (AICR copy at step 70, CE 0.652 → 0.524), TR0-F (AICR at step 60, CE 0.668 → 0.549), TR0-A (Lambda at step 15, loss 1.295 → 1.121) and TR1-A (Lambda at step 10, loss 1.249 → 1.143), with TR0-A's and TR1-A's evaluation tickets; TR1-F's pending Explorer ticket too (AICR copy running). No output of any copy existed. Their directories were renamed `…_race_explorer` (0–1 metrics rows each), unread. TU-F's Explorer copy (started 11:05) is kept: its AICR copy has not started. |
| 11:16 | TU-A s0 resubmitted on Explorer as launched (guard OK; one-task array on multigpu, 8 h wall, `stop_after` 27,000; training 11909703, evaluation 11909704 on gpu-short); it resumes from the step-62 checkpoint on an H200, the card of its first segment. |
| 11:18 | TU-A s0 resumed: `resumed at epoch 1 cursor 0 step 62` (<node>). |
| 12:18 / 12:32 | **TU-A s1 and TR0-F finished training on AICR first** (task 1 2 h 49 / 2 h 48 on B200, 124 steps; task 2 exited at once on `done`): by the rule they are the cells of record (their Explorer racers had been cancelled at 11:16). Their chains followed on the freed slots: TU-A s1 1818346 (<node>, from 12:44); TR0-F 1818348 waits for the next slot. |
| 12:20 | TU-F's AICR copy started (1818344, <node>, B200). Steps 5–20 against MISTILL s0's: CE 0.6673 / 0.6676 → 0.5648 / 0.5650; P2 interaction 0.0000 (full scope, uniform: \|c\| at P2C 0.016 against 1.611); P1 / P2 attention 0.809 / 1.021 at step 5, equal to TU-A s0's (the same uniform target); loss 1.095 → 0.886; 88 s per step → ends ≈ 15:20. |
| 12:53 | TU-F's Explorer racer (11905030, step 45; its AICR copy past step 20 with the loss falling) and its evaluation ticket were cancelled by the author's fairshare rule; directory renamed `SmolLM3-3B__mech_tuni_t1__s0_race_explorer` (9 metrics rows), unread. Explorer now runs only TU-A s0. TR0-A on box 1 at step 45 (≈ 183 s per step since step 5 → ends ≈ 16:55). |
| 13:07 | The Lambda trainings are bound by one CPU core (the trainer at 100% of a core; GPU utilisation alternating between full bursts and idle), so the H100 PCIe boxes run ≈ 185 s per step against 88 s on a B200: TR0-A ends ≈ 16:55, TR1-A ≈ 17:10. Nothing is changed in the trainer. |
| 13:42 | **TU-A s0 finished training on Explorer** (124 steps; the resumed segment 2 h 25 on <node>, H200; final CE ≈ 0.52). Its evaluation 11909704 started on gpu-short (<node>); its run is relayed to AICR (from 13:44) for the chain, which has no other home. |
| 14:02 | **TR1-F finished training on AICR** (task 1 3 h 47 at its budget, task 2 16 min, both on <node>, RTX PRO 6000; its Explorer racer had been cancelled at 11:16): the AICR copy is the cell of record. TR0-F's chain took the freed slot (1818348, <node>). |
| 14:14 | TU-A s0's run on AICR (9 files, sha256 of the sorted list equal to Explorer's); its chain queued on AICR (1820863 → 1820864, `-p rtx-devel,b200-devel`, `STAGES="hds m4"`, LANES 3). Order of our pending chains: the primary's first; TR1-F's and TU-F's chains set to nice 5 (priority 156 against the primary's 161). Our fairshare priority on AICR has fallen from 185 to 161 while other users' rose (715, 633, 572; two of those users are at their 2-GPU limit), so our pending jobs rank about third on each devel partition. |
| 15:08 | **TU-F finished training on AICR** (2 h 48 on <node>, B200; its Explorer racer had been cancelled at 12:53): the AICR copy is the cell of record. The freed B200 went to TU-A s0's chain (1820863, <node>), as ordered. Running on AICR: the chains of TU-A s0, TU-A s1 (since 12:44), TR0-F (since 14:02) and DT-008 s1; queued: TR1-F's and TU-F's chains, then the held evaluations. All seven DT-009 trainings are now done except TR0-A and TR1-A (Lambda, ≈ 16:35 / 16:50). |
| 15:13 | **TU-A s1's chain ran out of host memory** (1818346, `OUT_OF_MEMORY` after 2 h 31 on <node>; the batch step's MaxRSS 100.6 GB against the 96 GB requested; in HD-S with 84 of the 100 validation notes done, which are kept: the passes resume per note). Its continuation 1818347 and every other pending chain job were raised to 160 GB before starting (the devel nodes hold ≈ 2.3 TB); 1818347 resumed at 15:15 on <node>. |
| 15:16 | Chains run ≈ 1.7 times slower on the shared B200 node than on the RTX nodes (HD-S ≈ 0.56 validation notes per minute on <node> / <node> against 0.9–1.0 on <node> / <node>; the passes are bound by single CPU cores). TU-A s0's chain, 7 min into HD-S on <node> (3 notes, kept), was cancelled and its continuation (1820864) restricted to rtx-devel; DT-008 s1's m2m3 continuation (1818467, short) was restricted to b200-devel. TU-A s0's chain started 15:32 on <node> (RTX PRO 6000; continuation 1822666 behind it). TR1-F's chain took the freed B200 (1819821, <node>, 15:16). |
| 16:13 | **TR0-A finished training on Lambda box 1** (124 steps, 5 h 39 in one segment; its Explorer racer had been cancelled at 11:16): the box copy is the cell of record. Its chain (HD-S then M4, LANES 3) started on the box at once. |
| 16:26 | **TR1-A finished training on Lambda box 2** (124 steps, 5 h 37; its Explorer racer had been cancelled at 11:16): the box copy is the cell of record; its chain started on the box. **All seven DT-009 trainings are done**: TU-A s0 (Explorer), TU-A s1, TR0-F, TR1-F, TU-F (AICR), TR0-A, TR1-A (Lambda). Chains: TR0-F, TU-A s0 (<node> / <node>, RTX), TU-A s1, TR1-F (<node> / <node>, B200), TR0-A, TR1-A (the boxes); TU-F's queued. |
| 17:14 | TR0-F's chain finished (1818348, 3 h 12 on <node>; read, Section 6); its needless continuation cancelled; TU-F's chain took the slot (1820107, <node>, RTX). The four AICR evaluations (TU-A s1, TR0-F, TR1-F, TU-F) were released onto b200-devel only, so that the RTX slots stay with the chains' continuations; each records its card. |
| 18:11 | TU-A s1's chain finished (continuation 1818347, 2 h 56 on <node>; read, Section 6). |
| 18:18 | **The box chains are much slower than the trainings suggested**: TR0-A's HD-S at 42 of 100 validation notes after 2 h 05 (0.34 per minute against ≈ 1 on AICR's RTX nodes; the passes are single-core-bound and the boxes' cores are slow), so the box chains would end ≈ midnight to 01:00. Both trained runs were pulled to AICR (`DT-001/runs/…trand0A…` and `…trand1A…`, 9 files each; sorted list and content hashes equal on both sides; 18:22–18:26), and racing copies of their chains were queued on rtx-devel (TR0-A 1824488 → 1824489, TR1-A 1824490 → 1824491, 160 GB). The box chains continue as insurance; by the rule, the chain that finishes first is the cell's, the other is renamed `…_race_<host>` and left unread; each box is torn down once its outputs are no longer needed and anything kept is pulled back and verified. |
| 18:40 | TU-A s0's chain finished (1820864, 3 h 08 on <node>; read, Section 6: R-attention). TR0-A's AICR chain started on the freed RTX slot (1824488, <node>, 18:41). |
| 19:18 | TR1-F's chain reached the 4 h wall on <node> (`TIMEOUT`: HD-S done 17:58, M4 at 109 of 150 notes; the knock-in pass's budget counts from its own start, so it does not stop before the job's wall). The finished notes are kept; its continuation (1819822, 160 GB) resumes M4. |
| 19:54 | **TU-A s1's evaluation failed on <node>** (1818115): vLLM could not start on the B200 (`FileNotFoundError: ninja`: its kernel JIT needs `ninja`, which the AICR nodes lack — a known limit, playbook lessons 43 and 77: evaluations are rtx-devel only until a B200 smoke passes, and an HF-generate fallback is never kept, being another engine than every other arm's), fell back to HF generate and ran out of host memory (50.3 GB against 48 GB) after 1 h 30 with no generation written. Moving the evaluations to b200-devel at 17:14 was a mistake. The empty folder was set aside (`…tuniA_t1__s1_hf_fallback_oom_b200`); the three other evaluations were returned to rtx-devel and held, and TU-A s1's was resubmitted there (1826257, held): they run after the chains. |
| 20:25 | TU-F's chain finished (1820107, 3 h 11 on <node>; read, Section 6); its needless continuation cancelled. TR1-F's continuation resumed M4 on <node> at 20:11; TR1-A's AICR chain started on <node> at 20:28 (racing box 2's). Evaluations of TR0-A and TR1-A submitted on rtx-devel, held (1826754, 1826755): six evaluations wait for the chains. |
| 21:52 | **TR0-A's AICR chain finished first** (1824488, 3 h 11 on <node>; read, Section 6): the AICR copy is the cell of record; its continuation (1824489) found nothing left to run and exited. Box 1's chain (M4 at ≈ 55 of 150 notes) was stopped at 21:56; what the box wrote was pulled to AICR as `HD-S-SmolLM3-3B__mech_trand0A_t1__s0_race_lambda` (503 files, complete) and `M6-SmolLM3-3B__mech_trand0A_t1__s0_race_lambda` (208 files, partial), unread, with the box's logs (`_lambda_logs/dt009-box1/`); each was verified on both sides by the sorted list, the file count and the content hash (`aicr_pull_race.sh`), and AICR's trained run still equals the box's. Box 1 terminated at 21:59 (launched 10:23: ≈ 11 h 36). |
| 22:01 | The six held evaluations released on rtx-devel (TR0-F 1818168, TR1-F 1818284, TU-F 1818345, TU-A s1 1826257, TR0-A 1826754, TR1-A 1826755; vLLM; one runs beside TR1-A's chain under the two-GPU cap, then two). TR1-A's two chains race: box 2's M4 at 46 of 150 notes at 22:00 (≈ 0.94 per minute → ≈ 23:50); AICR's (1824490, <node>) finishing HD-S, then M4 (≈ 1.7 per minute → ≈ 23:45). |
| 23:40 | **TR1-A's AICR chain finished first** (1824490, 3 h 11 on <node>, done 23:40:13; read, Section 6: R-selection); box 2's chain had started 147 of its 150 M4 notes and had no output yet: it is left to finish (minutes), then pulled to AICR as `…_race_lambda`, unread, before the box is terminated. The needless continuation (1824491) cancelled. TR0-F's evaluation finished (1818168, 1 h 21 on <node>, vLLM; task read, Section 6); TR1-F's and TU-F's run (1818284 <node>, 1818345 <node>). |
| 23:47 | Box 2's chain finished at 23:45:07 (second). Everything the box wrote was pulled to AICR and verified on both sides (sorted list, file count, content hash; `aicr_pull_race.sh`): `HD-S-SmolLM3-3B__mech_trand1A_t1__s0_race_lambda` (503 files) and `M6-SmolLM3-3B__mech_trand1A_t1__s0_race_lambda` (602 files, complete), unread; its logs in `_lambda_logs/dt009-box2/`; AICR's trained run equals the box's. Box 2 terminated at 23:47 (up from 10:39: ≈ 13 h 08). No Lambda box is left and no launch loop runs. |
| 01:05 (Nov 17) | **AICR's maintenance reservation** (`november_maintenance`, every node, Nov 17 05:00 – Nov 18 05:00 EST) kept the two queued evaluations (TR0-A 1826754, TR1-A 1826755; 4 h limits) from starting. Their limits were lowered to 2 h 30 (an evaluation takes ≈ 1 h 21 on an RTX PRO 6000), so both end before 05:00; TR0-A's started at once (<node>); TR1-A's may also start on `rtx-batch` (the same RTX PRO 6000 cards; playbook: a proven place for vLLM evaluations), else on rtx-devel when TU-A s1's ends (≈ 02:06). TR1-F's and TU-F's evaluations finished (vLLM; task reads, Section 6). |
| 02:12 (Nov 17) | TU-A s1's evaluation finished (1826257, 1 h 25 on <node>, vLLM, no fallback; task read, Section 6). TR1-A's started on `rtx-batch` at ≈ 01:08 (<node>); TR0-A's runs on <node> (since ≈ 01:06); both due ≈ 02:30, before the maintenance. |
| 02:31 (Nov 17) | TR1-A's evaluation finished (1826755, 1 h 22 on <node>, `rtx-batch`) and TR0-A's (1826754, 1 h 24 on <node>); both vLLM, no fallback; task reads, Section 6. **Every DT-009 evaluation and read is done; nothing of DT-009 runs on any cluster or box.** |

## 6. Result against Section 2

(the outcome is read when the five original cells' chains are in; reads accumulate below as they arrive)

### All seven cells read: R-attention, R-full and R-selection hold; N and N-attention do not (2026-11-16 23:40 EST)

TR1-A (random pool, seed 1, attention scope), the last cell, is below every MISTILL seed at P2C, k = 40 (8 / 142,
10 / 140, 16 / 134 of 150 notes higher / lower; sign p ≤ 2.2e-24; median 0.414), as is TR0-A (read 21:53: 10 / 140,
12 / 138, 11 / 139; median 0.415). Every DT-009 cell is therefore below every MISTILL seed (medians 0.407–0.464 against
0.750–0.789; at least 134 of 150 notes lower against each seed). By Amendment 3:

- **R-selection holds** (TR0-A and TR1-A both below every MISTILL seed): *replacing the teacher's ranked heads by
  arbitrary heads with the same weight profile harms the attention target; with R-attention also holding, the ranked
  teacher heads' attention is needed as the target*;
- **N-attention does not hold** (TU-A on both seeds, TR0-A and TR1-A are all below).

With Section 2's readings (next section): R-attention and R-full hold; N does not.

Read beside them, **added after TR0-A's result and before TR1-A's** (a property of the targets from Section 3's
divergence check; it changes nothing in Section 2 or Amendment 3): reading note 1's conflict applies to the
attention-scope random arms too, and is larger there. The random pools' region mass at P2C (Section 3's table, the
control m: the region share of the attention target these arms train on) is 0.030 (trand0) and 0.080 (trand1) against
the kept ranked m of 0.457 (uniform: 0.109), so R-selection, like R-attention, does not separate the loss of the ranked
heads' attention from the pull between the two terms. Reviewer A's note (a few ranked heads of other kinds fall in a
random pool) biases a random cell towards level, not below. What enters the paper or a response is the author's
decision.

### The five original cells: R-attention and R-full hold; N does not (read 2026-11-16 20:49 EST)

All five cells of Section 1 are below every MISTILL seed at P2C, k = 40 (TU-A s0, TU-A s1, TU-F, TR0-F, TR1-F; medians
0.407–0.464 against 0.750–0.789; at least 134 of 150 notes lower against each seed, sign p ≤ 2.2e-24). By Section 2:

- **R-attention holds** (TU-A below on both seeds): *the ranked teacher heads' attention is needed as the target*;
- **R-full holds** (TU-F, TR0-F and TR1-F all below): *the teacher's ranking shapes the supervision signal*; R-attention also
  holding, its second clause (through the interaction target, not the attention pattern) does not apply;
- **N does not hold** (it needs all five level or above).

Read beside them, as fixed before any student was trained ("Notes for the reading"): note 1 for R-attention (in the
attention scope the attention target and the kept interaction target pull the student in different directions, so a
"below" does not separate the loss of the ranked heads' attention from that conflict); note 2 for R-full (in the full
scope the interaction target nearly vanishes, median |m·c| at P2C 0.0001–0.002 against 0.75, so a "below" there cannot
separate the teacher's ranking from a near-zero write target — it shows the ranked pool is what makes the write target
meaningful, a weaker statement than the attention pattern mattering). Every control's median is far below the readers'
stated threshold of 0.70 (deciding nothing). Amendment 3's TR0-A and TR1-A (random pools in the attention scope:
R-selection / N-attention) are read in the previous section. What enters the paper or a response is the author's
decision.

### R-attention: holds (read 2026-11-16 18:43 EST)

Both TU-A cells are below every MISTILL seed at P2C, k = 40 (TU-A s0: 137 / 135 / 134 of 150 notes lower; TU-A s1: 136
each), and they do not differ from each other (s0 − s1: 72 / 78, p 0.68). By Section 2, **R-attention holds**: *the
ranked teacher heads' attention is needed as the target.* Read beside it, as fixed before any student was trained (the
"Notes for the reading", note 1): the attention scope changes one thing in the targets but not in the gradients — the
uniform attention target pulls the student's region mass towards the control (median 0.074 / 0.110 at P2 / P2C) while
the kept interaction term pulls towards the ranked magnitudes (0.291 / 0.458) — so a "below" TU-A cell does not separate
the loss of the ranked heads' attention from that conflict. The full-scope cells and Amendment 3's TR0-A and TR1-A
(random pools, attention scope) are read in the two sections above. What enters the paper or a response is the
author's decision.

### The cells, read one by one (`scripts/dt009/read_cell.sh`; outputs `artifacts/DT-009/reads/<arm>.md` on AICR)

Primary quantity: own-heads P2C knock-in recovery at k = 40 against each MISTILL seed (the cell minus the seed, per
note; sign test). **below** = more notes lower against all three seeds, each p < 0.05; **above** the other way; **level**
otherwise.

| cell | read | chain on | median (MISTILL 0.750–0.789) | vs s0: higher / lower, p | vs s1 | vs s2 | cell |
|---|---|---|---|---|---|---|---|
| TR0-F | 17:14 | <node>, RTX PRO 6000 | 0.407 | 8 / 142, 7.8e-33 | 8 / 142, 7.8e-33 | 8 / 142, 7.8e-33 | **below** |
| TU-F | 20:30 | <node>, RTX PRO 6000 | 0.463 | 14 / 136, 2.8e-26 | 16 / 134, 2.2e-24 | 14 / 136, 2.8e-26 | **below** |
| TR1-F | 20:49 | <node> → <node>, B200 (wall at M4 109 / 150; continuation) | 0.441 | 11 / 139, 2.3e-29 | 12 / 138, 2.6e-28 | 15 / 135, 2.6e-25 | **below** |
| TU-A s0 (primary) | 18:43 | <node>, RTX PRO 6000 | 0.464 | 13 / 137, 2.8e-27 | 15 / 135, 2.6e-25 | 16 / 134, 2.2e-24 | **below** |
| TU-A s1 | 18:16 | <node>, B200 (after the OOM, 160 GB) | 0.460 | 14 / 136, 2.8e-26 | 14 / 136, 2.8e-26 | 14 / 136, 2.8e-26 | **below** |
| TR0-A (Amendment 3) | 21:53 | <node>, RTX PRO 6000 (first of two racing chains; box 1's kept as `…_race_lambda`, unread) | 0.415 | 10 / 140, 1.8e-30 | 12 / 138, 2.6e-28 | 11 / 139, 2.3e-29 | **below** |
| TR1-A (Amendment 3) | 23:40 | <node>, RTX PRO 6000 (first of two racing chains; box 2's kept as `…_race_lambda`, unread) | 0.414 | 8 / 142, 7.8e-33 | 10 / 140, 1.8e-30 | 16 / 134, 2.2e-24 | **below** |

Beside, per cell (deciding nothing):

- **TR0-F**: median at or below the readers' 0.70 (0.407); against RandHeads −0.190 (39 / 111, p 3.4e-09), RandPos +0.129
  (101 / 49), the untrained student +0.013 (77 / 73, p 0.81, level), bf16 CoT-KD −0.038 (64 / 86, p 0.086). P2C at k = 8:
  median −0.020, below every MISTILL seed (144 / 143 / 144 lower) and every reference cell. P2 at k = 40: median 0.899;
  +0.024 / +0.015 / +0.017 against the seeds (95 / 55, 87 / 63, 94 / 56; p 0.0014 / 0.06 / 0.0024: level by the rule).
- **TR1-F**: median 0.441; against RandHeads −0.109 (42 / 108, p 6.9e-08), RandPos +0.163 (109 / 41), the untrained
  student +0.055 (90 / 60, p 0.018), bf16 CoT-KD −0.030 (68 / 82, p 0.29, level), fp32 CoT-KD s0 / s1 −0.071 / −0.075
  (p 0.0024 / 0.00076). P2C at k = 8: median −0.017, below every MISTILL seed (144 / 143 / 143 lower). P2 at k = 40: median
  0.871, level with every MISTILL seed (79 / 71, 76 / 74, 78 / 72).
- **TU-F**: median 0.463; against RandHeads −0.103 (47 / 103, p 5.6e-06), RandPos +0.190 (112 / 38), the untrained student
  +0.085 (94 / 56, p 0.0024), bf16 CoT-KD +0.014 (78 / 72, p 0.68, level), fp32 CoT-KD s0 / s1 −0.058 / −0.053 (p 0.041 /
  0.06). P2C at k = 8: median −0.019, below every MISTILL seed (145 / 146 / 144 lower). P2 at k = 40: median 0.880; +0.012 /
  +0.007 / +0.018 (84 / 66, 84 / 66, 87 / 63; p 0.16 / 0.16 / 0.06: level).
- **TU-A s0**: median 0.464; against RandHeads −0.105 (46 / 104, p 2.5e-06), RandPos +0.172 (112 / 38), the untrained
  student +0.104 (93 / 57, p 0.0041), bf16 CoT-KD +0.017 (78 / 72, p 0.68, level), fp32 CoT-KD s0 / s1 −0.048 / −0.035
  (p 0.06 / 0.027). P2C at k = 8: median −0.027, below every MISTILL seed (145 / 148 / 145 lower). P2 at k = 40: median
  0.876, level with every MISTILL seed (74 / 76, 75 / 75, 81 / 69). Against TU-A s1: −0.006 (72 / 78, p 0.68).
- **TU-A s1**: median 0.460; against RandHeads −0.124 (47 / 103, p 5.6e-06), RandPos +0.189 (108 / 42), the untrained
  student +0.084 (92 / 58, p 0.0069), bf16 CoT-KD +0.018 (79 / 71, p 0.57, level), fp32 CoT-KD s0 / s1 −0.054 / −0.063
  (p 0.018 / 0.0069). P2C at k = 8: median −0.039, below every MISTILL seed (147 / 148 / 146 lower). P2 at k = 40: median
  0.869, level with every MISTILL seed (75 / 75, 71 / 79, 77 / 73).
- **TR0-A**: median 0.415; against RandHeads −0.161 (43 / 107, p 1.8e-07), RandPos +0.118 (105 / 45, p 1.1e-06), the
  untrained student +0.006 (77 / 73, p 0.81, level), bf16 CoT-KD −0.027 (67 / 83, p 0.22, level), fp32 CoT-KD s0 / s1
  −0.100 / −0.098 (p 0.00022 / 5.4e-05). P2C at k = 8: median −0.028, below every MISTILL seed (144 / 144 / 142 lower) and
  every reference cell. P2 at k = 40: median 0.893; +0.024 / +0.020 / +0.021 against the seeds (96 / 54, 93 / 57, 90 / 60;
  p 0.00076 / 0.0041 / 0.018: above by the rule, beside); +0.165 against RandHeads (137 / 13), level with RandPos (67 / 83,
  p 0.22).
- **TR1-A**: median 0.414; against RandHeads −0.147 (41 / 109, p 2.6e-08), RandPos +0.139 (108 / 42, p 6.9e-08), the
  untrained student +0.038 (81 / 69, p 0.37, level), bf16 CoT-KD −0.044 (67 / 83, p 0.22, level), fp32 CoT-KD s0 / s1
  −0.114 / −0.102 (p 0.0041 / 5.4e-05). P2C at k = 8: median −0.020, below every MISTILL seed (143 / 141 / 142 lower) and
  every reference cell. P2 at k = 40: median 0.881, level with every MISTILL seed (82 / 68, 77 / 73, 84 / 66; p 0.29 /
  0.81 / 0.16; TR0-A's "above" there is not repeated); +0.149 against RandHeads (133 / 17), below RandPos (52 / 98,
  p 0.00022).

Correction (2026-11-17 21:53 EST, commit cf2d727; the time first written here, 22:40, was an estimate ahead of the clock; found while checking these bullets against the read files): the TR0-A and TR1-A
bullets gave the MEAN per-note difference where the five other cells give the median. They now give the median, as the
others do. Counts, p-values and every outcome are unchanged. Beside the sign tests, the read files' mean differences
for these two cells have bootstrap intervals that exclude zero in three places where the sign test detects nothing:
against bf16 CoT-KD, TR0-A −0.059 [−0.097, −0.022] and TR1-A −0.049 [−0.089, −0.008]; against the untrained student,
TR1-A +0.046 [+0.002, +0.090]. Also for the record, TR0-F against fp32 CoT-KD s0 / s1: −0.125 / −0.121 (p 1.2e-05 /
2.6e-05). The teacher's ranked weight profile (stored target configuration, read on Explorer the same evening): top
weight 0.254 / 0.303 / 0.215 at P1 / P2 / P2C, top three 0.50 / 0.54 / 0.44, top eight 0.72–0.74, effective number of
heads (1 / Σw²) 9.0 / 7.3 / 10.8.

### Post-hoc, beside (added 2026-11-17 22:15 EST, commit d8a0361; NOT pre-registered; computed after every cell was read)

Prompted by two independent readers of the results (the link test's round 4; stamp
`reviews/presentation-pass-linktest-round4-2026-11-17.md`), who computed points 1 to 4 from the per-note dumps; each was
recomputed here. Nothing in Section 2 or Amendment 3 changes.

1. **The two scopes do not differ per note.** Attention scope minus full scope on the same pool, P2C at k = 40: uniform
   −0.006 (68 / 82, p 0.29; TU-A s1 − TU-F −0.001, 74 / 76), random 0 +0.012 (91 / 59, p 0.011), random 1 −0.004 (71 / 79,
   p 0.57). At k = 8: −0.001 / −0.001 / +0.003 (TU-A s1 − TU-F −0.013, 57 / 93, p 0.0041). Per-note correlation between the
   two scopes 0.93 / 0.94 / 0.97; between the two TU-A seeds 0.88. So the seven cells are three control targets, each
   read in two scopes (one of them on two seeds), not seven independent tests; and with a control attention target,
   keeping the ranked write target moves the readout by at most 0.012. Reading notes 1 to 3 therefore do not explain the
   cells being below (the conflict exists only in the attention scope, the vanishing write target only in the full
   scope, and the two land in the same place); what the two scopes cannot do is separate the attention pattern from the
   write term.
2. **Uniform against random pools**, same scope, k = 40: uniform higher by +0.032 (TR0-A), +0.041 (TR1-A), +0.053 (TR0-F),
   +0.032 (TR1-F); sign p 0.0018 / 0.0014 / 0.00011 / 0.011. The two random pools do not differ (TR0-A − TR1-A −0.003,
   75 / 75; TR0-F − TR1-F −0.019, 70 / 80, p 0.46). The medians follow the control target's region mass at P2C (0.030 /
   0.080 random, 0.109 uniform, 0.457 ranked); no arm tests a target with the ranked region mass built without the
   ranked heads.
3. **Against bf16 CoT-KD by the mean** (the rule's sign test reads every cell level, p 0.086 to 0.68): uniform cells
   −0.011 [−0.051, +0.028], −0.019 [−0.058, +0.020], −0.018 [−0.058, +0.021]; random-pool cells −0.080 [−0.118, −0.043]
   (TR0-F), −0.040 [−0.079, +0.000] (TR1-F), −0.059 [−0.097, −0.022] (TR0-A), −0.049 [−0.089, −0.008] (TR1-A).
4. **Top-8.** The share of the 150 notes with negative P2C recovery at k = 8 is 56–67% in the seven cells and 3% for
   MISTILL seed 0: at k = 8 the control targets do harm (each cell is below the untrained student, Section 6's bullets).
5. **Logged training losses** (`metrics.jsonl`; a no-cost check both readers asked for: did the students fit the control
   targets?). P2 attention loss at step 5 → mean over steps 111–124: MISTILL s0 / s1 / s2 0.986 → 0.244, 0.977 → 0.252,
   0.981 → 0.247; TU-A s0 / s1 1.021 → 0.478, 1.008 → 0.508; TU-F 1.021 → 0.477; TR0-A / TR0-F 1.484 → 0.712 / 0.713;
   TR1-A / TR1-F 1.040 → 0.497 / 0.502. The control targets are fitted (the loss halves), to about twice MISTILL's
   residual (uniform, random 1) or three times (random 0), and equally in both scopes of a pool. P2 interaction loss
   over steps 56–65, where the row counts show the same batches: MISTILL s0 1.588 against 1.606 in TR0-A, TR1-A,
   RandHeads s0 and RandBoth s0 (step 5: 1.511–1.512 in all); MISTILL s1 1.491 against 1.507 / 1.508 in TU-A s1 and
   RandBoth s1. The interaction loss moves mostly with the batch; MISTILL's is 0.017 lower, and an attention-scope
   control's equals that of an arm with random student heads. (Later windows are not comparable between cells trained
   in one and in two segments: the logging windows differ, as the row counts show.) CE over steps 111–124 is 0.521–0.528
   in the seven cells and 0.520–0.530 in the MISTILL seeds. Noticed beside, not examined: RandHeads s0's logged P2
   attention loss is 0.327 over steps 56–65 and 0.755 over steps 111–124.
6. **No positive control at the current commit** (raised by both readers). All nine new cells of DT-008 and DT-009 read
   0.385–0.464, and no MISTILL seed was trained or re-read through the November code. Against drift: at step 5 TU-A s0
   reproduces MISTILL s0's CE (0.6675 / 0.6676), token KL (0.2452 / 0.2451), interaction loss (1.5116 / 1.5115) and row
   count (549.875); TR1-F's logged row counts equal MISTILL s0's at every window; P2 at k = 40 is level with MISTILL in
   every new cell; `tests/test_task_icd_regression.py` passes 4 of 4. Drift is unlikely and not excluded: re-reading a
   stored MISTILL checkpoint through the current chain, and retraining one seed at the current commit, would close it.
   Not run; the author's decision.
7. **Record points from the same review.** TU-A s0, the primary, was trained in two segments (cancelled by Explorer's
   idle-GPU policy at step 80, resumed from the step-62 checkpoint; log 11:10–11:18); its replicate agrees. The DT-009
   chains ran `STAGES="hds m4"`, so no read side exists for these cells: nothing shows what the control students' heads
   read after training. DT-008's replicate (seed 1) is compared with RandHeads seed 0, which is another random pool; the
   same-pool comparison is the primary's.

### Beside, deciding nothing: the task reads (`scripts/dt009/read_task.sh`, each cell on the cluster of its evaluation)

| cell | evaluated on | micro-F1 | Δ against MISTILL's seed-averaged notes [95% CI] | Wilcoxon p | valid rate | M1 at P2C |
|---|---|---|---|---|---|---|
| TU-A s0 | Explorer, H200 (11909704) | 0.044 | −0.004 [−0.019, +0.013] | 0.16 | 0.273 | 0.723 |
| TR0-F | AICR, RTX PRO 6000 (1818168, vLLM) | 0.035 | −0.010 [−0.024, +0.002] | 0.039 | 0.287 | 0.706 |
| TR1-F | AICR, RTX PRO 6000 (1818284, vLLM) | 0.050 | +0.001 [−0.016, +0.018] | 0.93 | 0.307 | 0.732 |
| TU-F | AICR, RTX PRO 6000 (1818345, vLLM) | 0.037 | −0.011 [−0.026, +0.004] | 0.015 | 0.307 | 0.723 |
| TU-A s1 | AICR, RTX PRO 6000 (1826257, vLLM) | 0.043 | −0.005 [−0.019, +0.012] | 0.19 | 0.247 | 0.723 |
| TR1-A | AICR, RTX PRO 6000 (1826755, vLLM) | 0.042 | −0.007 [−0.021, +0.006] | 0.16 | 0.300 | 0.733 |
| TR0-A | AICR, RTX PRO 6000 (1826754, vLLM) | 0.038 | −0.010 [−0.025, +0.006] | 0.026 | 0.227 | 0.707 |

MISTILL (three seeds): micro-F1 0.046 ± 0.013, valid rate 0.289 ± 0.027, M1 at P2C 0.740. The reference rows are identical on
the two clusters (Explorer's read at 14:51 against AICR's DT-008 read at 12:12).

All seven in (2026-11-17 02:31 EST). Against MISTILL's seed-averaged notes the change in micro-F1 runs from −0.011 to
+0.001; six of the seven point estimates are below zero; every 95% interval includes zero; the Wilcoxon p is below 0.05
for three cells, all lower (TR0-F 0.039, TU-F 0.015, TR0-A 0.026). Valid rates 0.227–0.307 (MISTILL 0.289 ± 0.027);
M1 at P2C 0.706–0.733 (MISTILL 0.740).
