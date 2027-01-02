# DT-014-R2-RUNS: ICML round-2 Phase-1 runs A, B and D

Status: **Stage 2 (lead's go 2026-12-19, amendment 1). Locks and launches recorded in §8.** Done in Stage 1: the key fix
and its tests, the run-A audit (§A.1, aggregates), the GPU smoke for A's training step (§A.4: PASS), launchers and readers for A, B
and D, the GPU-h and placement estimate (§5), the protection of the fp32 checkpoints (§6). Each part becomes binding when its
lock is written (§7), before its first output. Changes after a lock are dated, numbered amendments in §8, made before the
outputs they affect.

Source of the runs: stamp `icml2027/reviews/round2/SYNTHESIS.md` §4 ("Not raised by any reviewer": the target-key
collision) and §6 Phase 1 rows A, B, D, approved by the author 2026-12-19 (stamp `icml2027/round2_work/BRIEF_COMMON.md`).
Author decisions that bind this plan: the collision is disclosed now and fixed for new runs; **the headline arms are retrained
with the fix only if run A moves them** (A's pre-registration, §A.3, defines "moves"); B's seeds 1–2 and anything after the
reads are the lead's / author's decision, never this track's. Phase-1 results do not enter the paper text in this pass: they
go to the round-3 reviewer panel first. Every comparison is paired per note (`levels-paired-not-medians`), and every arm's
precision and λ are read from its dumped config before it is compared (`bf16-fp32-check-lambda`; §B.1, §D.1).

Code: branch `dt014` of the code repo (from `icml-sim` a968e64), pushed only to `private`. Cluster trees: AICR
`/scratch/$USER/dt014/{code,tree,root}` (§5), Explorer `${EXPLORER_DURABLE}/dt014/{code,tree,root}` (D only).
Shared artifacts are read through links and never written.

---

## A. The target-key collision: audit, fix, one corrected seed per student

### A.0 The defect

`MechPlan.key` was `(kind, code, mention_index, anchor)` and `row_keys` appended the window offset w
(`src/mistill/targets.py`, before this branch: lines 135–137 and 410–414). `extract_events` emits one P2C event per
earlier sibling of the same category, and two siblings can diverge from the code at the same character (E11.9 after E11.65
and E11.71: both at the '9'), so those P2C events share the key while their competitor and their near-miss spans (bucket N)
differ. `align` builds `{key: teacher row}` and keeps the LAST row of a repeated key, so:

1. the other teacher rows of the group are never used as targets (DT-009 note 3: 29,064 of 134,611 P2-phase rows, 21.6%);
2. every student row of the group is compared with that one row's target: its attention target has another near-miss's N
   bucket, and its interaction target carries another competitor's contribution c;
3. for the cross-tokenizer student (SmolLM3-3B), `MechArm.student_ids` matched each stored event to the student's own event
   through a dict on the same key, so every event of the group also took the LAST own event's competitor ids.

CoT-KD has no mechanism term, so the defect touches only the MISTILL-type arms (MISTILL and every Part T / DT-009 / DT-012 /
DT-013 target arm). It is shared by all of them, so comparisons among them stay matched; it bears on the contrastive (P2C)
claim and on MISTILL − CoT-KD.

### A.1 The audit (CPU, aggregates only)

`scripts/dt014/audit_keys.py` rebuilds, for each of the 493 training notes, exactly what `MechArm.loss_for` builds before the
model call (canonical offsets; `MechArm.events_of`; `MechArm.student_ids` for the cross-tokenizer student; the plan; the row
keys) and aligns the stored teacher rows by the legacy key and by the near-miss key. Inputs: `DT-001/targets_mech_dtk`
(teacher Qwen3-14B, k 40, window 8), `TR-008`, `data/mimic4/dtk`, the student's tokenizer. AICR `srun -p cpu`
(and, for speed while the AICR cpu queue was long, the same code on Explorer `srun -p short`; §8 records which numbers are
whose). Numbers: `artifacts/DT-014/audit_<student>.json`.

| Student (events) | Phase | Teacher rows | Legacy groups (rows in them; notes) | Teacher rows never used, legacy | Student rows legacy / near-miss | Student rows compared with another contrast's target, legacy | Same, near-miss | Teacher rows used legacy / near-miss | Near-miss repeats (teacher / student) |
|---|---|---|---|---|---|---|---|---|---|
| SmolLM3-3B (token) | P1 | 184,509 | 0 (0; 0/493) | 0 (0.0%) | 184,500 / 184,500 | 0 (0.0%; 0 notes) | 0 | 184,500 / 184,500 | 0 / 0 |
| SmolLM3-3B (token) | P2 | 134,611 | 10,422 (39,486; 465/493) | 29,064 (21.6%) | 82,891 / 82,812 | 23,502 (28.4%; 449 notes) | 0 | 59,389 / 82,812 | 0 / 0 |
| Qwen3-4B (char) | P1 | 184,509 | 0 (0; 0/493) | 0 (0.0%) | 184,509 / 184,509 | 0 (0.0%; 0 notes) | 0 | 184,509 / 184,509 | 0 / 0 |
| Qwen3-4B (char) | P2 | 134,611 | 10,422 (39,486; 465/493) | 29,064 (21.6%) | 134,611 / 134,611 | 29,064 (21.6%; 465 notes) | 0 | 105,547 / 134,611 | 0 / 0 |

- SmolLM3-3B: legacy group sizes (P2) 2–26; size 2: 4,975 groups, size ≥ 5: 2,304. A dropped row vs the row that replaced it: |Δc| median 0.169, mean 0.559, p90 1.636; attention KL median 0.0108, mean 0.0308, p90 0.0835 (n 29,064).
- SmolLM3-3B (cross-tokenizer ids): stored events matched to an own event 103,391 (legacy) / 103,312 (near-miss); own competitor ids that change under the fix 25,517; events dropped by the near-miss match (no own near-miss overlaps) 79. Teacher P2 rows with no student row under either key: 51,799 of 134,611 (38.5%).
- Qwen3-4B: legacy group sizes (P2) 2–26; size 2: 4,975 groups, size ≥ 5: 2,304. A dropped row vs the row that replaced it: |Δc| median 0.169, mean 0.559, p90 1.636; attention KL median 0.0108, mean 0.0308, p90 0.0835 (n 29,064).

Readings of the audit (2026-12-19):
- **Teacher side** (the same for both students: one stored target set): 29,064 of 134,611 P2-phase rows (21.6%) were never
  used, in 10,422 groups over 465 of the 493 notes — exactly DT-009 note 3's count. P1 has no group. Under the near-miss key
  no stored key repeats (0), so every stored row has a distinct key.
- **Qwen3-4B** (same tokenizer, char events): legacy compared 29,064 student rows (21.6% of P2 rows) with another contrast's
  target; near-miss: 0, and all 134,611 teacher rows are used. The fix's goal ("every teacher row is used") is met.
- **SmolLM3-3B** (cross-tokenizer, token events): legacy compared 23,502 of its 82,891 P2 rows (28.4%, 449 notes) with
  another contrast's target, and 25,517 of its events took another event's competitor ids; near-miss: 0 mistargeted, and every
  teacher row that has a student row is used (82,812). 79 events leave the loss (no own near-miss overlaps the stored one).
  **A separate, pre-existing gap the fix does not touch:** 51,799 of 134,611 teacher P2 rows (38.5%) have no SmolLM3-3B row
  under either key, because `student_ids` keeps only the stored events for which SmolLM3's own extraction makes the same
  decision (same kind, code, mention and anchor: "this tokenizer has no such decision"). That is by design (DT-001's
  cross-tokenizer rule), not the collision; changing it would be a new objective and is not proposed here. It is recorded so
  that "every teacher row is used" is not over-stated for SmolLM3-3B: every teacher row **the student has a decision for** is
  used. **In one sentence (for the paper's disclosure): the 38.5% of teacher P2 rows that SmolLM3-3B never uses are unchanged
  by the fix and are by design — for them the cross-tokenizer student has no matching decision of its own.**
- **How different the dropped targets were:** a dropped row against the row that replaced it differs in the interaction
  target by a median |Δc| of 0.169 (mean 0.559, p90 1.64) and in the attention target by a median KL of 0.011 (p90 0.083):
  the attention targets of one group are close (they share every bucket but N), the interaction targets are not (different
  competitors).

Sources: SmolLM3-3B — Explorer `srun -p short` job 12731940, `${EXPLORER_DURABLE}/dt014/audit_explorer/audit_SmolLM3-3B.json`
(identical, in every count, to AICR cpu job 2274609's `/scratch/$USER/dt014/audit/audit_SmolLM3-3B.json`); Qwen3-4B — AICR cpu job 2274608,
`/scratch/$USER/dt014/audit/audit_Qwen3-4B.json`, identical in every phase count to Explorer job 12731941's.
Code 4b8183b. Tables rendered by `scripts/dt014/fmt_tables.py audit`.

### A.2 The fix and how several near-miss rows at one position enter the loss

- **Key.** `--target-key nearmiss` (new; default `legacy`, so every earlier run reproduces bit for bit) appends
  `near_miss_id(event) = the canonical character spans of the near-miss's earlier mentions` (`spans["N"]`, stored with every
  teacher event). Canonical spans are tokenizer-free, so the stored teacher rows and the student rows built from the same
  stored events compute the same value; two siblings' earlier mentions are different code occurrences, i.e. disjoint spans,
  so the value separates every event the legacy key merges. P1 and P2 events have no near-miss (`()`), so their keys only
  gain a constant.
- **No new teacher pass.** The stored teacher rows were already computed per contrast (each row's p, m and c through its
  own event's buckets and competitor: `phase_targets` groups by event); only the alignment discarded them. Under
  `nearmiss` the stored keys are rebuilt from the stored events (`stored_row_keys`, which first checks that the legacy part
  equals the stored key), so the targets on disk are used unchanged.
- **One-to-one.** `align(..., strict=True)` refuses any repeated key on either side, so a note that still had one would
  stop the run instead of silently using one row (the audit shows none remain: §A.1).
- **Cross-tokenizer ids.** `match_own_event` picks, among the student's own events with the event's legacy key, the one
  whose near-miss mentions cover the most of the stored event's near-miss characters (whitespace excluded; the student's
  spans are its own tokens, so they are compared by character).
- **How the rows of one position enter the loss: one row per contrast, unweighted — exactly as the student side already
  had them.** Under the legacy key the student already built one row per P2C event (g rows at a position with g
  near-misses), and every one of them entered the attention mean and the interaction mean; only the teacher row each was
  compared with was wrong. The fix changes that, and nothing else: the row count, the per-row weights, λ and the terms are
  identical, so the corrected cell differs from the original in the single quantity under test. Each row is a distinct
  contrast (its own competitor in c, its own N bucket in p), which is how `extract_events` defines P2C (one event per earlier
  sibling, capped per pair). Alternatives rejected: (i) averaging the group's teacher rows into one target per position —
  the N bucket is a per-event carve-out, so averaging distributions over different bucket maps has no meaning, and c would
  mix different competitors' margins; (ii) weighting each row 1/g so a position counts once — a reweighting of the P2 phase
  that the legacy runs did not have, which would confound the fix with a change of objective.
- **Tests** (`tests/test_dt014_keys.py`, 6 tests, AICR `srun -p cpu`, all pass at 4b8183b): a synthetic note with a real
  two-sibling group; legacy keys collide and near-miss keys do not; legacy behaviour unchanged (formula, stored keys, last-row
  rule); stored-key rebuild and its consistency check; strict alignment refuses repeats; **at exact teacher = student
  agreement the near-miss key gives a zero loss on every term while the legacy key does not** (the group's first row is
  compared with the last row's target); the cross-tokenizer student takes its own near-miss's competitor id. Regression:
  `tests/test_targets.py`, `test_mech`, `test_task_icd_regression`, `test_dt009_teacher_pools`, `test_dt012_t` (38 pass) and
  the CPU trainer smoke `tests/smoke_train.py` with a new near-miss leg (no group in its trace → a run identical to the
  legacy run, step for step; `target_key` recorded in config.json) all pass.

### A.3 The corrected cells and what "moves" means (fixed before either cell exists)

**Cells.** `SmolLM3-3B__mech_keyfix__s0` and `Qwen3-4B__mech_keyfix__s0`: each student's MISTILL seed-0 recipe, rebuilt
from `<student>__mech__s0/config.json` with one change, `--target-key nearmiss` (bf16 parameters, λ_P1 = λ_P2 = 0.1, terms
attn,inter, write-norm znote, k 40, heads hd, window 8, 2 epochs, global batch 8, lr 1e-5; SmolLM3-3B kl uld / YaRN 1.0 /
token events; Qwen3-4B kl topk / YaRN 2.0 / char events) — `scripts/dt014/a_cell.sh`. Then each cell's test evaluation
and own-heads chain (HD-S on the 100 validation traces; M4 on the 150 test notes at k 8 and 40), as every reference cell.
Config audit before any read: the new config.json against the original's; only `target_key`, `out`, machine paths,
`started` and `torch` may differ.

**Reader** `scripts/dt014/read_a.py` (committed now; the statistics are the DT-012 reader's helpers, imported):

| Quantity | Definition |
|---|---|
| **D_own** (primary) | corrected − original seed 0, own-heads normalised P2C recovery at k 40, paired per note (150 test notes; `m4_paired.per_note`, cfg global, min-range 1.0), mean with the 10,000-draw note bootstrap |
| **ε_own** | the largest \|paired mean difference\| between two existing MISTILL seeds of that student (s0−s1, s0−s2, s1−s2): the seed-to-seed spread of the same recipe |
| **D_task** (primary) | corrected − original seed 0, per-note F1, paired bootstrap (1,000 draws, seed 0) |
| **ε_task** | the largest \|mean per-note F1 difference\| between two existing MISTILL seeds |
| **MOVED** | the 95% interval of D excludes 0 AND \|D\| > ε (MOVED_UP / MOVED_DOWN by sign); otherwise NOT_MOVED |

The thresholds, computed now from existing cells only (`read_a.py --preview`, before any corrected cell exists):

| Student | ε_own P2C k40 (pair) | ε_own P2C k8 | ε_task (per-note F1) | Existing gains over bf16 CoT-KD, P2C k40 (s0 / s1 / s2) | Original s0 − bf16 CoT-KD s0, task [95%] | PC-T − original s0, P2C k40 [95%] |
|---|---|---|---|---|---|---|
| SmolLM3-3B | 0.0146 (s1-s2) | 0.0080 (s0-s2) | 0.0178 (s0-s2) | +0.288 / +0.286 / +0.274 | +0.0050 [-0.0147, +0.0257] | -0.0040 [-0.0113, +0.0034]; 67 higher / 83 lower of 150 |
| Qwen3-4B | 0.0044 (s1-s2) | 0.0025 (s0-s1) | 0.0078 (s0-s1) | +0.033 / +0.031 / +0.030 | +0.0152 [-0.0040, +0.0346] | – (no legacy rerun at the current code) |

Source: `read_a.py --preview`, AICR job 2274727, `/scratch/$USER/dt014/tree/artifacts/DT-014/A_PREVIEW.json`
(rendered by `fmt_tables.py eps`). "Existing gains" are each MISTILL seed − bf16 CoT-KD s0 (descriptive).

**A risk in the Qwen3-4B threshold, stated before the read.** Qwen3-4B's three MISTILL seeds agree very closely
(ε_own 0.0044 at k 40; ε_task 0.0078), and its corrected cell is trained on other hardware and at later code than the
original s0 (Explorer H200, 2026-09-21). With an ε that small, a rerun alone could pass the MOVED rule, and there is no
Qwen3-4B legacy rerun at the current code to separate the two (SmolLM3-3B has PC-T: −0.0040 [−0.0113, +0.0034], i.e. a
legacy rerun stayed within its ε).

**Amendment 1 (2026-12-19, the lead's decision on the risk above; made before any lock and any A output).** Option (a):
the legacy-key control `Qwen3-4B__mech_pctrain_t1__s0` (the Qwen3-4B s0 recipe, `--target-key legacy`, the current code,
seed 0; `a_cell.sh CONTROL=1 KEY=legacy`) is trained, evaluated and chained alongside A. **A Qwen3-4B primary (D_own or
D_task) counts as MOVED only if corrected − original AND corrected − control both pass the MOVED rule** (95% interval
excludes 0 and |D| > ε, the same ε, the same sign); control − original is reported beside it, own-heads and task.
`read_a.py` implements it (`CONTROLLED`, `both()`; `tests/test_dt014_read_a.py`) and keeps the uncontrolled outcome in its
output as `outcome_*_uncontrolled`. SmolLM3-3B keeps the rule as written (its legacy rerun, PC-T, already exists).

Secondary, deciding nothing: k 8 (same rule against the k-8 seed spread); P2 at k 40; the corrected cell's gain over bf16
CoT-KD s0 beside the three existing seed-pair gains; non-inferiority of the corrected cell to bf16 CoT-KD s0 (lower bound
above −0.02) beside the original's; SmolLM3-3B only: corrected − PC-T (`SmolLM3-3B__mech_pctrain_t1__s0`, DT-010: the same
recipe and seed with the legacy key retrained at the current code) and PC-T − original, which separate the fix from code
drift and GPU nondeterminism.

**Outcomes and what follows (author's decision rule, made concrete):**

| Outcome | Condition | What follows |
|---|---|---|
| **A does not move the headline** | NOT_MOVED for D_own and D_task on both students | Disclose the collision (audit numbers, §A.1), the fix and the corrected seeds' result; no retraining; every existing reading stands as measured. New MISTILL-type runs use `--target-key nearmiss` from now on (C, E and any B seeds would, but B's seeds must match their seed 0: §B.3). |
| **A moves a student** | MOVED for D_own or D_task on that student | Nothing is re-stated from one seed. The lead / author decide the retraining: the minimum that restores the headline contrast is MISTILL s1–s2 with the fix on that student (CoT-KD has no mechanism term and is unaffected); the target-control arms that are read as shares of MISTILL's gain (Part T, DT-009) are re-stated only if the moved quantity is the one their reading uses. Estimated cost in §5. MOVED_UP and MOVED_DOWN are both "moves". |
| **SmolLM3-3B attribution** | D_own MOVED but corrected − PC-T within ε_own | The move is reported as rerun / code-drift noise, not as the fix's effect; the author decides whether that still counts as "moved" for retraining. |
| **Qwen3-4B attribution** (amendment 1) | corrected − original passes the MOVED rule but corrected − control does not (or the signs differ) | NOT_MOVED: the move is attributed to the rerun (hardware / code drift / nondeterminism), not to the fix; reported with control − original beside it. Only a move that holds against both counts. |

### A.4 GPU smoke (a first-time configuration: the near-miss key on the GPU path)

`scripts/dt014/a_smoke.sbatch` (AICR rtx-devel): for each student, one optimizer step on 8 training notes (`--limit 8
--epochs 1`, a log line per step) under the legacy key and under the near-miss key, the real recipe otherwise
(`a_cell.sh SMOKE=1`). `a_smoke_check.py` compares the step-1 lines (computed before any update): **PASS** = both runs
done; equal student row counts; ce, kl, P1 and its parts equal within 1e-3 relative; `target_key` recorded; peak memory
printed beside the reference cell's (38.9 GiB SmolLM3-3B, 53.0 GiB Qwen3-4B). P2 and its parts are printed for both keys
(they differ iff the 8 notes hold a group). Result: **PASS** (2026-12-19, Explorer gpu job 12732044, one H200, 16 min 39 s, code 6c46f05; `${EXPLORER_DURABLE}/dt014/tree/artifacts/DT-014/A_SMOKE.json`). SmolLM3-3B: rows 545.25 / 545.25; ce, kl, P1 and its parts equal; P2 2.4252 → 2.4614 (attn 1.0347 → 1.0289, inter 1.3906 → 1.4325); peak 28.7 GiB (8 notes; the s0 reference 38.94 GiB over all notes); Qwen3-4B: rows 649.75 / 649.75; ce, kl, P1 and its parts equal; P2 1.4267 → 1.4395 (attn 0.6075 → 0.6014, inter 0.8192 → 0.8381); peak 37.5 GiB (8 notes; the s0 reference 53.02 GiB over all notes). Only the P2 phase changes, as designed: the 8 notes hold groups. The AICR racer (2274719) was cancelled once this one started. **No real A cell starts before a smoke PASS** — met.

---

## B. fp32 SmolLM3-3B λ trade-off on the existing seed-0 cells

### B.0 Honest framing (for the plan and for the paper)

This is a **post-hoc re-selection**. The pre-registered DT-012 rule (W1.2: highest validation micro-F1, ties to M1, then the
smaller λ) picked λ = 0.003, then, after the author's one-step extension (A1), λ = 0.001 — both on the grid's lower edge.
Its three-seed test read is known: +0.036 [+0.023, +0.049] at λ 0.001; +0.064 [+0.047, +0.081] at 0.003 (beside); and at
k 8 +0.118 (DT-012 PSI, 2026-12-19). The rule below was written on 2026-12-19, **after** those reads, which showed the
own-heads gain rising with λ. The paper must say so: the pre-registered λ* = 0.001 result stays the primary fp32 number;
the re-selected point is labelled exploratory, with its rule, its date, the fact that it followed the first read, and that
λ 0.003's test value was known when the rule was written. Only λ 0.01, 0.03 and 0.1 give fresh test reads.

### B.1 Cells and their configs (checked from config.json before anything else)

Seed-0 fp32 MISTILL at λ ∈ {0.001, 0.003, 0.01, 0.03, 0.1} (`SmolLM3-3B__mech_fp32_l<λ>__s0`, Box A pull, checkpoints on
AICR scratch, §6) and the fp32 CoT-KD reference `SmolLM3-3B__vanilla__s0` (DT-000). `scripts/dt014/cfg_check.py`:

| Run | arm | bf16_params | lambda_p1 | lambda_p2 | terms | write_norm | k | kl_mode | yarn_factor | thinking | n_examples | lr | epochs | global_batch | d2_beta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SmolLM3-3B__mech_fp32_l0.001__s0 | mech | False | 0.001 | 0.001 | attn,inter | znote | 40 | uld | 1.0 | True | 493 | 1e-05 | 2 | 8 | 1.0 |
| SmolLM3-3B__mech_fp32_l0.003__s0 | mech | False | 0.003 | 0.003 | attn,inter | znote | 40 | uld | 1.0 | True | 493 | 1e-05 | 2 | 8 | 1.0 |
| SmolLM3-3B__mech_fp32_l0.01__s0 | mech | False | 0.01 | 0.01 | attn,inter | znote | 40 | uld | 1.0 | True | 493 | 1e-05 | 2 | 8 | 1.0 |
| SmolLM3-3B__mech_fp32_l0.03__s0 | mech | False | 0.03 | 0.03 | attn,inter | znote | 40 | uld | 1.0 | True | 493 | 1e-05 | 2 | 8 | 1.0 |
| SmolLM3-3B__mech_fp32_l0.1__s0 | mech | False | 0.1 | 0.1 | attn,inter | znote | 40 | uld | 1.0 | True | 493 | 1e-05 | 2 | 8 | 1.0 |
| SmolLM3-3B__vanilla__s0 | vanilla | False | – | – | – | – | – | uld | 1.0 | False | 493 | 1e-05 | 2 | 8 | 1.0 |

All five λ cells: fp32 master weights (bf16_params False), λ_P1 = λ_P2 = the cell's λ, the same recipe otherwise; the
reference is fp32 too. CoT-KD's `thinking` False is nominal for SmolLM3-3B (DT-001 2026-09-24; DT-012-CONTROLS §W, entry of
2026-12-15). Source: `scripts/dt014/cfg_check.py`, AICR cpu srun job 2274735, `/scratch/$USER/dt014/cfg_check.json`.
All five were trained before DT-014 and use the **legacy** key.

### B.2 The selection rule (validation only; written before any of its inputs exist)

- **Halves of the validation set.** The 100 validation examples (94 notes; tr006k / TR-007) split by note: `mimic_NNN` with
  NNN even → **V1** (ranking, 50 examples / 47 notes), odd → **V2** (read, 50 / 47); both versions of a note (`_full`,
  `_nodx`) stay in one half (`aicr_tree.sh`). No test note enters the selection.
- **Per arm** (the five λ cells and CoT-KD s0): HD-S on the 100 validation traces (exists for 0.001, 0.003 and CoT-KD; run
  for 0.01, 0.03, 0.1 — the same pass their test chain needs); **V1 head sets** = `read_attribution.py --contrast` over
  the V1 examples' attribution files only (CPU); **V2 M4** = knock-in pass 2 on the V2 examples with the V1 sets (bins
  8, 40; `--no-attr`) — `scripts/dt014/b_cells.sh` steps hds, v1, v2.
- **Val gain(λ)** = arm − CoT-KD own-heads normalised P2C recovery at k 40, paired per V2 example, mean.
- **Task constraint**: validation micro-F1(λ) (the grid's own validation evaluations) ≥ CoT-KD's validation micro-F1 − 0.02.
  CoT-KD s0 has no validation evaluation yet: one is run exactly as the grid cells' (tr006k / TR-007, val, M1 forced,
  thinking, `b_cells.sh` step valev).
- **Pick** = the eligible λ with the largest val gain; any λ within 0.01 of the best gain is tied with it; among tied λ the
  higher validation micro-F1 wins, and λ within 0.004 of each other there (W1.2's band) go to the smaller λ. No eligible λ →
  no pick. Written by `scripts/dt014/select_b.py` to `DT-014/B_SELECTION.json`, which the B read lock then names.

Why this rule: it is the aim (own-heads recovery) maximised under the constraint the paper already uses (task within 0.02
of CoT-KD), the ranking and the read use different notes, and the test notes are touched only after the pick is fixed.

### B.3 The read and its outcomes (fixed now)

`scripts/dt014/read_b.py` (refuses unless the read lock names the selection file). Seed-0 test contrasts, paired per note:
the pick − fp32 CoT-KD s0 at P2C k 40 (note bootstrap) and k 8; task per-note F1 (paired bootstrap; non-inferior = lower
bound above −0.02); valid-answer rate.

| Outcome | Condition | What follows |
|---|---|---|
| NO_PICK | no λ within the validation task margin | the fp32 claim stays the pre-registered λ* = 0.001 result; the curve is reported |
| SAME_AS_EXISTING | pick 0.001 | the existing three-seed result stands; nothing is trained |
| ALREADY_READ | pick 0.003 | its test read exists (+0.064, below +0.10); no fresh read; nothing is trained |
| **FAVOURABLE** | pick 0.01 or 0.03 (interior), seed-0 test gain ≥ +0.10, its interval above 0, task non-inferior | **recommend** seeds 1–2 at that λ (≈ 45 GPU-h, §5) to the lead / author; not launched by this track |
| EDGE | pick 0.1 (upper edge) | the numbers are reported with the label; seeds 1–2 and any extension only on the author's decision |
| UNFAVOURABLE | an interior pick failing any FAVOURABLE condition | the curve is reported as the fp32 trade-off; nothing is trained |

If seeds 1–2 are trained, they use the **legacy** key, to match their seed 0 (a fix-key seed 0 would be a new cell), and
their read is DT-012 §2.3's: three seed-matched pairs against fp32 CoT-KD s0–s2, note-clustered; DETECTED = interval above
0; MEANINGFUL = detected AND point ≥ +0.10 AND every seed pair's point > 0; task non-inferior over three seeds. If round
2's "seed-level interval > 0" is wanted beside it, the seed-level interval is the 3-point t interval of the seed-pair points
(reported, with its 2 degrees of freedom).

Beside, deciding nothing: the descriptive curve — every λ's seed-0 test contrasts (k 40, k 8, task, valid rate), which
needs the test evaluation and test chain of 0.01, 0.03 and 0.1 (`b_cells.sh` step test).

---

## D. OPD and DistiLLM-2 own-heads chains, Qwen3-4B

### D.1 Configs (precision and λ, from config.json)

| Run | arm | bf16_params | lambda_p1 | lambda_p2 | terms | write_norm | k | kl_mode | yarn_factor | thinking | n_examples | lr | epochs | global_batch | beta | d2_beta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__opd__s0 | opd (TRL) | – | – | – | – | – | – | – | 1.0 | True | 500 | 1e-05 | 2.0 | 8 | 1.0 | – |
| Qwen3-4B__distillm2__s0 | distillm2 | False | – | – | – | – | – | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__mech__s0 | mech | True | 0.1 | 0.1 | attn,inter | znote | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__mech__s1 | mech | True | 0.1 | 0.1 | attn,inter | znote | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__mech__s2 | mech | True | 0.1 | 0.1 | attn,inter | znote | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__vanilla_bf16__s0 | vanilla | True | 1.0 | 1.0 | attn,write,inter | none | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__vanilla_bf16__s1 | vanilla | True | 1.0 | 1.0 | attn,write,inter | none | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__vanilla_bf16__s2 | vanilla | True | 1.0 | 1.0 | attn,write,inter | none | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__mech_fp32_l0.01__s0 | mech | False | 0.01 | 0.01 | attn,inter | znote | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__mech_fp32_l0.01__s1 | mech | False | 0.01 | 0.01 | attn,inter | znote | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__mech_fp32_l0.01__s2 | mech | False | 0.01 | 0.01 | attn,inter | znote | 40 | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__vanilla__s0 | vanilla | False | – | – | – | – | – | topk | 2.0 | True | 493 | 1e-05 | 2 | 8 | – | 1.0 |
| Qwen3-4B__vanilla__s1 | (config not on AICR) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Qwen3-4B__vanilla__s2 | (config not on AICR) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

Precision-matched references, from these configs: **OPD** (TRL; bf16 weights without an fp32 master copy, `model_init`
dtype bf16, `bf16=True`; β 1.0; 500 examples; YaRN 1.0 in training; no mechanism term, so no λ) → bf16 CoT-KD
(`vanilla_bf16`, s0–s2) and bf16 MISTILL (`mech`, λ 0.1, s0–s2). **DistiLLM-2** (fp32 master; d2_beta 1.0; topk; YaRN 2.0;
no λ) → fp32 CoT-KD (`vanilla`, s0–s2) and fp32 MISTILL at its selected λ (`mech_fp32_l0.01`, λ 0.01, s0–s2). The λ / terms
printed for `vanilla_bf16` are argparse defaults: the vanilla arm has no mechanism term. `Qwen3-4B__vanilla__s1/s2` live under
`DT-000/runs` (the check looked in DT-001); read on Explorer, they are fp32 (bf16_params False), topk, YaRN 2.0, thinking,
493 examples, lr 1e-5, 2 epochs, batch 8 — the s0 recipe. Source as §B.1.

### D.2 Runs

Both checkpoints exist only on Explorer (`${EXPLORER_DURABLE}/artifacts/DT-000/runs/Qwen3-4B__{opd,distillm2}__s0/final`;
AICR holds the configs and `WEIGHTS_ON_EXPLORER.txt`). They have no HD-S pass. **The chains run on Explorer, where the
weights are**: no weights move and no key is added anywhere. `scripts/dt014/d_explorer.sh` builds the track's tree there and
submits one `slurm/dt001_s6_arm.sbatch` per arm (STAGES "hds m4", LANES 3, partition gpu, one H200, 8 h wall; the passes
resume per note if a wall is hit). The read side's own numbers per note go to AICR as a small JSON (`read_d.py dump`:
per-note recoveries keyed by example id, no text); the references' M6 cells are on AICR.

### D.3 Reading (fixed now)

`scripts/dt014/read_d.py`. For each arm X, against its **precision-matched** references, P2C k 40, X's one seed against the
reference's three seeds note-clustered (per note the mean of X − ref_s), 10,000-draw note bootstrap; X − ref s0 beside.

| Reading | Condition |
|---|---|
| **CARRIES** | X − CoT-KD interval above 0 AND X − MISTILL point ≥ −0.02: the best task baseline already reaches MISTILL's own-heads level |
| **PARTIAL** | X − CoT-KD interval above 0 AND MISTILL − X interval above 0 |
| **NONE** | X − CoT-KD interval includes 0 or lies below it: the baseline does not carry the property |
| MIXED | anything else, reported cell by cell |

Secondary: k 8; P2 at k 40; X − untrained Qwen3-4B (`M6-Qwen3-4B__base`). What each reading does for the paper (round 3
decides): CARRIES is a significance hit to report plainly (MISTILL's distinctive property is not distinctive against OPD /
DistiLLM-2); NONE strengthens the baseline comparison (R2's first question). Caveats stated with any reading: one seed per
arm; OPD trained through TRL on 500 examples (the others 493) at YaRN 1.0 (read at 2.0, as every Qwen3-4B cell); OPD's
bf16 has no master copy, like bf16 MISTILL's.

---

## 5. Placement, GPU-hours, cost

**Queue state, 2026-12-19 ≈ 16:27 EST** (`sbatch --test-only`, a 12 h / 1 GPU / 160 GB job): AICR b200-batch → est. start
2026-12-29 16:00; rtx-batch → 2026-12-23 11:15; rtx-devel (the smoke, 1.5 h) → 2026-12-20 02:17 (partition totals at 16:19:
rtx-devel 8 running / 439 pending, rtx-batch 114 / 1,519, b200-devel 13 / 391, b200-batch 133 / 1,898). Every AICR wait is
far above 45 min, so by the standing rule the GPU work goes to **Lambda** (A, B) and to **Explorer** (D, where its weights
are). Explorer gpu / one H200: a 1.5 h job est. 2026-12-20 00:51. AICR maintenance (Jan 19 05:00 – Jan 20 05:00) does not
bind work placed off AICR.

**Lambda, `lambda-cloud avail` at 16:27 EST:** gpu_1x_h100_sxm5 (80 GB) USD (withheld)/hr, us-southeast-1; gpu_1x_h100_pcie (80 GB)
USD (withheld)/hr, us-west-3; gpu_2x_h100_sxm5 USD (withheld)/hr, us-south-2; gpu_8x_h100_sxm5 USD (withheld)/hr; gpu_8x_a100_80gb USD (withheld)/hr. (A box
`dt015-smoke` is billing; it is another track's and is not touched.) Peak memory: 38.9 GiB SmolLM3-3B, 53.0 GiB Qwen3-4B →
one 80 GB H100 per cell.

| Part | Work | GPU-h (est.) | Where |
|---|---|---|---|
| A smoke | 2 students × 2 keys × 1 step | ≈ 0.5 | AICR devel / Explorer (racing), or the first step of each A box |
| A SmolLM3-3B | train (≈ 3 h B200, ≈ 4 h H100) + test eval ≈ 1.4 + HD-S/M4 chain ≈ 3.5 | ≈ 9 | Lambda 1× H100 |
| A Qwen3-4B | train ≈ 6–7 (≈ 200 s/step × 124 steps on H200) + eval ≈ 1.4 + chain ≈ 7 | ≈ 15 | Lambda 1× H100 |
| A Qwen3-4B legacy control (only on the lead's go, §A.3) | as above | ≈ 15 | Lambda 1× H100 |
| B | HD-S × 3 ≈ 5; V2 M4 × 6 ≈ 3.6; CoT-KD val eval ≈ 1; test evals × 3 ≈ 4.2; test M4 × 3 ≈ 5.4 | ≈ 19 | Lambda 1× H100 (3 lanes for the HD passes) |
| D | HD-S + M4 for OPD s0 and DistiLLM-2 s0 | ≈ 14 | Explorer H200 (USD (withheld)) |
| **Total, Stage 2** | | **≈ 58 (+15 control)** | Lambda ≈ 44 GPU-h ≈ USD (withheld) on single H100s, ≈ USD (withheld) with staging and tails; Explorer ≈ 14 |

Recommended at Stage 1: one single-GPU H100 box per A student plus one for B (three boxes, started together; superseded by §7: two boxes, Q = Qwen3-4B A + control, S = SmolLM3-3B A + B; staging from AICR as in
`lambda-gpu-workflow`, sha256-verified pull-back to AICR `/scratch/$USER/dt014/tree` then `/work`, terminate). Not
an 8× box: its idle tail (A's Qwen3-4B cell is ≈ 1.7× SmolLM3's) would cost ≈ USD (withheld). The mech trainer is CPU-bound on Lambda
H100s (≈ 185 s/step measured earlier for SmolLM3-3B), so the train estimates above may stretch by ≈ 20–30%.

**What would follow** (not launched by this track): A moves a student → MISTILL s1–s2 with the fix on that student, ≈ 18
GPU-h (SmolLM3-3B) / ≈ 30 (Qwen3-4B); B FAVOURABLE → fp32 SmolLM3-3B seeds 1–2 at the pick, ≈ 45 GPU-h.

## 6. The fp32 checkpoints (AICR scratch purge)

The nine fp32 SmolLM3-3B λ-grid runs (`/scratch/$USER/dt012_pull/boxA/tree/artifacts/DT-001/runs/`: λ 0.001 and
0.003 s0–s2, λ 0.01 / 0.03 / 0.1 s0; ≈ 5.8 GB each, ≈ 52 GB) had mtimes of Dec 15–17 (purge ≈ Jan 14–16). `/work` has
≈ 52 GB free (95% full), so they were **touched in place, not copied**: 2026-12-19 16:11 EST, AICR cpu job 2274614
(`/scratch/$USER/dt014/touch_fp32.sh`), the whole Box A pull tree, 8,211 files, all now mtime 2026-12-19 → next
purge ≈ 2027-01-18 20:00. **Owed: touch again by ≈ 2027-01-10** if they are still needed then (AICR maintenance starts Jan 19
05:00). Box B's pull tree (`dt012_pull/boxB`, Dec 17) is not this track's and was not touched.

## 7. Lock and launch (Stage 2; the lead's go 2026-12-19)

**Boxes** (placement approved by the lead 2026-12-19; Lambda, advisor's account, standing permission; single H100 80 GB):
- **box Q** — A Qwen3-4B (`a_cell.sh ST=Qwen3-4B STAGE=all`), then the control (`CONTROL=1 KEY=legacy`, STAGE=all).
- **box S** — A SmolLM3-3B (`STAGE=all`), then B's selection steps (`b_cells.sh`: hds for λ 0.01 / 0.03 / 0.1; v1 and v2
  for all six arms; valev for CoT-KD s0). It stops there. The selection (`select_b.py`) runs; `LOCK_B_READ` is written
  naming `B_SELECTION.json`; only then B's test step (λ 0.01, 0.03, 0.1) runs. The test notes are touched only after the
  pick is fixed (§B.2).
- **D** — Explorer, one H200 per arm (`d_explorer.sh submit`).
Two boxes, not three: the wall clock is set by box S (≈ 9 + 19 GPU-h) either way. Box S runs B's selection steps
first, then A SmolLM3-3B, so the selection, its lock and its commit happen while the box trains (no idle wait), then B's
test step (amendment 2: order on box S). Queues: `scripts/dt014/box_run.sh`; pull-back: `scripts/dt014/pullback.sh`. Each box's tree is
`/home/ubuntu/mistill` (`slurm/site-lambda.sh`), so one lock file is valid on both boxes.

**Inputs and their check.** Staging (from AICR, an `srun -p cpu` job, never the login node) writes on AICR, before it
copies, `DT-014/inputs_<box>.sha256`: one sha256 line per file of every staged input directory (targets_mech_dtk,
targets_dtk, las_sim, TR-007, TR-008, HD-S-<student> base sets, data/mimic4/dtk and tr006k, the B checkpoints and their
existing HD-S / val-eval dirs, the models). The box runs `sha256sum -c` on it after staging; a single failure stops the box.

**Locks** (`scripts/dt007/lock.py write`, never rewritten; each copied into `PLAN/locks/DT-014/` and committed and pushed
before the first output it covers):
- `LOCK_A_Q.json` / `LOCK_A_S.json` (amendment 2: one per box, because each box's staged inputs differ; identical code
  hashes) — code:
  this plan, `src/mistill/*.py`, `scripts/train_student.py`, `scripts/eval_*.py`, `scripts/vllm_generate.py`,
  `scripts/las_simulator.py`, `scripts/attribute_heads.py`, `scripts/knockin_bins.py`, `scripts/read_attribution.py`,
  `scripts/dt014/*`, `scripts/dt007/lock.py`, `slurm/*.sh`, `slurm/*.sbatch`; inputs: `inputs_<box>.sha256`,
  `mech_config.json`, the box's base `HD-S-<student>/head_sets_contrast.json`, the dtk and tr006k manifests
  (`scripts/dt014/lock_dt014.sh`).
- `LOCK_B_SEL.json` (box S, after its check, before B's first output) — the same code; inputs: `inputs_S.sha256`, the six
  arms' `config.json`, the V1 / V2 manifests.
- `LOCK_B_READ.json` (amendment 2: on AICR, where `read_b.py` runs, after `B_SELECTION.json` is pulled there; code: the
  readers) — names `B_SELECTION.json`. Box S runs B's test step only after it is committed (`GO_B_TEST`, `box_run.sh`).
- `LOCK_A_READ.json`, `LOCK_D_READ.json` (AICR, code only: the readers and their helpers; written now, before any cell output).
- `LOCK_D.json` (Explorer tree; code: the chain; inputs: both checkpoints' `model.safetensors` and `config.json`).

**Pull-back** (AICR cpu job; lambda-gpu-workflow): every output dir of a finished cell (the run dir without
`checkpoint.pt`, its eval, `HD-S-`, `M6-`, `HDV1-`, `MV2-` dirs) is copied to `/scratch/$USER/dt014/tree/artifacts`,
verified file by file by sha256 against the box, and then marked `BACKED_UP_OK`. A box is terminated only on that mark for
all its cells, at once; no idle burn.

**Reads** on AICR only through the committed readers: `read_a.py` (all four A cells in), `select_b.py` → `read_b.py`,
`read_d.py dump` (Explorer) → `read`. Config audit of every new config.json against its reference before its read.
## 8. Run log (appended)

- 2026-12-19 (this track, Stage 1): draft written; code at 4b8183b (fix, tests, audit, launchers, readers); tests on AICR cpu
  (jobs 2274501, 2274523); fp32 checkpoints touched (§6); AICR tree built (job 2274694: 73 links, none broken; V1 / V2
  manifests 50 / 50 examples).
- 2026-12-19: the AICR cpu queue held the audit (-c 16, then -c 4 resubmitted as 2274608 / 2274609), so the same code also
  ran on Explorer `srun -p short` (12731940 SmolLM3-3B, 12731941 Qwen3-4B). Qwen3-4B: AICR and Explorer outputs identical
  in every phase count. AICR job 2274609 (SmolLM3-3B) then completed: identical to Explorer's in every phase and cross-tokenizer count.
- 2026-12-19: `cfg_check.py` (AICR srun 2274735) for §B.1 / §D.1; `read_a.py --preview` (AICR 2274727) for §A.3's ε.
- 2026-12-19, 6c46f05: `a_smoke.sbatch` takes its tree from the environment; `d_explorer.sh` gains `smoke` and links run A's
  training inputs (read-only) into the Explorer tree (`setup` rerun: 0 broken links). Smoke submitted: AICR 2274719,
  Explorer 12732044.
- 2026-12-19: smoke PASS on Explorer 12732044 (§A.4); AICR 2274719 cancelled. AICR SmolLM3-3B audit 2274609 = Explorer's.
- 2026-12-19, amendment 1 (lead's review): Qwen3-4B legacy-key control trained alongside A; a Qwen3-4B MOVED needs corrected − control to pass too (§A.3); the SmolLM3-3B coverage sentence (§A.1); boxes, locks and pull-back (§7). Committed before any lock.
- 2026-12-19, amendment 2 (before any lock): LOCK_A is one file per box (LOCK_A_Q, LOCK_A_S; inputs differ); LOCK_B_READ is written on AICR where read_b runs; box S order = B selection steps, A SmolLM3-3B, then B test after GO_B_TEST.
- 2026-12-19 (Stage 2 launch). Lambda boxes (advisor's account), both gpu_1x_h100_pcie, us-west-3, USD (withheld)/hr each:
  **box Q** `dt014-q` id 64d65f62ba294f86a3aff192f58af01b (203.0.113.10); **box S** `dt014-s` id
  4162294713424cfa80d8d2e3b0e1ec03 (203.0.113.11). Env: `scripts/dt002/lambda_setup.sh` (cluster lock; vLLM 0.29.0 env; MTU
  lock 1500 to xfer / AICR; AICR pull key). Staging from AICR cpu jobs 2275359 (Q; the first try, 2275229, exited without
  copying and without output, rerun) and 2275230 (S): STAGE_OK, 6,206 / 8,601 files sha256-verified on the box. Locks (copies
  in `PLAN/locks/DT-014/`, code ccea332 for all): LOCK_A_READ, LOCK_D_READ (AICR 17:03 EST), LOCK_D (Explorer 17:05 EST),
  LOCK_A_Q, LOCK_A_S, LOCK_B_SEL (boxes 22:42 UTC); identical code hashes across A_Q / A_S / D. Queues started 22:42 UTC
  (`box_run.sh`). D: Explorer 12732463 (OPD), 12732464 (DistiLLM-2), one H200 each; `d_explorer.sh submit`'s own lock check
  was killed on the login node (hashing 16 GB), so the identical check ran in `srun -p short` (LOCK_D_CHECK_OK) and the two
  identical sbatch lines were issued by hand.
- 2026-12-19 23:50 UTC. Config audit, `Qwen3-4B__mech_keyfix__s0/config.json` against `Qwen3-4B__mech__s0`'s: besides
  `target_key` (nearmiss), `out`, machine paths and `started`, the new file carries keys the September code did not record,
  all at the values that reproduce the old path — `event_weight` 1.0 (weights applied only when ≠ 1.0), `task` icd (the
  existing path), `pools` / `pool_source` hd / `pool_seed_effective` 0 (the hd pools, recorded), `pool_file` empty —
  and `stop_after` 0 (no wall on a box; the original resumed under a 27,000 s wall). This is the code drift the control
  cell absorbs. Pace on the H100 PCIe: ≈ 290 s/step (step 10 at 2,908 s; loss 1.09 → 0.95, P2 1.44 → 1.20, peak 50.5 GiB);
  training ≈ 10 h. Box S: HD-S on λ 0.01 at ≈ 20 notes/h. Estimated box ends: Q ≈ 36 h (A + control), S ≈ 40–46 h.
- 2026-12-20, D done. Explorer 12732463 (OPD, 7 h 11 min) and 12732464 (DistiLLM-2, 7 h 10 min): HD-S then M4, 150 / 150
  notes each, ARM_DONE. `read_d.py dump` (Explorer srun 12743407; `d_dump.json` sha256 91a5bb3d…, identical on AICR) →
  `read_d.py read` under LOCK_D_READ (AICR cpu srun) → `/scratch/$USER/dt014/tree/artifacts/DT-014/D_RESULT.json`.
  **Reading: NONE for both arms** (X − CoT-KD at P2C k 40 not above 0). Secondary results that the reading does not
  decide but that must travel with it (round 3): at P2 k 40 both baselines sit above their MISTILL references, and at
  P2C k 8 DistiLLM-2 sits above fp32 MISTILL (λ 0.01); numbers in D_RESULT.json.
- 2026-12-20 18:41 UTC, B selection. Box S finished hds (λ 0.01 / 0.03 / 0.1), v1 + v2 (six arms) and CoT-KD s0's validation
  evaluation (B_SEL_DONE). `select_b.py` under LOCK_B_SEL on box S → `B_SELECTION.json` (sha256 517a456d…, identical on the
  box, the laptop and AICR; copy in `PLAN/locks/DT-014/`): all five λ eligible; **pick λ = 0.1, the grid's upper edge
  (outcome EDGE, §B.3)**. LOCK_B_READ written on AICR (13:41 EST) naming it; B's test step starts only after this commit.
- 2026-12-21 17:35 UTC, box Q BOX_DONE: Qwen3-4B__mech_keyfix__s0 (train 08:37 Dec 20, eval, chain CELL_DONE 20:10) and the
  control Qwen3-4B__mech_pctrain_t1__s0 (CELL_DONE 17:35). Final pull-back AICR cpu job 2302130: 2,542 files, 16 GB, sha256
  identical to the box, linked into the tree; BACKED_UP_OK Q 17:45 → box Q terminated 17:46 UTC (≈ 44 h × USD (withheld) ≈ USD (withheld)).
  (A mid-run snapshot, job 2289282, had pulled the corrected cell at 20:19 Dec 20.)
- 2026-12-21 21:12 UTC, box S BOX_DONE (B test step for λ 0.01 / 0.03 / 0.1 after GO_B_TEST). Final pull-back AICR cpu job
  2304883: 7,884 files, 7.1 GB, sha256 identical, linked; BACKED_UP_OK S 21:21 → box S terminated 21:23 UTC (≈ 49.5 h ×
  USD (withheld) ≈ USD (withheld)). No DT-014 box remains.
- Config audits before the reads: SmolLM3-3B__mech_keyfix__s0 and the Qwen3-4B control against their s0 references differ
  only in `target_key` (nearmiss / legacy), the default-valued keys listed for the Qwen corrected cell above, `stop_after`,
  paths and `started`.
- **A read** (`read_a.py` under LOCK_A_READ, AICR cpu srun; `/scratch/$USER/dt014/tree/artifacts/DT-014/A_RESULT.json`,
  copy in `PLAN/results/DT-014/`): **A_MOVES = false.** SmolLM3-3B: D_own −0.0060 [−0.0151, +0.0037], D_task +0.0030
  [−0.0180, +0.0249], NOT_MOVED both; corrected − PC-T −0.0020 [−0.0117, +0.0082]. Qwen3-4B: D_own −0.0018 [−0.0053, +0.0018],
  D_task +0.0067 [−0.0130, +0.0278], NOT_MOVED both, and against the control (amendment 1) NOT_MOVED both; control − original
  +0.0008 [−0.0034, +0.0055] own-heads, +0.0061 [−0.0149, +0.0253] task. Secondary, deciding nothing: Qwen3-4B at P2C k 8 the
  corrected cell is below the original, −0.0170 [−0.0219, −0.0118], beyond the k-8 seed spread (0.0025); at P2 k 40 −0.0051
  [−0.0078, −0.0025]. By §A.3: disclose the collision and the fix; no retraining; existing readings stand.
- **B read** (`read_b.py` under LOCK_B_READ; `B_RESULT.json`): pick λ 0.1 → **EDGE**, no seeds recommended. Its seed-0 test
  contrast against fp32 CoT-KD s0: P2C k 40 +0.330 [+0.287, +0.373], k 8 +0.166, but task −0.044 [−0.071, −0.017] (not
  non-inferior at −0.02) and valid-answer rate 0.473; the validation margin did not hold on test. The interior λ 0.01 and
  0.03: k 40 +0.158 [+0.129, +0.187] and +0.136 [+0.104, +0.168], task −0.021 [−0.052, +0.010] and −0.009 [−0.034, +0.018]. The
  pre-registered λ* = 0.001 stays the primary fp32 number.
