# DT-011-USE: can the student's own decision heads be used? Evidence localization and error flagging

Status: **DRAFT pre-registration, 2026-12-15.** Written after the author's go (2026-12-15) and before any DT-011 code or output. It
becomes binding when `$A/DT-011/USE/LOCK.json` is written, after the smoke and before any real output. Changes after the lock are
amendments: dated, numbered, and made before the outputs they affect.

## 1. Question

Earlier campaigns measured what the students' own decision heads *attend to* (DT-007 B2 / E-B2: evidence lift on CodiEsp-X and
MDACE). They never measured whether that attention can be *used*. DT-011-USE asks two things, both answerable from the existing
checkpoints with no training:

- **A. Evidence localization.** Ranking a note's 32-word windows by the pooled attention of a student's own heads at a code's
  decision: does the ranking find the windows a human coder marked as that code's evidence better for MISTILL students than for
  CoT-KD students, and better than random heads trained with the same terms?
- **B. Error flagging.** Given the codes a student itself emits, do features of its own heads at each code's decision tell right
  codes from wrong ones, beyond the model's own confidence, and more for MISTILL than for CoT-KD?

A positive answer gives a use of the installed mechanism that a reader can see. A negative answer is reported as one.

## 2. Part A: evidence localization (inference only, teacher-forced)

1. **Corpora.**
   - **MDACE (PRIMARY):** the DT-007 Stage E set `$D/data/mimic3/mdace/k`, 299 charts, gold = `evidence.json`. Read on the
     teacher's MDACE traces `$A/DT-007/E/teacher/GEN-mdace`, as in E-B2.
   - **CodiEsp-X test250 (secondary, replication):** the DT-007 B2 inputs and traces.
2. **Unit.** An event of the window role, as in E-B2: the 8 trace positions before a P1 event whose code has ≥ 1 gold span
   (`select_events` unchanged). Secondary roles are the P1 event position and P2C.
3. **Windows and gold.**
   - Windows = the adapter's note buckets (`task.build_buckets`, kind `note`; 32 words).
   - A window is *gold* for an event if it overlaps a gold span of the event's code. This is the `gwin` set of DT-007, now kept
     per window.
   - Events whose note has a single window, or where every window is gold, are excluded (no ranking to score) and counted.
4. **Score per window.** s_w = the pooled attention mass on the window's tokens, summed over the role's positions, for each pool:
   - `own`: the arm's own in-domain ranking (PRIMARY), P1 pool for the window role;
   - `random`;
   - `sup`;
   - `own_cx` (CodiEsp only);
   - `teacher`: its prose-time locus pool.

   Pools are built exactly as in DT-007 (`EH.build_pools`).
5. **Baselines (model-free or per arm).**
   - **BM25** (k1 1.2, b 0.75) between the code's own inventory description and each window. Tokens: lower-cased words of length
     ≥ 2; document frequencies over the note's own windows. Computed where the data lives; only scores are stored.
   - **Gradient × input:** |∇_x m · x| summed over each window's tokens, where m is the P1 margin of the event's chapter letter at
     the event position. It is computed on the first P1 event of each evidenced code, for three models (untrained, bf16 MISTILL s0,
     bf16 CoT-KD s0): one backward pass per event over a ~30k-token prompt is the cost. It is compared on the same events.
   - **All-heads mean:** the uniform average over every head of every layer at the role's positions.
   - **Uniform-random ranking:** the expected AP of a random order, analytic.
6. **Metrics, per event.**
   - **AP** (average precision of the gold windows in the s_w order; ties broken by window index).
   - **R@3** = |gold ∩ top-3| / min(3, |gold|).
   - Per input: the mean over its events.
7. **Arms.**
   - The 18 E-B2 models (Qwen3-4B): bf16 MISTILL s0–s2, bf16 CoT-KD s0–s2, fp32 CoT-KD s0–s2, fp32 MISTILL λ 0.01 s0–s2,
     RandHeads pool0 λ 0.3 s0–s2 (fp32, matched selection), no-window s0, the untrained model, the teacher.
   - Plus the four bf16 RandHeads runs (`mech_randheads_t1` s0, s1; `mech_randheads_pool0_t1` s1, s2), each with its own
     in-domain head sets.
   - SmolLM3-3B (secondary, only if its MDACE smoke passes the mapping check): bf16 MISTILL s0–s2, bf16 CoT-KD s0 (plus s1, s2 when
     those runs exist), fp32 CoT-KD s1, the untrained model.
8. **PRIMARY.** MDACE, `own` pool, window role, MAP: bf16 MISTILL − bf16 CoT-KD.
   - Statistic: DT-007's `mean_contrast` (per input, the seed-averaged difference on the common support of the three seed pairs;
     the mean with a 10,000-draw input bootstrap, seed 0; median; sign test).
   - **Detected** = interval above 0.
   - **MEANINGFUL** = detected AND point ≥ +0.05 AND bf16 MISTILL − bf16 RandHeads (the four runs averaged, per input) ≥ +0.02
     with its interval above 0.
9. **VALIDITY (reported first).** The teacher's locus pool must localize: teacher MAP − uniform-random expected AP, with the input
   bootstrap interval above 0. If it fails, Part A is labelled "no target" and is not read as positive.
10. **Secondaries (reported, decide nothing).**
    - R@3 for the primary contrast.
    - The fp32 pair (fp32 MISTILL λ 0.01 − fp32 CoT-KD).
    - MISTILL − RandHeads, fp32 matched-selection pool.
    - MISTILL − untrained.
    - MISTILL − no-window s0 (the window term's share).
    - The P1 event position and P2C roles.
    - `sup` and `random` pools.
    - MISTILL against BM25, gradient × input and all-heads mean (absolute MAP, each with its interval). This is the "would an
      auditor use it" check: MISTILL more than 0.10 below the best non-attention baseline is reported as "not competitive".
    - CodiEsp-X test250 replication of the primary.
    - SmolLM3-3B: bf16 MISTILL − bf16 CoT-KD (one CoT-KD seed unless more exist; stated).

## 3. Part B: error flagging (inference only, on the students' own outputs)

1. **Data.**
   - The 150 test notes (`data/mimic4/dtk`, test split).
   - Each arm's own generations `$A/DT-001/eval/<arm>/generations/<ex>.txt`, read as a run (the `own_trace_run.py` layout).
   - Gold from the manifest.
2. **Unit.** Each distinct code in the arm's parsed final answer (`parse_answer` on its generation). Label y = 1 if the code is
   gold. Notes with an invalid answer contribute no units (the count per arm is reported).
3. **The code's decision.**
   - The code's P1 event in the arm's own generation. The extractor emits P1 and P2 events only at a code's first mention
     (`events.extract_events`), so this is the code's first mention, in the reasoning or the answer.
   - A code with no P1 event (bad tokenization, or a letter without competitors) is not a unit; counted per arm.
   - The model is teacher-forced on its own generation.
4. **Features.** All from the arm's own `own` pool, at the window role (8 positions) and at the P1 position.
   - **Head features (H):**
     - mass on the code's own candidate line;
     - mass on all candidate lines;
     - mass on the note;
     - the note-window distribution's normalized entropy and its max share;
     - mass on the trace before the position.
   - **Confidence features (C):** the P1 margin, the mean margin of the code's later characters (`margins.jsonl`'s definition at
     these events), and the code's mean token log-probability.
5. **Model.**
   - Logistic regression (standardized, L2, C = 1) with note-grouped 5-fold cross-validation, repeated 10 times (seeds 0–9);
     pooled out-of-fold AUROC.
   - **Δ_arm** = AUROC(C + H) − AUROC(C).
6. **PRIMARY.** Qwen3-4B bf16: Δ_MISTILL − Δ_CoT-KD.
   - Each seed pair is fit separately; the contrast is the mean over the three pairs.
   - Interval: 2,000 note-bootstrap draws (seed 0), refitting both models inside each draw.
   - **Detected** = interval above 0.
   - **MEANINGFUL** = detected AND Δ_MISTILL ≥ +0.03 with its own interval above 0 AND the contrast ≥ +0.02.
7. **Secondaries.**
   - Δ for every arm with an interval.
   - AUROC(C) and AUROC(C + H) absolute.
   - The fp32 pair.
   - RandHeads (bf16, four runs).
   - SmolLM3-3B (reported with its valid-answer counts; small n stated).
   - Per-feature coefficients, descriptive.

## 4. Readings, fixed now

- **A MEANINGFUL:** the students' own heads localize coder-marked evidence better after MISTILL, and better than the same terms on
  random heads. This is a usable payoff, stated with the deletion boundary (the decision does not depend on the evidence more;
  DT-007 D1 / E-D1).
- **A detected but not meaningful:** a direction, not a payoff.
- **A not detected, or MISTILL ≈ RandHeads (within ±0.01):** the ranking adds no localization value. Reported.
- **B MEANINGFUL:** the installed heads carry information about the student's own errors beyond its confidence. Otherwise reported
  as a null.
- Neither part changes any earlier result.

## 5. Implementation, guard, lock

- **Scripts:**
  - `scripts/dt011/use_localize.py`: Part A. It imports DT-007's helpers unchanged and adds per-window masses, BM25,
    gradient × input and the all-heads pool.
  - `scripts/dt011/use_flag.py`: Part B features.
  - `scripts/dt011/use_read.py`: both readers, with the MDACE / CodiEsp / test labels.
  - `scripts/dt011/use.sbatch`, `scripts/dt011/lock_use.sh`.
  - `tests/test_dt011_use.py`: AP / R@3 / BM25 / the contrast on synthetic inputs.
- **Outputs:** numbers and code strings only; no note text is printed or stored.
- **Smoke:** into `$A/DT-011/USE_smoke` (never read). `LOCK.json` (code, every input, this file's hash) is written after the smoke
  and before any real output. Every real pass checks the lock. No result file is ever overwritten.
- **Hardware:** AICR RTX PRO 6000 (inference). The gradient pass needs one backward over a ~30k-token prompt: B200 if it does not fit.
- **Cost estimate:** Part A ≈ 40–60 GPU-h (27 models × MDACE + CodiEsp; gradient passes the larger share); Part B ≈ 20–30 GPU-h;
  total ≈ 60–90 GPU-h. Measured on the smoke.

## 6. Run log

- 2026-12-15: draft written after the author's go; nothing has run.
- 2026-12-15 ≈ 18:35 UTC: smoke on a Lambda H100 (`USE_smoke`, never read as a result). Part A ran on 2 MDACE inputs and one arm (bf16
  MISTILL s0), with `--all-heads --grad`: ≈ 22 s per input, peak 20.6 GB. Part B ran on 3 test notes, ≈ 2 s per note. Both readers were
  run on copies of the smoke files to check the code path. What was seen: one arm's levels on 2 inputs; no contrast between arms. Changes
  from the smoke: none to the design; gradient checkpointing was added to the gradient pass, a memory fix.
- 2026-12-15: hardware for the real run.
  - The AICR RTX / B200 queues give no start estimate, so the run goes to Lambda (the author's standing go).
  - Students: 8× A100 40 GB, eight lanes. Teacher: the H100.
  - Results are pulled back to AICR `$A/DT-011/USE` and verified by file count and bytes; the boxes are then torn down.
- 2026-12-15: §2 item 7 clarified. The fp32 CoT-KD checkpoints and their test generations are under `DT-000` (`runs/`, `eval/`). The four
  bf16 RandHeads runs have no CodiEsp ranking, so they enter the MDACE cells only.

- 2026-12-16 (AMENDMENT 1, the author's decision, made before any DT-011 output is read: `use_read.py` has not run on the real
  outputs). Two arms are added to §2 item 7, because the round-1 readers asked whether the use beats a student trained with
  attention supervision but no characterization (R1, R3) and a student distilled through features rather than attention:
  - `Qwen3-4B__mech_uniform_t1__s0` (DT-001; all pool-layer heads, unranked; the only seed that exists) and
    `Qwen3-4B__feature_kd__s0` (DT-000; the only Feature-KD seed with its own in-domain head sets; DT-000's adapter-seed caveat
    applies). Both run Part A on MDACE (no CodiEsp ranking exists for either) and Part B, by the same code, in their own box tree
    with their own lock.
  - Reading, fixed now and **descriptive only** (one seed each; it changes no §4 reading and not the PRIMARY): per input, the
    bf16 MISTILL seed-average minus the arm, on the common support, with the same bootstrap, median and sign test as item 8;
    reported as "above", "not distinguished" or "below" by its interval. Feature-KD s1–s2 lack own head sets (they need the HD
    attribution passes first) and are not added.

- 2026-12-16 (AMENDMENT 2, before any Part A output of these runs exists). `mech_randheads_t1` s0 and s1 were trained on
  2026-09-22, before the trainer recorded a pool seed: it drew the random heads with Python's salted `hash(kind)` and no
  `PYTHONHASHSEED`, and stored no pool, so their trained pool cannot be rebuilt (Part A stopped with a TypeError). Fix
  (`scripts/dt007/evidence_heads.py`): for such runs the trained-pool panel is omitted, with a printed note; every other panel
  (sup, own, random) is computed unchanged. The PRIMARY and its RandHeads comparison use the `own` pool, so they are unaffected;
  the trained-pool panel of the RandHeads average is over the two `pool0_t1` runs only, disclosed. These two runs' Part A runs in
  their own box tree and lock (Part B, which never reads the trained pool, ran in the original lanes). No published result
  rebuilt these pools (DT-007 never read these runs; the paper uses their training outcomes and own heads only).

- 2026-12-16 (AMENDMENT 3, the author's decision of 2026-12-16, made before any output of the two added arms exists and before
  `use_read.py` has run on the real outputs). Two more arms are added to §2 item 7: `Qwen3-4B__feature_kd__s1` and
  `Qwen3-4B__feature_kd__s2` (DT-000; same adapter-seed caveat as s0).
  - Their own in-domain head sets (`HD-S-Qwen3-4B__feature_kd__s{1,2}`) did not exist at amendment 1. They are made first, by the
    recipe that made s0's: the `hds` stage of the own-heads chain (`slurm/lambda_dt001_chain.sh`: `hd001_attribute.sbatch`, mode
    full, the 100 `tr006k` val traces of `TR-007`, YaRN ×2, char events, then `hd001_readout.aicr.sbatch`, i.e.
    `read_attribution.py --contrast`), in their own box tree under their own lock. Nothing in that recipe is chosen for these arms.
  - Then each runs Part A on MDACE (no CodiEsp ranking exists for either) and Part B, by the same code as amendment 1 (with amendment 2's
    `evidence_heads.py`), in their own box tree with their own lock.
  - Reading: unchanged from amendment 1, except that the Feature-KD row now averages Feature-KD over its three seeds (s0, s1, s2)
    per input before the difference (bf16 MISTILL seed-average minus Feature-KD seed-average, on the common support, same
    bootstrap, median and sign test). It is therefore no longer single-seed for Feature-KD, but stays **descriptive only**: it
    changes no §4 reading and not the PRIMARY. The uniform-attention row stays single-seed.

- 2026-12-17 ≈ 01:45 UTC: the owed Part B rerun, the merge, the lock and the read.
  - **testB.** Part B was rerun for `Qwen3-4B__mech_fp32_l0.01__s0` and `Qwen3-4B__mech_randheads_pool0_l0.3__s0` in tree `~/dt011e` on
    the DT-011 box, under lock 2d85c551…. The original passes had "0 notes with a generation", because these runs' test generations live
    in `eval/<run>_test`; that directory was staged as `eval/<run>`. Each rerun has 150 notes. The tree was copied to AICR as
    `USE_lambda_testB`.
  - **Teacher passes (coordinator's decision, made before any result was read).** The PRIMARY teacher is the plan's H100 lane in
    `$A/DT-011/USE` (LOCK_h100.json 0757cfae…: `teacher/mdace` and `teacher/test250`, both with DONE). It is the plan's named lane and
    was complete and locked first. The reruns are a REPLICATE: `USE_lambda_teacher` mdace (lock 6a086011…) and `USE_lambda_box1`
    `teacher/test250`. They exist only because the H100 output was wrongly believed lost. Neither copy was chosen by its results.
    Check of the two copies, metadata only:
    - MDACE: 299 / 299 inputs, 5,769 events each, no input with a different event count or window count. Teacher-pool per-window masses:
      max absolute difference 0.0761, median per-event max 0.00028.
    - test250: 250 / 250 inputs, 5,192 events each, the same matching. Max 0.0413, median 0.00029.
    - The MDACE META.json files differ only in `model` and `run_dir` (box paths).
  - **Merge.** `$A/DT-011/USE` is left untouched. Two symlink roots hold every DONE pass of the lane trees: `USE_read` (H100 teacher)
    and `USE_read_teacherrep` (the replicate teacher; it differs only in `A/teacher/{mdace,test250}`).
    - Each root has 26 MDACE arms, 17 test250 arms and 24 Part B arms.
    - No pass is DONE in two trees, apart from the teacher passes above.
    - The failed box1 passes lack DONE and are not linked: teacher/mdace, randheads_t1 s0/s1 mdace, and B for fp32 s0 and
      randheads_pool0_l0.3 s0.
  - **Lane locks and code check.** USE_lambda_box1 265c9eaa…, USE_lambda_teacher 6a086011…, USE_lambda_amend1 dad4bba2…,
    USE_lambda_amend2 319d8610…, USE_lambda_testB 2d85c551…, USE_lambda_fkd12 459ae3ca…, and the H100 lock 0757cfae….
    - Each lock's 36 code hashes were compared with dt011-dt012. `use_read.py` and its imports match the branch in every lock. The only
      differences are `PLAN/DT-011-USE.md` (the amendments) and the pre-amendment-2 `evidence_heads.py` (H100, box1, teacher, amend1).
    - Every lane lock lists box input paths (`/home/ubuntu/...`), so none can pass `lock.py check` on AICR.
  - **Read lock.** A supplementary read lock, `$A/DT-011/USE_read_LOCK.json` (sha256 c0ca0298…), was written on AICR with `lock.py`.
    - Code: the box1 code set plus every repo file the readers import (`scripts/dt005/codiesp/codiesp_io.py`,
      `scripts/dt005/screen_native.py`) and `scripts/dt011/use_read_amend.py`, 39 files. They are taken from dt011-dt012 @ 4dd9750 via
      `git archive`, so `code_commit` is empty and the commit is stated in its rule.
    - Inputs: all 31,516 files under both roots.
    - Every read checked this lock; `--no-lock` was never used.
  - **Read.** Commit 4dd9750 (`use_read_amend.py` committed before the read). Outputs: `USE_RESULT_A_mdace`, `USE_RESULT_A_test250`,
    their `_teacherrep` twins, `USE_RESULT_B` and `USE_RESULT_AMEND`.
    - Part A ran in the `mistill` env.
    - Part B and the amendment reading ran in the `dt005_cpu` env (scikit-learn 1.9.1, numpy 2.4.6, scipy 1.18.1). The `mistill` env
      on AICR has no scikit-learn; its first attempt stopped at the import and wrote nothing.

- 2026-12-17 (clarification, the author's decision, made AFTER the read; it changes no label). Amendments 1 and 3 say "per input ...
  same bootstrap ... as item 8", which is Part A's wording; Part B has no per-input score. For Part B the two control rows are read by
  Part B's own PRIMARY statistic, as `use_read_amend.py` does: Δ_MISTILL − Δ_arm (AUROC(C+H) − AUROC(C) per arm), note bootstrap
  with refit (`use_read.boot_delta_contrast`, 2,000 draws). Both rows are "not distinguished" by it; since Part B's PRIMARY is not
  detected, these rows are reported in the appendix only, never as a main-text finding.

- 2026-12-17 (AMENDMENT 4, the author's decision, made AFTER the read of §2 item 9; disclosed as post hoc). The "MISTILL − RandHeads,
  fp32 matched-selection pool" secondary (§2 item 9; `G["rand_fp32_matched"]` in `use_read.py`) pairs bf16 MISTILL at its default λ 0.1
  (`Qwen3-4B__mech__s<k>`) with bf16 RandHeads at its DT-003 A2 pick λ 0.3 (`Qwen3-4B__mech_randheads_pool0_l0.3__s<k>`). Both runs
  are bf16 (`bf16_params: true` in their configs), so the label "fp32" in §2 items 5 and 9 is wrong, and only RandHeads is at its
  selected λ. That contrast stays reported as read (−0.004 on own | window | MAP), under the corrected label "MISTILL λ 0.1 −
  RandHeads λ 0.3 (bf16)".
  - Added: the selected-λ matched contrast, each arm at its own A2 pick: `Qwen3-4B__mech_l0.03__s<k>` (MISTILL's A2 pick) minus
    `Qwen3-4B__mech_randheads_pool0_l0.3__s<k>`, seed-matched, k = 0, 1, 2.
  - The three MISTILL λ 0.03 runs use their existing own head sets (`HD-S-Qwen3-4B__mech_l0.03__s<k>`) and their test generations
    (s0 from `eval/<run>_test`, staged as `eval/<run>` as in the testB rerun; s1, s2 from `eval/<run>`). They run Part A on MDACE and
    Part B by the same lane code (`lambda_lane.sh`, amendment 2's `evidence_heads.py`), in their own box tree under their own lock.
    Weights from Explorer (the author approved a temporary Explorer key on the box for this copy, removed afterwards).
  - Reading, fixed now (`scripts/dt011/use_read_amend4.py`): Part A, the same seven cells and statistic as the item 9 secondary
    contrasts (`mean_contrast`); one context row, MISTILL λ 0.03 − bf16 CoT-KD (own | window | MAP); Part B, Part B's PRIMARY statistic
    (`boot_delta_contrast`). Labels "above" / "not distinguished" / "below" by the interval. Secondary and descriptive: it changes no
    §4 reading and not the PRIMARY, and the paper states that it was added after the read.

- 2026-12-17 ≈ 03:10–04:10 UTC: AMENDMENT 4 run and read.
  - Box A (Lambda 8×A100-80GB) tree `~/dt011f` (own lock `LOCK.json` 14d9673c…, 38 code / 18 inputs, written 03:10:36 before any
    output). Inputs staged from AICR (digests equal); the three λ 0.03 weight files from Explorer by a temporary key (removed after),
    sha256 equal to the Explorer list. Lanes on GPUs 0, 2, 4: Part A MDACE ≈ 1,185 s, Part B ≈ 570 s each, all rc 0 with DONE.
  - Pulled to `$A/DT-011/USE_lambda_amend4` (1,360 files; digest over per-file sha256 475c105d… on both sides).
  - Read root `$A/DT-011/USE_read_amend4` (symlinks: the three λ 0.03 runs, RandHeads pool0 λ 0.3 s0–s2 and bf16 CoT-KD s0–s2 as in
    `USE_read`); supplementary read lock `USE_read_amend4_LOCK.json` 140543c6… (40 code at 36eef7d, 4,077 inputs); output
    `USE_RESULT_AMEND4.json` (env dt005_cpu). own_cx has no input for these runs (no CodiEsp ranking), as expected.

- 2026-12-17 (AMENDMENT 5, the author's decision, made after AMENDMENT 4's read; post hoc, disclosed). The author fixes the paper's
  MISTILL − RandHeads comparison as the one at EQUAL λ (same attention-loss weight, so only the targeted heads differ): the selected-λ
  contrast of amendment 4 compares arms whose λ was selected on task F1, not on localization, and gave RandHeads 10× the weight.
  Amendment 4 stays reported (appendix). The existing equal-λ point is λ 0.1 (§2 item 9's bf16 RandHeads average). Added, so that
  the equal-λ reading does not rest on one λ:
  - Two more equal-λ points from the DT-003 A2 grid, all RandHeads runs on the same random pool (pool_seed 0):
    λ 0.3: `Qwen3-4B__mech_l0.3__s0` − `Qwen3-4B__mech_randheads_pool0_l0.3__s0`;
    λ 0.03: `Qwen3-4B__mech_l0.03__s0` − `Qwen3-4B__mech_randheads_pool0_l0.03__s0` (and MISTILL's three λ 0.03 seeds averaged
    against that one RandHeads seed); and, for the same pool at λ 0.1, `Qwen3-4B__mech__s<k>` − `Qwen3-4B__mech_randheads_pool0_t1__s<k>`,
    k = 1, 2.
  - `mech_l0.3__s0` and `randheads_pool0_l0.03__s0` have no own head sets. They are made first by the recipe that made every
    own head set (`slurm/lambda_dt001_chain.sh` with STAGES=hds: `hd001_attribute.sbatch` mode full on the 100 `tr006k` val traces of
    `TR-007`, YaRN ×2, char events, 3 lanes on one 80 GB GPU, then `hd001_readout.aicr.sbatch`), in their own box tree under their
    own lock. Then Part A on MDACE only (these grid runs have no test generations, so no Part B), by the same lane code, under a
    second lock written after the head sets exist and before any Part A output.
  - Reading, fixed now (`scripts/dt011/use_read_amend5.py`): MDACE, own | window | MAP first, then R@3, P1, P2C; `mean_contrast`;
    "above" / "not distinguished" / "below" by the interval. Single-seed points are descriptive. Changes no §4 reading and not the PRIMARY.

- 2026-12-17 ≈ 04:35–11:00 UTC: AMENDMENT 5 run and read.
  - Box A tree `~/dt011g`. Head sets for `Qwen3-4B__mech_l0.3__s0` and `Qwen3-4B__mech_randheads_pool0_l0.03__s0` under
    `HDS_LOCK_amend5.json` 6eb6c462… (31 code / 627 inputs; a first copy of this lock landed in the DT-012 tree because
    `slurm/site-lambda.sh` hardcodes `MISTILL_DURABLE`; nothing ran from it, it was removed and the lock rewritten with explicit
    exports). Then the lane lock `USE/LOCK.json` ed57917c… (39 code / 13 inputs, 10:23:56) and Part A MDACE lanes on GPUs 1, 4
    (≈ 1,178 s each, rc 0, DONE).
  - Pulled to `$A/DT-011/USE_lambda_amend5` (603 files, digest 6f54f1e0…) and `$A/HD-S-<run>` (503 files each; d4e32abf…,
    1e2e3766…), digests equal on both sides; logs + HDS lock in `USE_lambda_amend5_logs/`.
  - Read root `$A/DT-011/USE_read_amend5` (symlinks per AMENDMENT 5); read lock `USE_read_amend5_LOCK.json` 7d9c5db7… (41 code at
    efcc33b, 3,311 inputs); output `USE_RESULT_AMEND5.json` (env dt005_cpu).
