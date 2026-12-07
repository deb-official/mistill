# DT-007 — explanation interpretability: do MISTILL students point to the evidence more faithfully than CoT-KD students?

**Status 2026-11-11 03:02 EST — current:** **Stage F COMPLETE** (opened on the author's go 2026-11-11 ≈ 00:05 EST; pre-registered in
§7b before the pass ran on any model): Sec. 4.6's evidence-attention read (E-B2 on MDACE) for the three 7–8B students of DT-006 Stages
1b / 1c. Validity is met for all three (15.77 [14.73, 16.88]). Primary, MISTILL(λ*) − CoT-KD, own, window, L_gwin, over the two seed pairs:
- **Qwen3-8B (λ 0.1), READ 02:49: POSITIVE**, +4.527 [+4.189, +4.873], 260 / 4 of 264 inputs, both seed pairs.
  - Larger than at 4B (+2.04).
  - RandHeads does not reproduce it: MISTILL − RandHeads +4.93 [+4.54, +5.33]. At 4B it did (+0.05).
  - The rise is aimed: lift and note share both rise.
- **Llama-3.1-8B-Instruct (λ 0.03), READ 02:14: not detected**, −0.229 [−0.306, −0.150], 94 / 171 of 265, both seeds below zero.
  - Both trained arms sit +2.0 / +2.3 above the untrained model.
  - MISTILL's heads read the note more, but not aimed.
- **DeepSeek-R1-Distill-Llama-8B (λ 0.01), READ 03:00: not detected**, −0.503 [−0.563, −0.447], 28 / 237 of 265, both seeds below zero.
  - The untrained model already sits at 12.57.
  - Training lowers its own heads' note share.
  - On the fixed untrained head set (`sup`), MISTILL is +0.24 above CoT-KD; a secondary that decides nothing.
- **Reading (item 8):** the attention result holds within the teacher's family at 8B and does not reach the two students outside it.
  - Qwen3-8B is described as the rule fixes: attention to the evidence rises without a rise in knock-in recovery.
  - Read-side only; D1's boundary stands.
  - The three are cited together.
  - Run log §10. Nothing is posted; no paper change.

Stages A–E are unchanged:

**Status 2026-11-04 00:05 EST (clocks fell back 2026-11-01 at 02:00 EDT; times before that are EDT); earlier states in the run log §10:**
OPENED by the author's go 2026-11-01 ("I will go with your recommendations. Lets start the campaign in the style of our previous
campaigns"). **The screen (A + B) is COMPLETE; the go for C / D is the author's** (reading: stamp `review simulation/
dt007_screen_reading_2026-11-01.md`).
- **Stage A, READ 01:29 EDT: no detected difference.** Every arm's reasoning quotes the gold evidence of its emitted gold codes at
  ≈ 0.45–0.62, the untrained 4B included. bf16 MISTILL − CoT-KD quoted: +0.021 [−0.079, +0.120] (`conf`), +0.020 [−0.039, +0.081]
  (`test250`).
- **Stage B, READ 02:10 EST: validity met, the primary NOT detected and in the opposite direction.**
  - The teacher's prose-time heads point at the gold windows 4.30× / 4.47× their length share.
  - bf16 MISTILL − CoT-KD gold-window lift on the supervised window heads: −0.219 [−0.286, −0.161] (`conf`), −0.229 [−0.284, −0.177]
    (`b1`). The same heads' note share is up (+0.027 / +0.028).
  - The no-window student attributes both effects to the window term.
  - Post-hoc (§4 item 12, descriptive): the absolute share on the gold windows is up (+0.0059 / +0.0066, every input), i.e. more
    reading of everything, not aimed reading.
- Per §5, C's gold half is expected null. D stays the primary.
- **Stage B2, READ 13:52 EST: POSITIVE** (§4b).
  - The teacher's validity is met: 4.62 [4.29, 4.95].
  - The own-heads window gold-window lift, bf16 MISTILL − CoT-KD: **+0.544 [+0.490, +0.599]**, higher on 220 of 228 documents.
  - The absolute share is +0.0188 (227 / 1). vs RandHeads: −0.045 on specificity, +0.0075 on the absolute share.
  - vs no-window: +0.108 / +0.0122. P2C: +0.318 vs CoT-KD, +0.398 vs RandHeads.
  - The supervised-pool reversal is a composition effect, verified per head: 41 of 43 heads are up in MISTILL. The supervised pool is
    74% one broad late head, L35H25, whose note reading the window term raised 1.8×.
- **Stage D1, READ 17:52 EST: DETECTED, NOT MEANINGFUL** (§6a, the author's thresholds).
  - Validity met: deleting the gold evidence weakens the teacher's chapter decision by +0.079 [+0.042, +0.114] of its margin beyond
    the control.
  - bf16 MISTILL − CoT-KD: +0.014 [+0.004, +0.026] (below +0.03; seed pairs +0.003 / +0.002 / −0.001).
  - The increment is shared with RandHeads (+0.002) and no-window (−0.002); the fp32 pair and P2C show nothing.
  - Distillation itself makes the decision evidence-dependent: untrained −0.002, CoT-KD 0.05–0.06, MISTILL 0.06–0.08, teacher
    0.079.
- **Reading:** B2's extra attention to the evidence becomes only a small, non-specific extra causal dependence. The next step is
  the author's.
- **Stage E (MDACE, in domain; pre-registered 18:56 EST, §7), READ 2026-11-02 05:31 EST: E-B2 POSITIVE, E-D1 NOT DETECTED.**
  - Inputs: 299 MIMIC-III discharge summaries in the training format, coder-annotated ICD-10-CM evidence; own heads = each
    student's in-domain ranking. Every input was read in every model.
  - E-B2: the teacher's validity is met (15.8× [14.7, 16.9]). The own-heads window gold-window lift, bf16 MISTILL − CoT-KD:
    **+2.04 [+1.88, +2.19]**, higher on 260 of 264 inputs (levels 10.4–10.6 vs 8.5; untrained 6.0). The absolute share is 0.027 vs
    0.017. B2's attribution recurs: specificity ≈ RandHeads (+0.05); coverage (+0.0041) and P2C (+0.30) are MISTILL's over
    RandHeads; vs no-window +1.00. B2's CodiEsp-ranked heads give +1.86.
  - E-D1: the teacher's validity is met (+0.085 [+0.022, +0.142]). bf16 MISTILL − CoT-KD: **+0.003 [−0.005, +0.010]**, not
    detected. Distillation again creates the dependence (untrained −0.003 → students ≈ 0.045 → teacher 0.085).
  - **Reading (§7 item 9):** B2's attention finding holds in domain, on coder-annotated evidence; D1's boundary holds in domain.
    Reading for the author: stamp `review simulation/dt007_screen_reading_2026-11-01.md` §7.
- **Paper integration MERGED 2026-11-03 (the author's OK):** stamp `main` 1ee18b2, tag `iclr2027-discussion-20261103b`; anonymized
  release 562167b (tag `iclr2027-revision`, from 6db8841); presubmit 24 PASS / 4 WARN / 0 FAIL, with a fresh pipeline rerun
  reproducing all 17,519 numbers. Left to the author: the paper upload.
  Staged on branch `discussion-revision-4` (cc4f352), per the author's decisions of 2026-11-03:
  - The main text emphasises the positive attention reads: new §4.6, plus sentences in the abstract, intro, contribution (3) and
    conclusion, with both RandHeads halves. One Limitations sentence states the deletion test.
  - Every DT-007 read, the nulls included, is in App. R (Tables 63–66), with R-D52–R-D57 and the claims rows.
  - Room in the full 10-page main text came from tightening, and Figure 2 moved to App. M beside its panel (c). Every cut is
    detailed in the appendix (the author's rule).
  - Numbers come from `scripts/paper_numbers_dt007.py` (7c27083, 3bb8ab9); no existing macro, table or figure datum changed.

## 1. The question, and what it has to account for

**The author's question (2026-11-01).** MISTILL shows no task benefit. Is its students' output more interpretable? Ask each
student to point to the evidence for every code it predicted, ask the CoT-KD students the same, and judge how correctly, and how
mechanistically interpretably, they point. Design the follow-up around what MISTILL installed.

**What MISTILL installed** (paper Sec. 4 and App. dist/char; the bucket rule is `src/mistill/buckets.py`):
- *Supervised.* At the teacher's decision positions (the chapter letter, P1, and the 8 trace tokens before it; the code's
  characters, P2 / P2C), the student's pooled head attention is matched to the teacher's by a KL over span buckets. There is one
  bucket per shortlist line, per 32-word window of the note and per trace sentence. A second term matches the mass on the code's
  own shortlist line times the pooled heads' direct share of the margin.
- *Where the target reads the note.* At the code token the teacher's emission heads put 0.07 of their attention on the note. In
  the P1 window the target is the teacher's prose-time set, whose distinctive reading is the note (0.25, against 0.08 for random
  heads). So the window is the only place the loss asked the student to read the note like the teacher, and it did so at 32-word
  resolution. Removing the window term left P1 recovery unchanged (ablation E). Where the term makes the student read in the
  note has never been measured: MIMIC carries no gold evidence.
- *Measured change.*
  - The code decision is concentrated in the student's own top heads: own-heads recovery, and its zero-shot transfer to CodiEsp
    (+0.063 / +0.069, DT-006 §6 / §6b).
  - M1 at P2C rises, and more attention goes to the code's already-written prefix.
  - In the bf16 Qwen pair, the sibling choice leans more on the earlier trace mention.
- *Not changed.* Evidence-flip behaviour, LAS, the P1-side readouts.

**What the campaign already tested** (none asked a student to cite evidence for its own prediction, and none judged a citation):

| test | result for the students |
|---|---|
| A1 evidence flip (paper App. evflip) | not detected, +0.019 [−0.023, +0.061] over 33 cases; students follow the flip in 0.08–0.11 of answers, the teacher in 0.45 |
| A1 causal half (decode-time evidence-key mask) | no selective effect in any checkpoint |
| A1-FC (DT-006 step 3) | ceiling: every arm 0.91–0.99, the untrained 4B included; +0.003 [−0.030, +0.035] |
| 8B Stage 1 | regime check failed (follow-flip 0.189 [0.110, 0.273] against ≥ 0.25) |
| DT-004 MuSiQue evidence-key gate | the teacher gate was inconclusive, so no student run was made |
| LAS (simulatability of the reasoning) | bf16 MISTILL − bf16 CoT-KD +0.009 [−0.007, +0.025] |
| near-miss trace edits | bf16 MISTILL more context-dependent (+0.29 nats, 147 / 150 notes), but reversed in fp32 at λ 0.1 (−0.22) and in SmolLM3 (−0.16 / −0.51) |
| the note's distinguishing words (teacher only) | do not move the contrastive margin once the reasoning is written (+0.055 [−0.003, +0.123]): the reasoning restates the evidence |
| CodiEsp evidence-follow (DT-006 §3, descriptive) | of emitted gold codes, the reasoning quotes the gold evidence for 0.61 (teacher) and 0.48 (untrained 4B); never run on trained students |

**What follows for the design.**
- Whether a citation agrees with the gold evidence depends on reading and copying, the part the loss barely supervised. The prior
  there is a null, as for A1 and LAS.
- The one installed note-reading target, the P1 window, is measurable against gold evidence on CodiEsp-X. That is Stage B.
- Whether a citation is faithful (the decision depended on what is cited) runs through the emission side, where the students
  changed. That is Stage D, the agreed primary.

## 2. Corpus, arms, batches

- **Corpus.** CodiEsp-D: public, with a gold evidence row in the X track for every (document, code) pair (`devX.tsv` / `testX.tsv`,
  4,477 / 4,777 lines). It is the setting where the MIMIC-trained students carry the mechanism gain with no task difference.
- **Arms.** The 16 Qwen3-4B arms of DT-006 §6 / §6b, all MIMIC-trained and locked:
  - bf16 MISTILL `Qwen3-4B__mech__s0–s2` and bf16 CoT-KD `Qwen3-4B__vanilla_bf16__s0–s2`: the primary pair;
  - RandHeads λ 0.3 `Qwen3-4B__mech_randheads_pool0_l0.3__s0–s2`;
  - fp32 MISTILL λ 0.01 `Qwen3-4B__mech_fp32_l0.01__s0–s2` and fp32 CoT-KD `Qwen3-4B__vanilla__s0–s2`;
  - the untrained `base-Qwen3-4B`;
  - the teacher Qwen3-14B as the reference.

  **Added for Stage B:** `Qwen3-4B__mech_nowindow_t1__s0`, MISTILL without the P1 window term. Its config differs from
  `Qwen3-4B__mech__s0` only by `window 0` (same data, 2 epochs, λ 0.1 / 0.1, bf16, both phases, HD heads). Its weights are
  Explorer-only, so they are pulled and sha256-verified first. **Not used:** the CodiEsp pilot students, which lowered the
  concentration (DT-006 §7). The SmolLM3 arms appear in Stage A as descriptive rows only.
- **Batches** (rendered in DT-006; no document truncated in any of them, `RENDER.json` truncated 0):
  - `conf`: 100 dev documents, the §6 task batch;
  - `b1`: 80 dev documents, the §6 knock-in batch;
  - `test250`: the 250 official test documents, the §6b task batch.

  Every arm already has its own generations on `conf` and `test250`; the teacher's traces exist on `b1` and `conf`.

## 3. Stage A — spontaneous evidence in the existing generations (CPU; pre-registered 2026-11-01, before any output)

- **Inputs.** Each arm's packed generations `DT-006/codiesp/transfer/<arm>/GEN-{conf,test250}/examples/<ex>/{record.json,
  trace.txt}` (the frozen Stage B decoding). For the teacher: `DT-005/codiesp/TR-conf` (conf) and
  `DT-006/codiesp/transfer/teacher/GEN-test250`. The SmolLM3 arms enter on `conf` only, descriptively and unpaired.
- **Units.** Inputs with a valid answer, as the frozen rule counts them.
  - (a) *Evidence-follow*, DT-006 §3's frozen rule, its functions imported unchanged from `scripts/dt005/codiesp/evidence_follow.py`.
    Per (input, gold D code emitted in the final answer, with an X row): quoted / paraphrased / neither. The two controls are kept
    as frozen: the unemitted gold codes, and the emitted non-gold codes against a random other document's evidence of the same
    code, drawn by `Random(0)` in the frozen loop order.
  - (b) *Traceability.* Per (input, emitted code): `named` if the code occurs in the reasoning (the trace before `</think>`),
    matched by the adapter's `CODE_RE` over the uppercased reasoning.
- **Per-input values.** `q` = quoted / n and `qp` = (quoted + paraphrased) / n, both over the input's emitted gold codes;
  `t` = named / emitted.
- **Statistics.**
  - Per arm: pooled rates with the frozen reader's input-clustered bootstrap (`boot_rate`, 10,000 draws, seed 0).
  - Contrasts: the §6 seed-paired groups, using `codiesp_transfer_read.mean_contrast` (per input the seed-averaged difference on the
    common support, mean with the input bootstrap, median, sign test, Wilcoxon). The groups are bf16 MISTILL − bf16 CoT-KD (the
    screen's lead contrast), MISTILL − RandHeads λ 0.3, and fp32 MISTILL λ 0.01 − fp32 CoT-KD.
  - `conf` and `test250` are reported side by side, never pooled. Detected = interval above 0. Stage A is descriptive and carries
    no threshold.
  - **Room:** a measure on which the bf16 MISTILL and bf16 CoT-KD group rates both lie at ≥ 0.95, or both at ≤ 0.05, is declared
    no-room on that batch.
- **Self-check (playbook rule 59).** The frozen reader itself runs on every arm × batch, writing `A/<arm>/EVFOLLOW_<batch>.json`.
  The per-unit script's pooled counts must equal its counts exactly, or the read refuses.
- **Outputs.**
  - `$A/DT-007/A/<arm>/units_<batch>.jsonl`: example id, code, gold flag, class, named flag. Codes and flags only, no text.
  - `$A/DT-007/A/<arm>/EVFOLLOW_<batch>.json`.
  - The read: `$A/DT-007/A_RESULT_<batch>.{json,md}`, never overwritten.
  - Scripts: `scripts/dt007/a_units.py`, `a_read.py`, `a_run.sbatch` (the cpu partition).

## 4. Stage B — do the supervised heads point at the gold evidence? (GPU, inference only; pre-registered 2026-11-01, before any output)

1. **Inputs.** Teacher-forced, so every arm sees identical sequences.
   - `conf` (the primary) with the teacher's traces `DT-005/codiesp/TR-conf`; `b1` (the replication) with `DT-005/codiesp/TR-b1`.
   - The codiesp adapter's extractor `task.extract_events`, with char events and YaRN 2.0 for the Qwen arms and for the teacher
     (the §6 convention).
   - Gold evidence = the DIAGNOSTICO rows of `devX.tsv` with valid offset spans (`evidence_follow.evidence_index`'s parsing),
     mapped into the prompt through the adapter's document span.
   - The mapping is checked span by span: the prompt's characters at the mapped offsets must equal the raw document's. Mismatches
     are counted, and a batch with any mismatch is refused.
2. **Events and query positions.** Events of site `trace` whose code is a gold code of the document with ≥ 1 mapped X span
   ("evidenced events").
   - P1: the window positions `mech.window_positions(q, 8, n_prompt)` (the loss's own rule, the 8 trace positions before the
     chapter letter) and the event position q.
   - P2C: q.
   - P2: q, for a seeded subset of ≤ 20 per input (seed: the input id's last 4 bytes + 1, the read side's convention).
3. **Pools.** Each pool is applied as the loss applies it: Σ_h w_h α_h, with the weights summing to 1.
   - `sup`: the MIMIC MISTILL students' supervised pool, rebuilt by `train_student.student_pools` from
     `HD-S-Qwen3-4B/head_sets_contrast.json` (k 40, τ 1.0, heads hd; LOCUS = the P1 pool, the trainer's own fallback when no
     student locus sets exist). It is read in every Qwen arm, so the heads and weights are identical across arms: the matched
     comparison. Window → LOCUS; P1 event → P1; P2C → P2C; P2 → P2.
   - `trained`: the pool the arm was actually trained on, rebuilt from its `config.json` (RandHeads: heads random, pool_seed 0).
     MISTILL's equals `sup`; CoT-KD and the base have none. Descriptive.
   - `own`: the arm's own CodiEsp ranking (`DT-006/codiesp/transfer/<arm>/HD-rank-b0/head_sets_contrast_trace.json`,
     `mech.head_pool` at k 40, τ 1.0; the window uses its P1 pool). Secondary.
   - `random`: 40 heads uniform over the model's heads (`numpy.random.default_rng(0)`, one draw per model family), uniform
     weights. The floor.
   - teacher: the targets' own pools from `DT-001/targets_mech_dtk/mech_config.json` (P1, P2, P2C, and locus = the prose-time
     set). These are exactly what the students were matched to.
4. **Key categories.**
   - Inside the case text: `gold` (tokens overlapping any X span of the event's code); `gold_win` (tokens of the adapter's note
     buckets, i.e. the loss's 32-word windows, that overlap any of those spans; it contains `gold`); `other_gold` (tokens
     overlapping X spans of the document's other gold codes but not this code's); the rest of the case text.
   - Outside it: the code's own candidate line, the other candidate lines, the instruction, template and sink, and the trace
     before q.
5. **Quantities.** For a pool at an event (in the window, masses are summed over its positions):
   - the note share s_note = m(case text) / m(all);
   - the within-note share s_x = m(x) / m(case text) and the token share t_x = n(x) / n(case text);
   - the lift L_x = s_x / t_x (1 = attention in proportion to length), for x ∈ {gold_win, gold, other_gold}.

   Per input: the mean over its evidenced events of each kind. An input with no evidenced P1 event, or with zero note mass, is not
   evaluable for that quantity (counted).
6. **Primary.** bf16 MISTILL − bf16 CoT-KD on the `sup` pool, in the P1 window, for L_gold_win on `conf`. The §6 statistic
   (`mean_contrast`): per input the seed-averaged difference on the common support of the three seed pairs, mean with the input
   bootstrap, median, sign test. **Detected = interval above 0.**
7. **Validity, checked before the primary is read.**
   - (i) The mapping check (item 1) passes.
   - (ii) The teacher's locus pool in the P1 window points at the gold evidence: its L_gold_win on `conf` has an input-bootstrap
     interval above 1.

   If (ii) fails, the teacher's note-reading heads do not single out the gold evidence on CodiEsp, so no student difference can be
   read as installed evidence pointing. The primary is then reported descriptively, labelled "no target".
8. **Secondaries** (reported beside the primary; they decide nothing).
   - MISTILL − RandHeads (the `sup` pool).
   - MISTILL s0 − no-window s0 (same seed, `sup` pool), which attributes a P1-window difference to the window term; also the
     three-seed MISTILL mean − no-window.
   - The fp32 pair; the P1 event position; L_gold (token resolution); the specificity L_gold − L_other_gold.
   - P2C and P2 events; the `own`, `trained` and `random` pools; s_note.
   - The untrained 4B and the teacher as references.
   - `b1` beside `conf`, never pooled.
9. **Lock.** Before the first output: `$A/DT-007/B/LOCK.json`, the sha256 of the Stage B scripts, every imported repo module on
   their path, the head-set and pool files, the batch manifests and the teacher traces' pack files. The reader refuses on any
   mismatch. A change means a new file and a re-lock, recorded here first (playbook rule 74).
10. **Outputs.**
    - `$A/DT-007/B/<arm>/<batch>/<ex>.json`: per event, the kind, code, q, window size, and masses and token counts per category
      per pool. Numbers and code strings only.
    - `<batch>/DONE`.
    - The read: `$A/DT-007/B_RESULT_<batch>.{json,md}`.
    - Scripts: `scripts/dt007/evidence_heads.py`, `evidence_heads.sbatch` (one GPU, AICR rtx-devel / rtx-batch),
      `evidence_heads_read.py`, `lock.py`.
11. **Cost.** One teacher-forced forward per (arm, document), with attention rows for at most ~200 heads at at most ~150
    positions. About 3–5 GPU-h for 18 models × 180 documents, measured on the smoke before the full run. Plus the ≈ 8 GB pull of
    the no-window checkpoint.
12. **Post-hoc read (added 2026-11-01 02:20 EST, AFTER reading `B_RESULT_{conf,b1}`; descriptive, decides nothing).** The primary's
    within-note lift fell while the note share rose, so the absolute share is read as a decomposition:
    - a_gwin = m(gwin) / m(all) and a_gold = m(gold) / m(all), the fraction of the pooled attention landing on the gold windows /
      spans;
    - per input the mean over its window events (and P2C events);
    - the same contrasts (`mean_contrast`) for the `sup` and `own` pools;
    - plus the per-arm levels of the key cells, copied from `B_RESULT_*` (no recomputation).

    Script `scripts/dt007/evidence_heads_posthoc.py` → `$A/DT-007/B_POSTHOC_<batch>.{json,md}`.

## 4b. Stage B2 — the confirmatory own-heads read (the author's go 2026-11-01 ≈ 12:50 EST, after the screen; pre-registered 12:55 EST before any B2 output)

**Why.** The paper measures the installed mechanism on the student's OWN re-selected heads. In Stage B the pre-registered secondary on
the arms' own heads (the `own` pool, each arm's CodiEsp ranking on b0) was positive against CoT-KD on both batches, while the
supervised-pool primary was negative:
- own heads: window gold-window lift, bf16 MISTILL − CoT-KD +0.519 [+0.431, +0.619] (`conf`), +0.525 [+0.444, +0.611] (`b1`);
- supervised pool: −0.219 / −0.229.

The two sets share 30–36 of their 40 heads (≥ 0.93 of the supervised pool's weight, `diag_dt007overlap`). They differ in weighting:
the supervised pool uses the untrained student's MIMIC importance, fixed and identical in every arm; `own` uses each trained arm's
CodiEsp importance. The author's question (2026-11-01): the mechanism is installed on the student's own heads, so analyse them. B2
reads the own-heads result on fresh documents, with it as the PRIMARY.

1. **Inputs.**
   - `test250`: the 250 official test documents, never used for a mechanism read.
   - Teacher-forced on the teacher's own test250 generations (`DT-006/codiesp/transfer/teacher/GEN-test250`, the frozen decoding).
   - Gold = the DIAGNOSTICO spans of `testX.tsv`, with Stage B's mapping check.
   - The same 18 models as Stage B.
2. **Own heads.** For each arm, its CodiEsp ranking on b0, the §6 protocol already run in DT-006
   (`DT-006/codiesp/transfer/<arm>/HD-rank-b0/head_sets_contrast_trace.json`; b0 is disjoint from test250). The no-window student
   has none, so the same protocol is run for it first: `scripts/dt007/rank_own.sbatch`, the transfer launcher's ranking commands and
   flags verbatim (attribute_heads on b0 teacher-forced on TR-b0, the NULL view, the trace-site contrast), writing
   `$A/DT-007/B2/own_rank/<arm>/HD-rank-b0/head_sets_contrast_trace.json`.
3. **The pass.** `scripts/dt007/evidence_heads.py` UNCHANGED (the locked Stage B instrument), launched by
   `scripts/dt007/evidence_heads_b2.sbatch`. That is a copy of the B launcher with `--split test`, the test250 teacher traces, the
   no-window own sets, its own output root `$A/DT-007/B2/` and its own lock.
4. **PRIMARY.** bf16 MISTILL − bf16 CoT-KD on the `own` pool, in the window (the 8 trace positions before each chapter letter; the own
   P1 pool, as in B), for L_gwin on test250. The statistic is §6's (`mean_contrast`: per input the seed-averaged difference on the
   common support of the three seed pairs; mean with the 10,000-draw input bootstrap, seed 0; median; sign test).
   **Detected = interval above 0. POSITIVE (the author's condition for running the gold-evidence deletion test, on own heads) = the
   primary detected.**
5. **Validity, reported first (as B).** The teacher's locus pool in the window, L_gwin with its interval above 1. If it fails, the
   primary is labelled "no target" and is NOT positive.
6. **Secondaries** (reported beside the primary; they decide nothing):
   - the absolute share a_gwin = m(gwin) / m(all) on own heads (pre-registered here; post-hoc in B);
   - MISTILL − RandHeads (lift and absolute) — the attribution to the ranked heads;
   - the fp32 pair;
   - MISTILL s0 − no-window s0 on own heads — the attribution to the window term;
   - the `sup` cells of B (window L_gwin, s_note);
   - the own P1 event and P2C roles.
7. **Per-head (descriptive).** `scripts/dt007/evidence_heads_perhead.py` stores per-head masses (doc, gwin, gold, other) at the window,
   P1 and P2C positions for every head of the `sup` ∪ `own` ∪ `random` pools → `$A/DT-007/B2ph/<arm>/test250/<ex>.npz`.
   `scripts/dt007/perhead_read.py` reports, per head, the seed-averaged MISTILL − CoT-KD window lift on the heads in both arms' own
   sets, its sign count, and the own-weighted against the sup-weighted averages: which heads moved, and why the two weightings
   disagree.
8. **Reader, guard, lock.**
   - Reader: `scripts/dt007/evidence_heads_b2_read.py` (imports `evidence_heads_read`'s functions) →
     `$A/DT-007/B2_RESULT_test250.{json,md}`.
   - Guard: `scripts/dt007/read_b2.sbatch`, which refuses unless all 18 models have DONE.
   - Lock: `$A/DT-007/B2/LOCK.json`, written by `scripts/dt007/lock_b2.sbatch` after the no-window ranking (its head-set file is a
     locked input) and before any B2 output.
   - No result file is ever overwritten.
9. **Cost.** ≈ 0.5 GPU-h for the ranking, ≈ 2 GPU-h for the pooled pass and ≈ 2 GPU-h for the per-head pass; AICR RTX PRO 6000
   (rtx-batch / rtx-devel), inference only.

**Conditional next step, fixed now.** If B2 is POSITIVE, the gold-evidence deletion test runs, also on own heads. In the case report,
replace each gold span with token-matched filler (crop and re-feed, as `scripts/evidence_edit.py`), against matched control
deletions, and read the change in the code's own decision margin at P1 and P2C, plus the share of that change mediated by the arm's
own heads. Its rules and the author's thresholds are pre-registered here before any of its output. If B2 is not positive, the author
decides the next step.

## 5. The screen's reading (fixed now; the go for C and D is the author's)

- **B validity fails ("no target").** The plain citation-versus-gold question (C) has no installed counterpart. D keeps its
  emission-side reason.
- **B primary detected** (with vs RandHeads and vs no-window beside it). The supervised heads point at the gold evidence more in
  MISTILL. C's gold agreement then has a mechanistic reason, and D's note-side edit becomes informative.
- **B not detected, validity met.** MISTILL's installed attention does not single out the evidence, so C's gold half is expected
  null. D stays the primary, as agreed.
- **A** is descriptive. A detected difference in the spontaneous quoting rate would be the first behavioural sign; a no-room
  measure is uninformative for C.

## 6. Stages C and D — the follow-up and its verification (outline fixed by the author 2026-11-01; rules locked here before any output)

**The author's choices.**
- D (citation faithfulness) is the primary; C (gold correctness of the citation) is reported beside it.
- The screen (A + B) comes first.
- The follow-up sees the first turn's reasoning. Qwen3's chat template drops it in a new user turn (`last_query_index`, checked
  in the students' template), so the history is rendered by hand.
- Development is on `conf`; confirmation is on `test250`, after the lock.

**The design.**
- **C (behaviour).** For each predicted code, the follow-up "quote the passage of the case report that supports X". For codes the
  reasoning chose over a sibling named earlier (P2C, the decision MISTILL supervised): "quote what decides X over Y". Scored on
  the cluster by fixed string rules:
  - can the answer be parsed;
  - is the quote verbatim in the case text, after the frozen normalisation (not in the shortlist);
  - for correct codes, does it overlap the gold X span;
  - does it match what the model's own reasoning cited.
- **D (faithfulness).**
  - Teacher-forced on the arm's own first-turn trace: replace the cited words where the reasoning restates them with token-matched
    filler (the crop-and-refeed procedure of `scripts/evidence_edit.py`), and separately in the case text. Read the change in that
    code's own emission margin against a matched control edit.
  - The case-text edit is expected near zero for every arm (the teacher result in §1), so the trace-side edit is the informative
    one.
  - Optional end-to-end variant: delete the cited span, regenerate, and check whether the code survives against a control
    deletion.
- **Contrasts, gates and attribution** (as §6 of DT-006).
  - Contrasts: bf16 MISTILL − bf16 CoT-KD (primary, three seed pairs, document bootstrap); MISTILL − RandHeads; the fp32 pair as
    the built-in check (it has no k = 40 mechanism gain, so a gain there would not be the installed mechanism).
  - Teacher gate and room rule before any student read.
  - The benefit is attributed to the installed mechanism only if the behaviour, the RandHeads contrast and Stage B all detect.
- **To be locked here before any C / D output:**
  - the follow-up text, the decoding and the parse rule;
  - the grounding and gold-agreement rules;
  - D's edit and control procedure and the margin normalisation;
  - the author's thresholds;
  - whether the end-to-end variant runs.

## 6a. Stage D1 — the gold-evidence deletion test, on own heads (the author's go 2026-11-01 ≈ 14:15 EST after B2 POSITIVE; pre-registered 14:27 EST before any D1 code or output)

**Question.** B2 shows MISTILL students' own chapter-decision heads attend to the gold evidence more. Does the decision itself depend on
that evidence more? Delete the evidence from the case report and measure how much the code's decision weakens, against a deletion of
the same size elsewhere; then ask how much of that effect runs through the student's own heads.

1. **Inputs.** As B2: `test250`, teacher-forced on the teacher's own test250 generations; testX gold spans with B2's mapping check; the
   18 models; own heads exactly as B2 (each arm's b0 ranking; the no-window student's from `DT-007/B2/own_rank`).
2. **Events.** The trace-site P1 (chapter letter; PRIMARY) and P2C (contrastive; secondary) events of every evidenced gold code (a gold
   code with ≥ 1 mapped X span), grouped by code.
3. **Edits** in the case report, per evidenced code c, with `scripts/evidence_edit.py`'s `filler_edit`: each span becomes `-` fillers of
   its own token count, and an edit that retokenises anything else is refused and counted.
   - `evidence`: every gold span of c.
   - `control`: for each evidence span of k tokens, a contiguous run of k case-report tokens that overlaps NO gold span of the document
     (any code) nor another control run. Seeded per (document, code); `no_control` when none fits.
4. **Margins.** The paper's instrument: `Scorer.margin`, target logit − logsumexp(competitors). Crop and re-feed from the earliest
   edited token through the code's last event, against the cached clean prefill; the identity re-feed is the reference.
   - Per event and variant v: d_v = (m_ident − m_v) / max(|m_ident|, 1 nat).
   - **Δ = d_evidence − d_control**, the evidence-specific normalised margin drop.
5. **On own heads (mediation).** The same three re-feeds with the arm's own P1 heads mean-ablated (`HeadTap`; means from the clean
   prefill), at the window positions and the event position of every P1 event. Those are the heads and positions where B2 measured the
   evidence attention: the students' own P1 top-40; the teacher's prose-time set. This gives Δ_abl, and **mediated = Δ − Δ_abl**, the
   part of the evidence-specific effect that the own heads carry.
6. **PRIMARY.** bf16 MISTILL − bf16 CoT-KD in Δ at P1, per document the mean over its P1 events, with the §6 statistic
   (`mean_contrast`).
   - **Detected** = interval above 0.
   - **Meaningful (the author's thresholds, approved 2026-11-01 ≈ 14:15 EST):** the point ≥ +0.03 AND every seed pair's per-document
     median difference > 0. Stored in `PLAN/locks/DT-007-D1-THRESHOLDS.json` = `$A/DT-007/D1/THRESHOLDS.json` before any output.
7. **Validity, read first.** The teacher's Δ at P1 with its input-bootstrap interval above 0. If it fails, the deletion does not move
   even the teacher's decision beyond the control: "no target", and the primary is reported descriptively.
8. **Secondaries** (decide nothing):
   - Δ at P2C; d_evidence alone; the mediated part (MISTILL − CoT-KD);
   - MISTILL − RandHeads; the fp32 pair; MISTILL s0 − no-window s0;
   - the untrained model; the teacher's levels.
9. **Outputs.**
   - Per input: `$A/DT-007/D1/<arm>/test250/<ex>.json` (per event: kind, code, q, the margins per variant, clean and ablated, token
     counts, status; numbers and codes only) and DONE.
   - The read: `$A/DT-007/D1_RESULT_test250.{json,md}`.
   - Scripts: `scripts/dt007/evidence_delete.py`, `evidence_delete.sbatch`, `evidence_delete_read.py`, `read_d1.sbatch`, `lock_d1.sbatch`.
   - The lock `$A/DT-007/D1/LOCK.json` (code + inputs + the thresholds file) before any output. Smoke first into `D1_smoke` (never
     read).
10. **Cost.** One clean prefill per (model, document), then six re-feeds per evidenced code (identity, evidence, control, each clean and
    with own heads ablated), each over the case-report tail and the trace up to the code's last event. Measured on the smoke; the
    estimate is ≈ 10–15 GPU-h on AICR RTX, inference only, spread over parallel rtx-batch jobs.

**Amendment D1-1, 2026-11-01 14:42 EST, before any real D1 output (the lock not yet written).** The smoke (1622614: MISTILL s0 + the
teacher on 2 test documents, `D1_smoke`, never read) refused many edits as retokenised: 6 of 12 events on one document, 7 of 7 on the
other. CodiEsp-X spans are character offsets that often start or end inside a word or on punctuation, so a filler over the bare span
changes the neighbouring tokenisation; the control token runs had the same problem at their leading spaces.

The edit unit therefore becomes the WORD, W3.2's convention for `scripts/evidence_edit.py`.
- `evidence` = every case-report word (`\w+`, Unicode) overlapping a gold span of c.
- `control` = for each evidence word with k tokens, a distinct case-report word overlapping NO gold span of the document, with the same
  token count k (else the nearest). The token-count difference is recorded. Seeded per (document, code).
- Each word becomes `-` fillers of its own token count (`filler_edit`, unchanged, refusing any retokenisation).

The refusal check is tokenizer-only, so the event population is identical for every Qwen arm and the teacher. Everything else in §6a
is unchanged. Disclosed: the smoke's diagnostic also printed a few Δ values (2 documents, no contrast arm). The amendment is motivated
by the refusals only. The smoke reruns before the lock.

**Amendment D1-2, 2026-11-01 14:50 EST, before any real D1 output (the lock not yet written); supersedes D1-1's edit unit.** The re-run
smoke (1622710, 4 documents) still refused 28 of 35 events as retokenised, including 7 of 7 on one document.
- Cause: punctuation. CodiEsp text carries commas, brackets and decimals against words, and a text-level `-` filler merges with them,
  so the length or the neighbouring tokens change. MIMIC notes, where W3.2's text-level filler worked, carry no punctuation.
- The edit is therefore made at the TOKEN level: every token overlapping a gold span of c is replaced by the filler token (` -`, the
  same filler content as `filler_edit`). Nothing is re-tokenised, so nothing can be refused, and the sequence length is unchanged by
  construction.
- `control`: for each evidence span's contiguous run of k tokens, a contiguous run of k case-report tokens overlapping NO gold span of
  the document nor another control run (seeded per (document, code); `no_control` when none fits). This is the token-count-matched
  control first written in §6a item 3.
- The offsets come from the templated prompt tokenised exactly as the sequence is built (asserted equal, as in Stage B).

Everything else in §6a is unchanged: the margins, normalisation, mediation, primary, thresholds and validity. Disclosed: the re-run's
diagnostic printed Δ for a few events (4 documents, no contrast arm); the amendment is motivated by the refusals only. The smoke reruns
before the lock.

## 7. Stage E — in-domain gold evidence on MDACE (the author's go 2026-11-01 after the D1 read, "okay lets do MDACE"; pre-registered 18:56 EST before any Stage E output)

**Question.** Do B2 (own-heads attention to the gold evidence) and D1 (the decision's dependence on it) hold in the students' own
domain: English MIMIC discharge summaries in the training format, with evidence annotated by professional coders?

1. **Data** (design facts only, counted before this pre-registration from the public annotations and the notes; no model was run).
   - MDACE (Cheng et al., ACL 2023; `solventum-oss/MDACE` at bf438d0, MIT; the paper's `3mcloud/MDACE` link is gone): Inpatient
     ICD-10 v1.0, 302 charts, 3,662 ICD-10-CM evidence spans, 3,242 of them in discharge summaries. Offsets index NOTEEVENTS.TEXT.
   - Notes: the author's MIMIC-III `NOTEEVENTS.csv` (sha256 b4cbf541…). `scripts/dt007/mdace_extract.py` reads it as MDACE's
     `inject-note-text.py` does and keeps the 1,074 MDACE note ids → `notes.jsonl` (sha256 7d20474f…). All 1,074 found; HADM_ID,
     category and description equal on every note; every span in range; 0.928 of the spans sit on word boundaries at shift 0 against
     ≤ 0.002 at ±1 / ±2.
   - Storage: the extract lives only on the author's machine and AICR `$D/data/mimic3/` (chmod go-rwx). The session sees counts.
2. **The input, in the students' format** (`scripts/dt007/mdace_build.py`, CPU).
   - The chart's discharge-summary Report. One chart has two; it takes the one with more ICD-10-CM spans. Addenda and the other note
     types are not inputs.
   - PHI placeholders `[** … **]` become `___` (MIMIC-IV-Note's form, the only one the students saw). Then `strip_dx`, byte-identical
     to training: the text is cut at the first "discharge diagnosis" (the `nodx` arm). MDACE offsets are mapped through both; a span
     is kept only if it ends inside the cut text.
   - Gold = the ICD-10-CM codes with ≥ 1 kept span that are in the students' 5,651-code inventory (it has no 3-character codes, so
     e.g. I10 is out). `gold_chart` (every in-inventory ICD-10-CM code of the chart) is recorded for the descriptive F1.
   - The shortlist: `scripts/build_mimic_shortlist_set.py` unchanged, with the corpus's construction (RT-003 retriever, linear+dense,
     K 1000, category completion of the top 200, seed 0). The prompt is the training prompt, byte for byte in format.
   - The data card (the local build): **299 of 302 charts eligible**, 2,177 gold codes (median 7 per input, 1–24). Of the 3,223
     ICD-10-CM spans in the Reports, 2,311 are kept, 598 fall after the cut, 314 are out of the inventory. Notes have a median of
     1,360 words (p10 771, p90 2,326, max 4,588); 241 of 299 are in the training range (800–2,500). No length filter.
   - Example ids `md_<hadm_id>`. All 299 are used; MDACE's own split is recorded and not used (nothing trains).
3. **Teacher traces.** Qwen3-14B through `scripts/vllm_generate.py` at TR-008's decoding (T 0.6, top-p 0.95, top-k 20, per-example
   seed, 16,384 new tokens, thinking) with YaRN ×2 (the EF-conf and DT-006 precedent; every read is teacher-forced, so the sampler
   enters no measurement). Packed by `scripts/dt002/tr009_pack.py` (TR-008's validity fields) → `$A/DT-007/E/teacher/GEN-mdace/
   examples/<ex>/trace.txt`. Every packed trace is used, as in B2 / D1. The teacher's micro-F1 is reported descriptively.
4. **Models.** The 18 of B2 / D1.
5. **Own heads, in domain.**
   - PRIMARY pool `own`: each arm's own MIMIC ranking, `HD-S-Qwen3-4B__<arm>/head_sets_contrast.json` (the paper's student-side
     head sets, ranked on the 100 TR-007 validation traces, disjoint from MDACE). The untrained model's is `HD-S-Qwen3-4B`. The
     teacher keeps its prose-time pools (`mech_config.json`).
   - Secondary pool `own_cx`: B2's CodiEsp-ranked own heads.
6. **E-B2, the attention read** (`scripts/dt007/mdace_evidence_heads.py`). Stage B's instrument with `evidence_heads.py`'s helpers
   imported unchanged, on the ICD task adapter. These differences only:
   - task `icd` (the training prompt, buckets and extractor);
   - the site tag after `</think>`, exactly as the CodiEsp adapter sets it;
   - the document region is the note between `DISCHARGE SUMMARY` and the instruction;
   - gold spans come from `evidence.json`;
   - the two own pools above.

   The mapping check is Stage B's.
   - **PRIMARY:** B2's. bf16 MISTILL − bf16 CoT-KD, `own`, window, L_gwin, `mean_contrast`. Detected = interval above 0;
     **POSITIVE** = detected with validity met.
   - **VALIDITY:** B2's. The teacher's locus pool, window, L_gwin, interval above 1.
   - **Secondaries:** B2's list, plus `own_cx` window L_gwin (MISTILL − CoT-KD).
7. **E-D1, the deletion read** (`scripts/dt007/mdace_evidence_delete.py`). D1's instrument on the same adapter: Amendment D1-2's
   token-level filler, the matched control runs, the margins, and the mediation by the own P1 heads (here the in-domain ones).
   - **PRIMARY:** D1's. bf16 MISTILL − bf16 CoT-KD, Δ at P1. Detected = interval above 0. **Meaningful** = the author's D1
     thresholds, the same file (`PLAN/locks/DT-007-D1-THRESHOLDS.json`, copied to `$A/DT-007/E/D1/THRESHOLDS.json`): the point
     ≥ +0.03 and every seed pair's median > 0.
   - **VALIDITY:** D1's. The teacher's Δ at P1, interval above 0.
   - **Secondaries:** D1's list.
8. **The read, guard, lock.**
   - `scripts/dt007/mdace_read.py` imports the frozen readers' functions and copies their decision lines; a test asserts identical
     numbers to the frozen readers on synthetic trees. Its outputs are MDACE-labelled: `$A/DT-007/E/E_RESULT_mdace.{json,md}`.
   - `scripts/dt007/read_e.sbatch` refuses until all 18 models have DONE in both passes.
   - `$A/DT-007/E/LOCK.json` (the code and every input: the set files, `evidence.json`, the teacher pack, the own-head files,
     configs, the thresholds) is written before any E-B2 / E-D1 output. A smoke first, into `E_smoke` (never read).
   - Both passes take `--shard i/n` (every n-th input in manifest order, so one arm can run on several GPUs). It changes which job
     measures an input, nothing else.
   - Scripts: `mdace_extract.py`, `mdace_build.py`, `mdace_io.py`, `mdace_prep.sbatch` (build + shortlist), `mdace_gen.sbatch`
     (teacher traces), `mdace_evidence_heads.py`, `mdace_evidence_delete.py`, `mdace_e.sbatch`, `mdace_read.py`, `read_e.sbatch`,
     `lock_e.sbatch`; `tests/test_dt007_e.py`.
9. **Reading, fixed now.**
   - E-B2 POSITIVE: B2's attention finding holds in domain, on coder-annotated evidence. Not positive: B2 is a CodiEsp result, and
     any paper sentence says so.
   - E-D1 meaningful: in domain, MISTILL's decisions depend on the evidence more than CoT-KD's. Otherwise D1's boundary holds in
     domain.
   - Contamination, disclosed: MIMIC-III and MIMIC-IV overlap in 2008–2012 with no public crosswalk, so an MDACE admission could
     also be one of the 500 training notes (expected well under one chart). It bears on no contrast.
10. **Cost.** Teacher traces ≈ 2–4 GPU-h (vLLM, rtx). E-B2 + E-D1 measured on the smoke; the estimate is 20–40 GPU-h over the 18
    models (prompts ≈ 30k tokens). AICR RTX PRO 6000, inference only, no training.

## 7b. Stage F — the evidence-attention read at 7–8B (the author's go 2026-11-11 ≈ 00:05 EST; pre-registered 2026-11-11 00:16 EST, before the Stage F pass ran on any model)

**Why.** DT-006 Stages 1b / 1c measured one thing at 7–8B, the own-heads knock-in recovery: reversed at Qwen3-8B, present at one of
two seeds at Llama-3.1-8B, DeepSeek pending. The benefit the paper claims for MISTILL is Sec. 4.6's pair: the task holds, and the
student's own chapter-decision heads attend to the coder's evidence more than a CoT-KD student's (E-B2, §7: +2.04 [+1.88, +2.19] on
MDACE, 260 / 264). That read has never been run at 8B. The author's rule (2026-11-11): the 8B results are not posted as bare
negatives; the claimed benefit is measured where the students are. Stage F measures it with Stage E's instrument, for all three
8B students, whatever it shows.

1. **Students and arms** (fixed in `scripts/dt007/stage_f_arms.sh`): every arm of the three students that has an own-heads ranking,
   with no choice among them.
   - Qwen3-8B (Stage 1b; λ* 0.1 by Stage 1b-λ): untrained, CoT-KD s0 / s1, MISTILL(0.1) s0 / s1, RandHeads s0 / s1.
   - Llama-3.1-8B-Instruct (Stage 1c C1; λ* 0.03): untrained, CoT-KD s0 / s1, MISTILL(0.03) s0 / s1.
   - DeepSeek-R1-Distill-Llama-8B (Stage 1c C3; λ* 0.01): untrained, CoT-KD s0 / s1, MISTILL(0.01) s0 / s1. Its MISTILL head
     rankings are still running (Stage 1c chains 1744684–707); its lock and passes wait for them.
   - Falcon3-7B has no trained arm (it did not pass Stage 1c's gate) and is not read.
2. **Data, traces, validity: Stage E's, unchanged.** The MDACE set `$D/data/mimic3/mdace/k` (299 inputs) and the teacher's packed
   traces `$A/DT-007/E/teacher/GEN-mdace`; every pass is teacher-forced on them. Validity is Stage E's (the teacher's locus pool,
   window, L_gwin, interval above 1; read there as 15.77 [14.73, 16.88] on 264 inputs), recomputed by the Stage F reader from Stage
   E's stored teacher pass.
3. **Own heads.** Each arm's in-domain MIMIC ranking, the head sets of its own-heads chain (`HD-S-<arm>/head_sets_contrast.json`;
   the untrained model's `HD-S-<student>`), as Stage E's primary pool. These arms have no CodiEsp ranking, so there is no `own_cx`
   pool. `sup` is built from the untrained student's sets, as in E.
4. **The pass.** `scripts/dt007/mdace_evidence_heads_x.py`: Stage E's `run` with two differences, each the student's own setting
   everywhere else in its chain.
   - The event mode is passed to the inventory: `char` for Qwen3-8B, `token` for the two Llama-tokenizer students (Stage 1b's and
     Stage 1c's own-heads chains).
   - The prompt is located without its trailing whitespace when the chat template trims it (Llama-3.1; the rule of Stage 1c's lock
     amendment 4).
   - YaRN is the student's (2.0 / 1.0 / 1.0).
   - `tests/test_dt007_f.py` derives the pass from the locked source by exactly these substitutions. Stage E's files are not edited.
5. **Regression and smoke, before any Stage F output.**
   - The Stage F pass on `base-Qwen3-4B` (char events, a template that keeps the prompt), into `$A/DT-007/F_regress`, must reproduce
     Stage E's stored output for that arm: `scripts/dt007/f_regress.py`, structure equal on every compared input and pooled masses
     within 1e-5.
   - A smoke of one Llama arm and one Qwen3-8B arm goes to `$A/DT-007/F_smoke` (a few inputs; never read as a result).
   - If the regression fails, nothing of Stage F runs until the cause is found and recorded here.
6. **PRIMARY, per student.** B2's and E-B2's: MISTILL(λ*) − CoT-KD, pool `own`, role `window`, L_gwin, `mean_contrast` over the
   student's two seed pairs (per input the seed-averaged difference on the common support; 10,000-draw input bootstrap, seed 0).
   **Detected = interval above 0. POSITIVE = detected with validity met.**
7. **Secondaries** (reported beside it; they decide nothing):
   - each seed pair on its own (Stage 1c found Llama's knock-in gain at one seed only);
   - the absolute share a_gwin, and s_note;
   - the own P1 and P2C roles; the `sup` and `random` pools;
   - each trained arm minus the untrained student, paired per input (does training raise it at all);
   - MISTILL − RandHeads (Qwen3-8B).
8. **Reading, fixed now.**
   - POSITIVE for a student: Sec. 4.6's attention result holds at 8B for that student, on coder-annotated evidence in domain. It is
     the read-side result of Sec. 4.6 and nothing more: D1's boundary (the decision's dependence on the evidence, not meaningful at
     4B) is not re-run here and still stands.
   - Not detected or negative: the behavioural result does not reach that student; reported as a boundary beside its knock-in result.
   - The three students are read separately, and all three are reported: a response or paper sentence that cites one student's
     Stage F result cites all three, whatever they show.
   - A student whose knock-in gain was not robust and whose Stage F primary is POSITIVE is described exactly so: attention to the
     evidence rises without a robust rise in knock-in recovery.
9. **Reader, guard, locks.**
   - Reader: `scripts/dt007/mdace_read_f.py` (the frozen readers' functions; its primary is checked against Stage E's reader on a
     tree both read), run by `scripts/dt007/read_f.sh`, which refuses until every arm of the student has DONE →
     `$A/DT-007/F/F_RESULT_<student>.{json,md}`. No result file is overwritten.
   - One lock per student, `$A/DT-007/F/LOCK_<student>.json` (`scripts/dt007/lock_f.sh`: the code's whole import path, the MDACE
     set, the teacher pack and Stage E's teacher pass, the student's head sets, configs and tokenizer files), written before that
     student's first output. The launcher `scripts/dt007/mdace_f.sbatch` checks it before every pass.
   - Weights are hashed separately (`$A/DT-007/F/WEIGHTS_<student>.sha256`). Qwen3-8B's knock-in ran on Explorer's copies of its
     checkpoints; AICR's copies are compared with them by sha256 before its read is entered.
10. **Hosts, cost.** AICR RTX PRO 6000, inference only, all arms of a student on the one GPU type. Stage E's pass took ≈ 12 min per
    4B model; the estimate is ≈ 0.5 GPU-h per 8B model, ≈ 8 GPU-h for the 17 models. Queue order: below DeepSeek's seed-0 knock-in
    chain, above its seed-1 chain.
11. **Rules.** §8's. No MIMIC-derived text in the session (counts and rates only). Nothing enters a response or the paper unreviewed
    by the author.

## 8. Rules carried over

- No MIMIC-derived text in the session. CodiEsp text is public but stays out of every report (counts and rates only).
- Nothing enters the paper unreviewed.
- Every read is pre-registered here before its outputs exist. No result file is overwritten. Reads go through the frozen readers.
- Before any edit, check whether a lock hashes the file. DT-007 extends by NEW files (`scripts/dt007/`) and never edits a script
  that a DT-006 lock hashes (`codiesp_transfer_read.py` is imported, not changed).
- GPUs: AICR first (rtx-devel / rtx-batch; vLLM does not run on the B200s). No training in DT-007.
- CPU work goes through `srun` / `sbatch -p cpu`; one-off checks are named `diag_*`.
- Several jobs in flight → the event-driven watcher (`scripts/dt006/watch/`, live config extended to `dt007` job names).
- The 8B session's jobs are never touched.

## 9. Budget

| stage | hardware | estimate |
|---|---|---|
| A | AICR cpu | ≈ 15 min |
| B | AICR RTX, one GPU per job | ≈ 3–5 GPU-h (measured on the smoke), + the ≈ 8 GB pull |
| C | AICR RTX (vLLM) | ≈ 5–10 GPU-h |
| D | AICR RTX | ≈ 5–10 GPU-h (+ ≈ 15–30 for the optional end-to-end variant) |
| E | AICR cpu + RTX (vLLM for the traces) | ≈ 2–4 GPU-h traces + 20–40 GPU-h for E-B2 / E-D1 (measured on the smoke); **spent: 2.9 + 35.5 GPU-h** |
| F | AICR RTX (the attention pass only) | ≈ 0.5 GPU-h per 8B model, ≈ 8 GPU-h for the 17 models (estimate from E's 12 min per 4B model) |

## 10. Run log

- 2026-11-01 01:21 EDT: opened on the author's go. Stages A and B pre-registered (§3, §4) and the screen's reading fixed (§5) before any
  output; C / D in outline (§6); E pending its data (§7). Nothing run.
- 2026-11-01 01:29 EDT: **Stage A READ — no detected difference** (cpu 1614930, 66 s, commit dd276ff; 42 arm × batch, 0 failed
  commands; the self-check against the frozen reader passed on every arm). Outputs: `A_RESULT_conf.json` ddc97403…,
  `A_RESULT_test250.json` 7c363d25…
  - Quoted rate q, group means bf16 MISTILL / bf16 CoT-KD: 0.503 / 0.465 on `conf`, 0.543 / 0.499 on `test250`. The untrained 4B
    sits at 0.504 / 0.507 and the teacher at 0.491 / 0.566. The controls: unemitted gold codes ≈ 0.28–0.34 (qp); another
    document's evidence, the chance level, ≈ 0.16–0.45.
  - bf16 MISTILL − CoT-KD:
    - `conf`, 38 common inputs: q +0.021 [−0.079, +0.120]; qp −0.009 [−0.094, +0.081]; traceability t −0.004 [−0.015, +0.007].
    - `test250`, 87 inputs: q +0.020 [−0.039, +0.081]; qp +0.055 [−0.005, +0.115]; t (180 inputs) +0.006 [−0.003, +0.015].
  - MISTILL − RandHeads q: +0.054 [−0.050, +0.158] on `conf`, +0.029 [−0.025, +0.083] on `test250`.
  - fp32 pair q: −0.004 on `conf`, −0.026 [−0.067, +0.014] on `test250`.
  - No measure is flagged no-room. Traceability is near ceiling (group rates 0.889 / 0.994 on `conf`, 0.990 / 0.912 on
    `test250`); the lower values come from single seeds with a few inputs whose emitted codes the reasoning never names.
  - Reading: the spontaneous explanation does not separate the arms. Training of any kind does not lift it over the untrained
    model.
- 2026-11-01 01:39–01:43 EDT: **Stage B smoke, pull, lock, submission.**
  - *Smoke* (rtx-devel 1614998, 33 s; MISTILL s0 + the teacher on 2 `conf` documents into `B_smoke`, never read). The mapping check
    passes (27 / 27 spans; documents equal the raw text). Every pooled row sums to 1 per position (max deviation 5 × 10⁻⁷). The
    pools hold 40 heads per kind. 0.9 s per document for the 4B, 1.8 s for the 14B.
  - *Pull* (cpu 1614997, 85 s): the no-window weights, 6 / 6 files sha256-equal on both sides.
  - *Lock* (cpu 1615020): `DT-007/B/LOCK.json`, 35 code files + 45 inputs at commit 3b112cf, written before any real output.
  - *Submitted* on rtx-batch (`--exclude=<node>`): 1615054 (MISTILL), 1615055 (bf16 CoT-KD), 1615056 (RandHeads), 1615057 (fp32
    MISTILL), 1615058 (fp32 CoT-KD), 1615059 (base + teacher), 1615060 (no-window); the guarded read 1615061 runs `afterok` on all
    seven.
  - The watcher (AICR 1614993, started 01:39 EDT) covers every job.
- 2026-11-01 01:40 EST: **scheduling only.** The seven B jobs waited on rtx-batch (Priority; estimated starts 04:59–10:02 EST).
  They were opened to rtx-devel (the same RTX PRO 6000 model, so every arm stays on one card type) and their time limit cut to
  1 h, against ≈ 1 s per document in the smoke. New estimates: 02:29–04:30 EST.
- 2026-11-01 01:39–02:10 EST: **Stage B READ** (rtx jobs 1615054–60, RTX PRO 6000 on rtx-batch / rtx-devel, 3–9 min each; guarded
  read cpu 1615061 under the lock).
  - Outputs: `B_RESULT_conf.json` c56b2850…, `B_RESULT_b1.json` d588de44…; 18 models × 100 / 80 inputs, all DONE; mapping 0
    mismatches.
  - **Validity met:** the teacher's locus pool, window, L_gwin 4.295 [3.799, 4.807] (`conf`, 96 inputs), 4.472 [3.958, 5.014]
    (`b1`, 72).
  - **Primary NOT detected (opposite direction):** bf16 MISTILL − CoT-KD, `sup`, window, L_gwin −0.219 [−0.286, −0.161], 14 / 82
    (`b1` −0.229 [−0.284, −0.177], 12 / 60).
  - Group levels, `conf`: MISTILL 2.22, CoT-KD 2.44, RandHeads 2.52, no-window 2.50, untrained 2.49, teacher 4.30.
  - Same direction: vs RandHeads −0.304; the fp32 pair −0.294; L_gold −1.21; spec −1.16.
  - MISTILL s0 − no-window s0: −0.277 [−0.342, −0.219] (`b1` −0.276), so the window term itself.
  - Note share (`sup`, window) MISTILL 0.079 vs CoT-KD 0.052 (teacher 0.141): +0.027 [+0.025, +0.029], 95 / 1; vs no-window +0.024.
  - Code events: `sup` P2C L_gwin +0.465 / +0.355 vs CoT-KD, matched by RandHeads (+0.156 / +0.015); `own` P2C +0.422 / +0.286 vs
    CoT-KD, +0.470 / +0.298 vs RandHeads. Both sit on ≈ 0.4% absolute attention to the gold windows.
- 2026-11-01 02:20–02:30 EST: **post-hoc decomposition** (registered as §4 item 12 before computing, commit e64c41a; cpu 1615760;
  `B_POSTHOC_{conf,b1}`).
  - a_gwin (`sup`, window) MISTILL 0.0212 vs CoT-KD 0.0153: +0.0059 [+0.0054, +0.0065], 96 / 0 (`b1` 0.0244 vs 0.0178, +0.0066,
    72 / 0); vs RandHeads +0.0031; vs no-window +0.0050; teacher 0.071 / 0.087.
  - P2C a_gwin ≈ 0.003–0.004 in every arm, |Δ| ≤ 0.0005.
  - Reading: the window term moved the supervised heads toward the teacher's amount of note reading (about halfway), not toward its
    targeting.
- 2026-11-01 ≈ 02:45 EST: **mirror VERIFIED** (cpu 1615785, `scripts/dt007/mirror.sbatch`): `artifacts/DT-007` equal on AICR and Explorer
  (3,547 files / 64,598,202 bytes, dry run 0 pending). The spot sha256 of `A_RESULT_{conf,test250}`, `B_RESULT_{conf,b1}`,
  `B_POSTHOC_{conf,b1}` and `B/LOCK.json` are equal on both sides.
- 2026-11-01 12:55 EST: **Stage B2 pre-registered** (§4b) on the author's go ("run this before ... the gold-evidence deletion test. If
  positive then we should also run the gold-evidence deletion test ... also on own heads"). Nothing run.
- 2026-11-01 13:05 EST: **B2 code written, tested on synthetic inputs, committed** (6b52577): `rank_own.sbatch`, `evidence_heads_b2.sbatch`,
  `evidence_heads_perhead.py`, `evidence_heads_b2_read.py`, `perhead_read.py`, `read_b2.sbatch`, `lock_b2.sbatch`; tests
  `tests/test_dt007_b2.py`. Submitted: the no-window own ranking 1621450 (rtx-batch / rtx-devel); the smokes 1621500 (pooled) and
  1621501 (per-head), MISTILL s0 + teacher on 2 test250 documents into `B2_smoke` / `B2ph_smoke` (never read). Estimated starts
  13:53–14:33 EST. Next: check the smokes by content, then the lock (after the ranking), then the 18-model passes and the guarded
  reads. The watcher (1621455) carries READY entries for the ranking, both smokes and both passes.
- 2026-11-01 13:12 EST: **B2 smokes verified by content** (1621500 / 1621501, 26 s / 23 s; `diag_dt007b2smoke`).
  - The test-split mapping is exact (23 / 23, 11 / 11 spans) and every pooled row sums to 1 (≤ 4 × 10⁻⁷).
  - **The per-head masses times each pool's weights reproduce the pooled masses** (560 comparisons, max |diff| 2.9 × 10⁻⁷): the two
    scripts agree.
  - **Chained:** lock 1621637 (afterok on the ranking 1621450); pooled passes 1621638 / 40 / 42 / 44 / 46 / 48 / 50 and per-head passes
    1621639 / 41 / 43 / 45 / 47 / 49 / 51 (afterok on the lock, rtx-batch / rtx-devel, 1-h limit); guarded reads 1621652 (pooled)
    and 1621653 (per-head).
- 2026-11-01 13:33 EST: **the no-window own ranking done and the B2 lock written.**
  - Ranking: 1621450, 28 min, attributions 50 / 50; the NULL calibration PASS (halves 0 / 0); BH-positive heads P1 215 / P2 197 /
    P2C 164; rankings over all 1,152 heads per kind.
  - Lock: 1621637, `DT-007/B2/LOCK.json`, 41 code files + 41 inputs at d1bf1af (the code as at 6b52577; the later commits touch
    docs only), before any B2 output.
  - The passes are running.
- 2026-11-01 13:33–13:54 EST: **Stage B2 READ — POSITIVE.**
  - Runs: 14 passes 1621638–51 (pooled + per-head, RTX PRO 6000, 4–13 min each, all DONE, rc 0); the guarded reads 1621652 /
    1621653 under `B2/LOCK.json`. Outputs: `B2_RESULT_test250.json` 0c1a8be0…, `B2_PERHEAD_test250.json` f5fb5df3…
  - Validity: the teacher's locus pool, window, L_gwin 4.616 [4.292, 4.951], 228 inputs.
  - **Primary: own, window, L_gwin, bf16 MISTILL − CoT-KD +0.5437 [+0.4904, +0.5987]**, median +0.478, 220 / 8, sign p 8 × 10⁻⁵⁵.
    Levels: MISTILL 3.31 / 3.35 / 3.30, CoT-KD 2.79 / 2.74 / 2.80, RandHeads 3.37 / 3.35 / 3.38, no-window 3.20, untrained 2.82.
  - Secondaries:
    - absolute share a_gwin: +0.0188 [+0.0176, +0.0201] (227 / 1); vs RandHeads +0.0075 [+0.0069, +0.0080] (225 / 3); levels
      MISTILL 0.039–0.040, CoT-KD 0.020–0.021, teacher 0.082;
    - vs RandHeads, L_gwin: −0.0448 [−0.0686, −0.0210];
    - the fp32 pair: +0.823;
    - P1 event: +0.566;
    - P2C: +0.318 vs CoT-KD, +0.398 vs RandHeads;
    - MISTILL s0 − no-window s0 (own): L_gwin +0.108 [+0.090, +0.125], a_gwin +0.0122;
    - the supervised pool replicates B: L_gwin −0.239, s_note +0.027, a_gwin +0.0063.
  - Per head (descriptive): 43 heads read, 41 up (38 with intervals above 0), 2 down (0 with intervals below 0). Weighted averages
    of the per-head differences: sup +0.066, own-MISTILL +0.093, own-CoT-KD +0.072.
  - Composition (`diag_dt007compose`): the supervised pool's weight sits 0.742 on L35H25 (per-head lift 1.31 vs 1.26; note share
    0.078 vs 0.044). The evidence readers L24H29 / L22H11 / L22H0 (lift 3.7–5.7, +0.17 to +0.29) carry little supervised weight.
    The pooled within-note share is 0.275 vs 0.303 while the weight-averaged per-head lift is 1.880 vs 1.803.
- 2026-11-01 14:27 EST: **Stage D1 pre-registered** (§6a) on the author's go ("lets move on with the plan. You have my go ahead"), with the
  proposed thresholds approved. Nothing run.
- 2026-11-01 14:42 EST: **Amendment D1-1 (word units)** recorded after the smoke refused about half the edits as retokenised; no real output.
- 2026-11-01 14:50 EST: **Amendment D1-2 (token-level filler)**: the D1-1 re-run smoke still refused 28 / 35 events (punctuation merges); no real output.
- 2026-11-01 14:55 EST: **D1 smoke verified under D1-2, the lock written, the run chained.**
  - Smoke 1622796, 4 documents, MISTILL s0 + the teacher: 35 / 35 events read (0 refused), the mapping exact.
  - Control deletions leave the margins essentially unchanged (control-drop medians ≈ 0). Ablating MISTILL's own P1 heads collapses
    its chapter margin (median +4.8 → −2.5 nats).
  - Cost: ≈ 3.7 s per document for the 4B students, 6.6 s for the teacher.
  - Lock: 1622802, `DT-007/D1/LOCK.json`, 41 code files + 42 inputs (the thresholds file included) at ccc849a.
  - Passes: 1622803 (MISTILL) / 04 (bf16 CoT-KD) / 05 (RandHeads) / 06 (fp32 MISTILL) / 07 (fp32 CoT-KD) / 08 (base + teacher) /
    09 (no-window), after the lock; the guarded read is 1622810.
  - The pre-amendment smoke trees are kept as `D1_smoke.pre_amend` / `D1_smoke.d1_1`, never read.
- 2026-11-01 14:55–17:52 EST: **Stage D1 READ — detected, not meaningful.**
  - Runs: passes 1622803–09 (RTX PRO 6000, 24–72 min, 18 / 18 DONE, rc 0); the guarded read 1622810 under `D1/LOCK.json`.
    Output: `D1_RESULT_test250.json` 117253b9…; 2,061 events per arm, all read.
  - Validity: the teacher's Δ at P1 is +0.0792 [+0.0424, +0.1142], 228 documents.
  - **Primary: bf16 MISTILL − CoT-KD Δ at P1, +0.0141 [+0.0036, +0.0265]**; per-seed-pair medians +0.0031 / +0.0023 / −0.0007;
    per-document median +0.0009, 115 / 113, sign p 0.95.
  - Δ levels at P1: MISTILL 0.076 / 0.068 / 0.063, CoT-KD 0.061 / 0.053 / 0.051, RandHeads 0.069 / 0.065 / 0.066, fp32 MISTILL
    0.050 / 0.047 / 0.041, fp32 CoT-KD 0.043 / 0.051 / 0.036, no-window 0.078, untrained −0.002, teacher 0.079.
  - Contrasts: vs RandHeads +0.0022 [−0.0129, +0.0173]; the fp32 pair +0.0026; vs no-window −0.0021; P2C −0.0057.
  - Mediated (own P1 heads ablated at the window + decision): MISTILL − CoT-KD +0.0148. In every bf16 student the residual after
    ablation is 0.000–0.012; the teacher keeps 0.083. A reading only: those heads carry the decision itself.
- 2026-11-01 18:06 EST: the DT-007 tree mirror to Explorer (cpu 1624451, submitted 18:02, 3 min 21 s) VERIFIED: 17,452 files /
  311,104,931 bytes on both sides, spot sha256 equal.
- 2026-11-01 18:56 EST: **Stage E pre-registered (§7)** on the author's go ("okay lets do MDACE"; the MIMIC-III notes placed by the
  author on their machine). Before it, design facts only: the MDACE annotations (public, no text in them) and the local extract
  (1,074 notes, the linkage checks all equal) and build (299 eligible charts), counts printed, no model run.
- 2026-11-01 18:59–19:20 EST: **Stage E data on AICR, the shortlist, the data path; the teacher traces submitted.**
  - Staged: the extract (`data/mimic3/raw/mdace_extract/`, sha256 7d20474f… re-checked) and the MDACE checkout (bf438d0) under
    `data/mimic3/` (go-rwx). The AICR build (cpu `diag_dt007E_stage` 1624936) is byte-identical to the local one: manifest 44ca0f2f…,
    evidence 8cc8713a…, 299 inputs.
  - Shortlist (rtx-devel 1624939, 24 s, `mdace_prep.sbatch` at ad51b52; the dtk retriever configuration verified equal): 299
    prompts, retriever recall macro 0.964 / micro 0.960, 1,345–1,726 candidate lines, the note verbatim in 299 / 299 prompts.
  - Data path without a model (cpu `diag_dt007E_paths`, the Qwen3 tokenizer): mapping mismatches 0 / 299; 2,177 codes, none with 0
    gold tokens; templated prompts 26,489–38,595 tokens (median 30,814); notes 325–9,140 tokens; a code's gold windows cover a
    median 1.85% of the note.
  - Teacher traces: 1624959 FAILED in 68 s (vLLM's FlashInfer sampler JIT needs ninja + nvcc, neither on the AICR nodes; no
    generation written). The launcher now uses vLLM's PyTorch top-k / top-p sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`), the same
    decoding parameters and per-example seeds; every read is teacher-forced, so the sampler enters no measurement (DT-002 D9).
    Resubmitted at 7d48d6a: 1625085 / 1625086 (2 shards), the guarded pack 1625087 (afterok). The pending shard and pack of the first
    submission were acked and cancelled before they started.
- 2026-11-01 19:39–21:13 EST: **the teacher's MDACE traces** (rtx-devel 1625085 / 1625086, 1 h 27 min each at ≈ 145 generated tokens/s;
  the guarded pack 1625087). `PACK_SUMMARY.json`: 299 / 299 packed, 299 closed, 299 valid, 0 degenerate, 0 at the token cap; median
  prompt 30,814 and 4,843 generated tokens. The teacher's micro-F1 against the MDACE gold is 0.267 (P 0.245, R 0.293), descriptive
  only: the gold is the evidenced in-inventory codes, not the chart's full code set.
- 2026-11-01 20:22–22:07 EST: **the smoke, the lock, the run.**
  - Smoke 1625592 died in 1 s: `MISTILL_DURABLE` unset, because the site file was not sourced at submission. The launcher now sources
    it itself (981679c).
  - Smoke 1625651 (`E_smoke`, never read; 2 inputs: the longest sequence, 42,819 tokens, and a median one) ran the teacher on both
    passes. E-B2: 5.1 / 6.3 s per input, the mapping exact, every pooled row summing to 1 per position (max deviation 2 × 10⁻⁷).
    E-D1: 13 / 61 s per input, 9 / 9 events read, the control token counts matched, the 40 prose-time heads as the mediation set.
  - The student half did not run: the launcher's in-domain own-sets path doubled the `Qwen3-4B__` prefix, and the student was skipped
    as "no in-domain own sets". Fixed in `mdace_e.sbatch` and `lock_e.sbatch` (325c380).
  - The re-smoke of the student (1626193) waited on a 03:53 EST queue estimate, so it was cancelled. A CPU check took its place
    (`diag_dt007E_pools`): the passes' own `build_pools` with the launcher's arguments for all 17 student models. Every model gets
    `sup`, `own` (in domain), `own_cx` and `random` (plus `trained` for RandHeads); every kind holds 40 heads with weights summing to
    1. The student forward path is the one B2 / D1 ran.
  - Lock (cpu 1626529): `DT-007/E/LOCK.json` (da1e0ea6…), 56 code files + 956 inputs at 1bd77c9 (the other session's
    `paper_numbers` commit on top of 325c380, outside the lock's files). The thresholds file is D1's (91bfb9d2…). It was written
    before any E-B2 / E-D1 output.
  - Passes after the lock (one GPU each, 4 h limit): 1626530–44 (the 15 trained students), 1626545 (base), 1626546 (no-window),
    1626547 / 1626548 (the teacher, `SHARD` 0/2 and 1/2). The guarded read is 1626549 (afterany all).
- 2026-11-01 23:00 – 2026-11-02 01:20 EST: **the passes are running.**
  - AICR started them at 23:00 EST, not at its 07:33 estimate. 1626530–35 (6 trained students) finished both passes in 1 h 53–55
    min each, rc 0.
  - The passes run at 21bfbd2 (another session's `paper_numbers` commit). None of the lock's files changed: the lock check passed
    before every pass.
  - Structure check of the finished outputs (cpu `diag_dt007E_struct`; no lift, mass or margin printed). Every finished pass holds
    299 / 299 inputs, with 0 mapping skips and 0 partial files.
  - E-B2: every model reads the same events, 1,628 P1 / 1,468 P2C / 2,673 P2 (35 inputs have none). All four pools are present
    (plus `trained` for RandHeads), the in-domain own P1 set holds 40 heads, and no mass is non-finite.
  - E-D1: 814 codes and 2,282 events, all read (`ok`). Every P1 event has its ablated reads; the mediation set is own P1 (40
    heads); no margin is non-finite.
- 2026-11-02 01:20–05:31 EST: **Stage E READ — E-B2 POSITIVE, E-D1 NOT DETECTED.**
  - Runs: all 19 pass jobs rc 0 (RTX PRO 6000): the 17 students 1 h 53–55 min each, the teacher's two shards 1 h 33 / 1 h 38.
    That is 35.5 GPU-h, plus 2.9 for the traces, inside the §7 item 10 estimate.
  - The structure check over all 18 × 2 passes (04:10 / 05:35 EST): 299 / 299 inputs each, 0 skips, 0 non-finite values. The
    teacher's E-B2 pools are `teacher` + `random`; its E-D1 mediation set is the 40 prose-time heads.
  - The guarded read 1626549 (cpu, 17 s, rc 0) ran under `E/LOCK.json` → `E_RESULT_mdace.json` a2ee14ca… / `.md` 7457e692….
  - 264 inputs carry a P1 event on an evidenced code (199 a P2C event).
  - **E-B2.**
    - Validity: the teacher's locus pool, window, L_gwin 15.77 [14.73, 16.88].
    - **Primary: bf16 MISTILL − CoT-KD, own, window, L_gwin, +2.037 [+1.884, +2.194]**, median +1.809, 260 / 4.
    - Levels: MISTILL 10.39 / 10.49 / 10.64, CoT-KD 8.46 / 8.49 / 8.47, untrained 6.03.
    - a_gwin +0.0103 [+0.0096, +0.0110] (0.027 vs 0.017; 264 / 0). vs RandHeads: L_gwin +0.053 [−0.046, +0.153] (not detected),
      a_gwin +0.0041 [+0.0037, +0.0045].
    - P2C: +1.173 vs CoT-KD, +0.298 [+0.061, +0.537] vs RandHeads. vs no-window: +0.999 (s0), +1.116 (3 seeds). fp32 pair: +4.028.
    - `own_cx` (B2's CodiEsp heads): +1.861 [+1.720, +2.002]. The supervised pool: −0.828 [−0.942, −0.717], its note share +0.062.
  - **E-D1.**
    - Validity: the teacher's Δ at P1 +0.0853 [+0.0215, +0.1422].
    - **Primary: bf16 MISTILL − CoT-KD Δ at P1, +0.0028 [−0.0046, +0.0096]**; seed-pair medians +0.0026 / +0.0046 / +0.0021;
      146 / 118. Not detected, so not meaningful under the thresholds.
    - Levels: MISTILL 0.048 / 0.050 / 0.047, CoT-KD 0.048 / 0.044 / 0.045, RandHeads 0.032 / 0.032 / 0.028, fp32 MISTILL 0.053 /
      0.040 / 0.039, fp32 CoT-KD 0.045 / 0.035 / 0.041, no-window 0.047, untrained −0.003, teacher 0.085.
    - Contrasts: vs RandHeads +0.0175 [+0.0053, +0.0303]; fp32 +0.0037 [−0.0013, +0.0086]; vs no-window +0.0019; P2C −0.0000.
    - Mediation (descriptive): the Δ after ablating own P1 is MISTILL 0.042–0.066, CoT-KD 0.040–0.047, RandHeads 0.010–0.013,
      teacher 0.151. Mediated MISTILL − CoT-KD −0.0116.
  - **Reading (§7 item 9, fixed before the run):** B2's attention finding holds in domain, on coder-annotated evidence; D1's
    boundary holds in domain. Written up in stamp `review simulation/dt007_screen_reading_2026-11-01.md` §7. The B2 memo, ledger
    row and board row are updated (stamp 4522339; the drafted paper edit awaits the author's review).
  - The mirror to Explorer (cpu 1629520, 05:40 EST, 6 min 33 s) is VERIFIED: 29,207 files / 427,258,369 bytes on both sides, the
    A / B result spot sha256 equal. `diag_dt007E_mirror` found `E_RESULT_mdace.{json,md}` and `E/LOCK.json` sha256-equal on both
    sides. The teacher traces keep their owner-only permissions there.
- 2026-11-11 00:16 EST: **Stage F opened and pre-registered (§7b)** on the author's go (≈ 00:05 EST): E-B2 for the three 7–8B students, with Stage E's set,
  traces and validity. New files only: `mdace_evidence_heads_x.py` (E's `run` with the event mode and the prompt locator),
  `mdace_read_f.py`, `mdace_f.sbatch`, `stage_f_arms.sh`, `lock_f.sh`, `stage_f_submit.sh`, `read_f.sh`, `f_regress.py`,
  `tests/test_dt007_f.py`. All six trained Qwen3-8B checkpoints, the untrained model and their head sets are already on AICR, so
  nothing is transferred. Nothing has run on a model.
- 2026-11-11 00:46 EST: **Stage F checks passed; Llama and Qwen3-8B locked and submitted.**
  - Tests: `tests/test_dt007_f.py` 6 / 6 (the pass is E's `run` with the stated substitutions only; the reader's primary equals the frozen E reader's on a shared tree).
  - Reader on real data (AICR cpu, `f_result` on Stage E's stored tree with the Qwen3-4B arms): Stage E's decision reproduced exactly, +2.036687 [+1.883595, +2.193761],
    264 inputs, 260 / 4; the RandHeads contrast, the a_gwin cell and the validity equal too.
  - GPU regression (§7b item 5; AICR 1746328, RTX PRO 6000, 89 s): `base-Qwen3-4B`, 20 inputs → `f_regress.py` PASS, structure equal 20 / 20, 394 events, pooled masses
    exact on 10,638 / 10,638 values (max |diff| 0).
  - Smoke (1746329; `F_smoke`, 3 inputs per arm, structure only): Llama MISTILL s0 (token events, the trimmed prompt located), Qwen3-8B MISTILL s0 (char events; event and
    token counts equal Stage E's Qwen3-4B on the same inputs), DeepSeek CoT-KD s0 (token events). Mapping OK on every input; P1 events equal across tokenizers (6 / 1 / 4);
    2.3–3.3 s per input.
  - Weights: `WEIGHTS_<student>.sha256` written (AICR 1746330). Qwen3-8B's six trained checkpoints on AICR equal Explorer's by sha256 (Explorer 11811133), the copies Stage 1b's
    knock-in read.
  - Locks at c798aa4: `LOCK_Llama-3.1-8B-Instruct.json` (43 code files, 1,235 inputs; sha256 399811ea…), `LOCK_Qwen3-8B.json` (43, 1,249; 471e7b68…). Passes submitted 00:43
    EST, one job per arm, nice 5, 45 min: Llama 1746413–17, Qwen3-8B 1746418–24. DeepSeek's lock waits for its seed-1 head sets.
- 2026-11-11 01:12 EST: **DeepSeek locked and submitted.**
  - Its seed-1 head sets (readout 1744700) landed at 01:12.
  - `LOCK_DeepSeek-R1-Distill-Llama-8B.json` was written on a clean tree: sha256 4926baa6…, code 46152c7, 43 code files with the
    same hashes as the other two locks, 1,235 inputs.
  - Five passes submitted, 1746536–40 (nice 5, 45 min).
  - A slip in the laptop waiter: its job-id parser took the wrong column, so its read fired before any pass had run. `read_f.sh`
    refused (exit 2, no arm had DONE) and wrote nothing. The parser was fixed and the waiter relaunched with the five ids.
- 2026-11-11 02:14 EST: **Stage F, Llama-3.1-8B-Instruct READ: validity met; the primary NOT detected, in the opposite direction.**
  - Runs: the five passes 1746413–17 COMPLETED 0:0 (RTX PRO 6000, 13–14 min each), 299 / 299 inputs each (YaRN 1.0, token events),
    no error line.
  - Read by `read_f.sh` (AICR cpu) → `F_RESULT_Llama-3.1-8B-Instruct.json` 5542f494… / `.md` 48d8979f…. Mirrored to Explorer
    (sha256 equal). Stamp copy `reviews/results/DT-007-STAGE-F-read_llama_2026-11-11.md`.
  - 265 inputs carry an evidenced P1 event (203 a P2C event).
  - Validity (Stage E's teacher pass): 15.77 [14.73, 16.88].
  - **Primary: MISTILL(0.03) − CoT-KD, own, window, L_gwin, −0.229 [−0.306, −0.150]**, median −0.210, 94 / 171. Per seed pair −0.307
    [−0.395, −0.217] / −0.150 [−0.233, −0.065].
  - Levels: MISTILL 13.75 / 13.75, CoT-KD 14.06 / 13.90, untrained 11.71.
  - Paired against the untrained model: MISTILL +2.04 [+1.78, +2.31] (224 / 41), CoT-KD +2.27 [+2.00, +2.54] (232 / 33).
  - Secondaries (decide nothing):
    - note share s_note: MISTILL 0.126, CoT-KD 0.089, untrained 0.066; MISTILL − CoT-KD +0.037 [+0.035, +0.039], 265 / 0;
    - absolute share a_gwin: 0.038 / 0.028 / 0.018; MISTILL − CoT-KD +0.010 [+0.010, +0.011], 265 / 0;
    - P1 event L_gwin −0.406 [−0.522, −0.292];
    - P2C L_gwin +1.059 [+0.813, +1.307], 160 / 43, both seed pairs (+1.007 / +1.111). Levels: untrained 3.12, CoT-KD 4.19,
      MISTILL 5.25;
    - `sup` window L_gwin −0.934 (its note share +0.022); `random` +0.105.
  - **Reading (§7b item 8):** on the primary, the behavioural result does not reach this student. It is reported as a boundary beside
    its knock-in result (seed-sensitive: +0.042 at s0, +0.002 at s1).
    - The pattern is Stage B's at 4B on the supervised pool: MISTILL's heads read the note more (a larger absolute share on the
      evidence, on every input) without aiming within it.
    - At the code position (P2C), MISTILL's own heads aim at the evidence more than CoT-KD's. This was also so at 4B (+1.17), where
      RandHeads reproduced most of it; Llama has no RandHeads arm. It is a secondary and decides nothing.
    - Not reported to a reviewer before the other two students are read (§7b item 8).
- 2026-11-11 02:49 EST: **Stage F, Qwen3-8B READ: validity met; the primary DETECTED → POSITIVE.**
  - Runs: the seven passes 1746418–24 COMPLETED 0:0 (RTX PRO 6000, 16–17 min each), 299 / 299 inputs each (YaRN 2.0, char events),
    no error line.
  - The six trained checkpoints read here are sha256-identical to Explorer's (6 / 6, `WEIGHTS_Qwen3-8B.sha256` against Explorer
    11811133's manifest), i.e. the copies Stage 1b's knock-in read.
  - Read by `read_f.sh` (AICR cpu) → `F_RESULT_Qwen3-8B.json` e5e4d578… / `.md` d5968a7a…. Mirrored to Explorer (sha256 equal).
    Stamp copy `reviews/results/DT-007-STAGE-F-read_qwen3-8b_2026-11-11.md`.
  - 264 inputs carry an evidenced P1 event (199 a P2C event), as Stage E's Qwen3-4B (same tokenizer, char events).
  - **Primary: MISTILL(0.1) − CoT-KD, own, window, L_gwin, +4.527 [+4.189, +4.873]**, median +3.992, 260 / 4. Per seed pair +4.487
    [+4.148, +4.837] / +4.566 [+4.226, +4.919].
  - Levels: MISTILL 12.58 / 12.57, CoT-KD 8.09 / 8.00, RandHeads 7.60 / 7.69, untrained 6.60.
  - Paired against the untrained model: MISTILL +5.98 [+5.53, +6.44] (257 / 7), CoT-KD +1.45 [+1.31, +1.60] (247 / 17).
  - Secondaries (decide nothing):
    - MISTILL − RandHeads: L_gwin +4.932 [+4.543, +5.331] (256 / 8); a_gwin +0.024.
    - a_gwin: MISTILL 0.039, CoT-KD 0.016, RandHeads 0.015, untrained 0.012; MISTILL − CoT-KD +0.023 [+0.021, +0.025] (261 / 3).
    - s_note: 0.139 / 0.090 / 0.088 / 0.083; +0.049.
    - P1 event L_gwin +4.149 (261 / 3).
    - P2C L_gwin +0.841 [+0.701, +0.990] (176 / 23); against RandHeads +0.395.
    - `sup` window L_gwin −0.992 (as at 4B). `random` +0.452 against CoT-KD, −0.058 against RandHeads.
  - **Reading (§7b item 8):** POSITIVE. Sec. 4.6's attention result holds at Qwen3-8B, on coder-annotated evidence in domain, larger
    than at 4B (+4.53 against +2.04).
    - RandHeads does not reproduce it. At 4B it did on this cell (+0.05, not detected). So at 8B the gain is attributed to
      supervising the teacher's heads.
    - The rise is aimed: the lift and the note share both rise.
    - Described as the rule fixes: attention to the evidence rises without a rise in knock-in recovery (Stage 1b −0.028).
    - Read-side only; D1's boundary stands.
- 2026-11-11 03:00 EST: **Stage F, DeepSeek-R1-Distill-Llama-8B READ: validity met; the primary NOT detected, in the opposite direction.
  Stage F COMPLETE.**
  - Runs: the five passes 1746536–40 COMPLETED 0:0 (RTX PRO 6000, 13–16 min each), 299 / 299 inputs each (YaRN 1.0, token events),
    no error line.
  - Read by `read_f.sh` (AICR cpu) → `F_RESULT_DeepSeek-R1-Distill-Llama-8B.json` 487a64f8… / `.md` b5acaa43…. Mirrored to Explorer
    (sha256 equal). Stamp copy `reviews/results/DT-007-STAGE-F-read_deepseek_2026-11-11.md`.
  - 265 inputs carry an evidenced P1 event (203 a P2C event).
  - **Primary: MISTILL(0.01) − CoT-KD, own, window, L_gwin, −0.503 [−0.563, −0.447]**, median −0.452, 28 / 237. Per seed pair
    −0.597 / −0.410.
  - Levels: MISTILL 12.83 / 12.75, CoT-KD 13.43 / 13.16, untrained 12.57.
  - Paired against the untrained model: MISTILL +0.226 [+0.033, +0.414] (s1 alone +0.185 [−0.010, +0.373]), CoT-KD +0.730
    [+0.545, +0.914].
  - Secondaries (decide nothing):
    - s_note: untrained 0.151, CoT-KD 0.100, MISTILL 0.083. Training lowers how much the own heads read the note.
    - a_gwin: 0.043 / 0.030 / 0.023; MISTILL − CoT-KD −0.006 (3 / 262).
    - P1 event L_gwin −0.672.
    - P2C L_gwin +0.085 [−0.010, +0.179]; both arms +1.2 above the untrained model.
    - `sup` window L_gwin (the untrained student's sets, fixed in every arm): MISTILL − CoT-KD +0.243 [+0.208, +0.278] (228 / 37);
      both arms +2.0–2.2 above the untrained model.
    - `random` +0.004.
  - **Reading (§7b item 8):** on the primary, the behavioural result does not reach this student. It is reported as a boundary beside
    its knock-in result (seed 0 +0.003, not detected; seed 1 running).
  - **Stage F as a whole:**
    - Within the teacher's family the attention result holds at 8B, larger than at 4B, with the RandHeads attribution the 4B lacked.
    - Outside the family (Llama-tokenizer students, cross-tokenizer path) it does not reach either student.
    - Whenever one student is cited, all three are.
