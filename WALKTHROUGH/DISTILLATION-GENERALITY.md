<!-- Paper-facing account of DT-004, the generality campaign (a public multi-hop QA task with the full distillation comparison and a derivative evidence-pair test; a calibrated prefill-inclusive causal operator on the clinical evidence-flip population; read-only audits; an outside-lineage feasibility screen), rewritten to current state as results land (never appended). Plan: PLAN/DT-004-GENERALITY.md; run records and decisions: LOGBOOK.md; launchers and readers: scripts/dt004/README.md. The DT-001 / DT-003 accounts it extends are WALKTHROUGH/DISTILLATION.md and WALKTHROUGH/DISTILLATION-TRANSFER-TESTS.md. No clinical note or trace text: aggregates and metadata only; public MuSiQue questions and passages may be quoted. -->

# Generality of MISTILL — a public multi-hop QA task, the evidence-pair test and a calibrated causal operator: setup, design, comparators, metrics

> **Status (2026-10-27 00:39 ET): Stages 5–9 done — the author approved the staged diff on 2026-10-27 and it is merged (stamp `main` 0b3ad5a, tag `iclr2027-discussion-20261027`; release re-synced, presubmit 25 / 3 / 0); Stage 10 closed 00:49 ET, final two-sided audit 54 / 54. CAMPAIGN CLOSED.** The fixed sequence, read against the lock: recovery transfer
> not detected (−0.002 [−0.025, +0.019], bounded within ±0.03; the matched random pool recovers more), the native task held (−0.002 [−0.011,
> +0.007]), behaviour unresolved (+0.026 [−0.013, +0.050]), the causal operator INCONCLUSIVE on the teacher → no student causal run. §5.5–§5.6
> carry the results with both counts and intervals; §6 holds the author's scope framing and the merged Limitations wording. > MuSiQue training questions found a clear answer-emission event (the final answer line's P2: 24 / 25 valid in the author's audit; necessity
> and knock-in beyond random heads on 53–54 / 54 development questions) and a weak contrastive one (6 / 25), so the author chose the
> answer-event-only adaptation. Neither candidate causal operator calibrated on the teacher — on MuSiQue's 11-pair pilot or on the clinical
> development cases — so the causal half is gated: student causal runs happen only if the teacher passes the same bands on the final
> evidence pairs. The design was locked on 2026-10-24 (memo B2 §1b and memo B1 §1b, paper tag `dt004-lock`; `DT-004/LOCK.json`, verified).
> The final evidence-pair cohort is frozen: 16 pairs from 11 groups, adjudicated by the author. Stage 5 produced the teacher traces, both head
> rankings, the two training pools and the targets, all pinned in `DT-004/ARTIFACTS.lock.json` before any training; the nine training cells
> that do not depend on selection are queued. evaluation. Nothing here is a paper result. Two questions, in the plan's
> words: (1) *generality* — does the event-local supervision recipe improve the student's independently located decision recovery outside
> clinical coding, with its native task score held, and does the student adopt the newly supported answer when a necessary bridge
> changes? (2) *the boundary* — is the clinical non-detection specific to the decode-only operator, or does a prefill-inclusive,
> calibrated operator connect recovery to evidence use? Every number here reproduces from an artifact and a reader named beside it, and
> reaches the paper only through the numbers pipeline after the author's review.

## 0. What this document is for

The discussion-phase paper (paper repo `main` 88a6f32) establishes a causal characterization of the teacher's two-phase
retrieval on one clinical coding task, a replicated own-heads recovery result for the student, a matched-selection result
over a random configuration, and an evidence-flip test on a fresh clinical cohort that was tested and not detected. Two
things it does not show are that the distillation principle and its measured consequence travel to a second, public task,
and whether the clinical recovery-vs-behaviour boundary is a property of the tested operator. This document is the account
from which those results enter the paper — a public-task appendix with its coverage, result and causal tables, an addendum
to the evidence-flip appendix, sentences in §4 and §6 — after the user's review. The organising question is the one the
plan fixes: *when does supervising causally identified decision events transfer a useful dependency, and when does it
transfer recoverability without that behavioural consequence?*

## 1. Setup

**The public task.** MuSiQue-Ans (Trivedi et al., TACL 2022; CC BY 4.0): multi-hop questions composed from connected
single-hop questions, each with 20 titled passages of which 2–4 support the answer and the rest are distractors; 19,938
training and 2,417 development questions with answers and aliases; the test answers are held behind a leaderboard and are
not used. The task contract is *answer from the supplied passages*. Native scoring is the official answer EM / F1 (per-example,
max over the answer and its aliases, macro-averaged, kept unrounded), ported and checked against the vendored official functions.
The official list of single-hop questions shared with the seed datasets is recorded and applied to training sources as its
guidance intends; it does not remove reserved evaluation questions.

**Splits (E7; `split_v1`, seed 20261023; PLAN §3.2).** The grouping unit is a connected component over composing single-hop ids
(questions sharing a building block are one unit). From the public train file: `mq_train` (18,633 questions / 829 groups; traces,
adapter development, training), `mq_rank` (102 / 45; head ranking), `mq_val` (1,203 / 138; λ selection). From the labelled
development file, two reserved slices that no tuning touches and whose model outputs do not exist before the lock: `mq_eval`
(1,610 / 398; native QA) and `mq_pairs` (807 / 146, of which 385 two-hop; the base questions of the evidence-pair test). Training
and development share no composing ids. Because split_v1 lists the four oversized groups first, every size taken from `mq_train` is
a prefix of a group-proportional order (`order_v2`, 2026-10-23); the development questions are `dev_v1` (the first 100 of the old
order, one component) and `dev_v2` (one question per group, 150 groups).

**Models.** Teacher Qwen3-14B (thinking mode, YaRN off) generates the traces (`TR-011`) and is characterized on `mq_rank`
(`HD-MQ`; the development rankings `HD-MQ-dev` and `HD-MQ-dev2` serve Stage 3 only). Student Qwen3-4B, trained from the base on
the teacher's MuSiQue traces: CoT-KD (`vanilla_mq`), MISTILL with the frozen task adapter (`mech_mq_l<λ>`), and one frozen random
pool with the same terms, head count and protocol (`mech_randheads_pool0_l<λ>`); three paired seeds at the picks. The untrained
student's own ranking on `mq_rank` (`HD-MQ-base`) supplies the supervised pool; post-training rankings (`HD-S-<arm>`) supply the
evaluation heads. Training recipe, decoding and the own-heads instrument are DT-001's; the objective is unchanged and the task
enters through a declared adapter (§2).

**The clinical side (B1).** The teacher and the bf16 pair `Qwen3-4B__mech__s0` vs `Qwen3-4B__vanilla_bf16__s0` on the 19
accepted development evidence-flip cases (the A1 pilot's population, with the stored pass-2 diagnostics) for the operator
comparison and calibration, then — if calibrated — on the 33 accepted EF-conf cases as a follow-up analysis of the A1
population (its decode-operator outputs are known; this is not a fresh confirmation).

**Hardware and measured rates.** AICR RTX Pro 6000 (96 GB) for everything so far, Explorer H200 for one smoke; nothing rented.
MuSiQue traces are an order of magnitude shorter than the clinical ones (median ≈ 490 generated tokens; 2.2 s per question in
vLLM); attribution 19–29 s and knock-in 4–17 s per development question; base-student evaluation ≈ 3 s per question; a clinical
B1 slot (27.6k-token prompt, N 4) 600–1,000 s, the prefill-inclusive regime costing ≈ 2 s more than the decode one. The Stage-3
cost gate prices one random pool at 866 GPU-hours, of which the training cells (≈ 52 h) are the only part that
would need Lambda (`REBUTTAL/B2/cost_gate_dev.md`).

## 2. What is tested (design)

**B2 — the task adapter (E5 / E6; specification `PLAN/DT-004-ADAPTER-SPEC.md`, v1.4).** The decision events of the QA task are
an *answer-emission* event (P2: the token at which the emitted final answer first diverges from a label-free candidate set of
answer-role entities and values in the passages and trace) and, where the trace considered and rejected an alternative, a
*contrastive* event (P2C: the divergence token from that alternative). There is no chapter phase and none is fabricated. The
final `Answer:` line is the primary event site; mentions in the reasoning are secondary. The read buckets are each passage, the
question, the instruction, the trace sentences, earlier mentions and the emitted prefix; the regions the two terms supervise are
the answer-mention passages (a proxy for the bridge evidence, not the bridge itself), the alternative-mention passages, the trace
mentions and the prefix. Gold support labels and the question decomposition are evaluation-only. **The author's decision after the
development audit (2026-10-24; formal at the lock):** the answer-event-only adaptation — final-line P2 is the primary event (pool,
loss, donors, recovery estimand and coverage all on it; claims scoped to answer emission); P2C is reported as a secondary event,
counted only between mutually exclusive, same-role alternatives; trace-site events are diagnostics, never in targets, ranking,
calibration or selection.

**B2 — the comparison.** One selection protocol for every supervised family (λ ∈ {0.03, 0.1, 0.3} on `mq_val`, the rule of
PLAN §5.4, one step outward at an edge, disclosed), the CoT-KD recipe fixed, three seeds at each pick, identical examples,
traces, filters, optimiser policy and precision. The tie-break the clinical work used (the M1-type P2C fraction-positive) is
saturated on this task (0.95–1.00 on both development batches), so ties within the measured band go to the smaller λ. `mq_eval`
is opened once.

**B2 — the evidence-pair test `EF-MQ`.** For a base question, a one-sentence edit of the relation the question asks, in the bridge
passage, so that the chain lands on a different final answer B whose own passage is present; four conditions — original,
answer-changing, irrelevant edit, meaning-preserving control. Drafted with AI assistance and adjudicated by the author on named
fields (the original chain supports A; the flipped chain supports B; the old chain is no longer supported; unrelated evidence
coherent; the controls preserve the answer); automated alias and support searches are screening aids. Masks: one sham window per
case, the same passage and start in every condition, cut to exact evidence-token parity, in a passage naming neither A, B, a hop
answer nor a term the edit introduced. **Conventions the author fixed on 2026-10-24:** a base is skipped if any other sentence
still supports the old asked relation (an unrelated leftover mention does not count); the answer must be a different referent from
the edited bridge entity, reached through the unchanged downstream relation (an edit that writes the answer straight into the
passage is a labelled diagnostic, not the test); "city" means any named populated locality; irrelevant-edit controls are labelled
as factual edits or paraphrases. The pilot is `EF-MQ-dev2` on training bases; the final `EF-MQ` screens every eligible two-hop base
of `mq_pairs` in a frozen order and is frozen by hash before any model output on it.

**B2 — the causal half.** The operator chosen by the MuSiQue teacher's own calibration on the pilot pairs, applied to the teacher
and to the seed-0 MISTILL / CoT-KD pair under HF generation on `EF-MQ`: clean, token-matched sham on the nominated heads, the
evidence keys masked (target), and matched random draws; the clean advantage, the sham and target effects and the interaction
are read on the same checkpoints, cases and configuration (checkpoint-specific by design).

**B1 — the operator comparison.** On the development cases, the teacher first and then the pair: the decode-only evidence-key
mask (A1's), the prefill-inclusive mask with the cache rebuilt per arm, and matched random heads; component mean-ablation is not
an operator for a student claim (B0: it destroys validity at k = 40). A calibration verdict (CALIBRATED / NONSPECIFIC /
INCONCLUSIVE / NOT CALIBRATED) on numeric criteria written before the read decides whether a student claim is possible; the
follow-up on EF-conf uses the one locked operator and head rule.

## 3. Baselines and comparators, and why these

| comparator | role | why |
|---|---|---|
| CoT-KD on the MuSiQue traces (`vanilla_mq`, 3 seeds) | the primary reference for recovery, task and behaviour | the paper's decisive comparison at matched precision, data and selection access |
| frozen random pool 0, same terms and head count, its own pick (3 seeds) | the selected-configuration comparison (secondary) | tuned under the same protocol; isolates nothing about within-layer choice and does not gate the functional claim |
| untrained Qwen3-4B | context row; the tie-band and validity-floor measurements | the starting capability on the task |
| teacher Qwen3-14B | the task's characterization; the first causal read; the operator's calibration | the dependency is shown in teacher and student separately; no identical-head requirement |
| A1's bf16 pair and the teacher on the clinical cases | B1's operator comparison and follow-up | the same checkpoints and population the decode-only result was read on |

Sham masks, matched random heads and matched random sets are the intervention controls; HF clean and sham baselines are
regenerated under the same settings as every intervened run, and the HF / vLLM clean offset is measured on the new task
rather than assumed.

## 4. Metrics — what each usually does, and what it tells us here

The sign convention is fixed (PLAN §1.1) and every column below uses these names.

- **Native answer F1 / EM** (official MuSiQue semantics; every question in the denominator, failures scored 0) — the task
  gate: MISTILL − CoT-KD paired per question over three seeds against a noninferiority boundary −margin fixed at the lock
  (the lower bound is compared with −margin, not with 0).
- **Own-heads P2 recovery at k = 40** (the answer-emission event, by the author's decision of 2026-10-24 under the answer-event-only
  adaptation; P2C recovery secondary; final at the lock) on independently located student heads (`HD-S-<arm>` on `mq_rank`), the exact
  token-event effect with raw clean / corrupted / patched margins beside the normalised value — the primary recovery readout
  (DT-001's instrument through the adapter); **mean within-question paired difference averaged over the three seed pairs**
  as the single primary estimand, the median secondary, a bootstrap over base-question groups conditional on the observed
  checkpoints, per-seed estimates listed.
- **Paired correctness P** = Pr(A on the original ∧ B on the flip) — the primary behavioural endpoint of the pair test: it
  requires adoption of the newly supported answer, which D does not (D rises when A merely disappears). **D** (A1's
  directional statistic), B-only adoption, both / neither / invalid rates, irrelevant-edit and control stability are reported
  beside it.
- **E_D,m = D_sham − D_target, E_P,m = P_sham − P_target** — the causal criterion per checkpoint: positive means the target
  intervention harms the behaviour more than the sham; **E^rand = score_random − score_target > 0** is the separate
  specificity contrast against the mean over the matched random draws.
- **L_P = E_P,MISTILL − E_P,CoT** (and L_D) — the pathway-to-benefit interaction, read only inside the conjunction with the
  clean advantage on the same seed-0 HF runs, the teacher's and MISTILL's own target effects, and the specificity contrast; a
  positive L_P alone establishes none of these.
- **Verdict fields per family** — direction (positive / unresolved / negative vs 0, the detectable δ stated), magnitude
  (equivalence met / not met within ±δ_eq), task gate (noninferiority established / not), hierarchy (confirmatory /
  descriptive); "improvement not established" is never summarised as "no transfer".
- **Coverage** — whole-question event coverage and extraction failures of the adapter; valid-generation coverage per arm;
  own-trace eligibility; the mechanism subset reported beside the full behavioural denominator.
- **Target component statistics** (region mass, |c|, m·c, bucket entropy) — recorded as context for the new task, never a
  gate and never a causal explanation.

## 5. Results

Rewritten top to bottom as each workstream lands (host-clock dates). Nothing here is in the paper; §6 is the draft the author
reviews. Every number reproduces from the artifact and reader named beside it (`scripts/dt004/README.md`); all development
numbers are development diagnostics, not claims.

### 5.1 B0 — audits and inventory (Stage 1, closed 2026-10-23 ≈ 02:10 ET; memo B0; CPU only)

- **A1 pass 2, read as stored** (19 development cases, decode regime, N 4, one random draw; patient-clustered 95 % intervals): on the
  teacher, the top-40 evidence read is specific beyond a layer-matched random set (ΔD target − randheads +0.125 [+0.016, +0.234], 16
  cases) and against the sham its interval touches 0 (+0.092 [−0.007, +0.197]). Mean-ablating a student's top-40 at every position
  destroys validity (≥ 95 % invalid generations on both students), so every-position necessity is not an operator for a student
  dependency claim at k = 40; student top-40 target − sham is unresolved at n = 19 (detectable δ ≈ 0.13). Draws 1–2 of the random
  controls and any prefill-regime slot were never generated (`REBUTTAL/B0/pass2/`).
- **Two provenance defects fixed.** Inference random draws were seeded by a key suffix shared across sets (one stream for every
  set and run); draw protocol 2 seeds by a hash of the full key, records the protocol, and refuses to resume a directory with a
  different configuration. Every A1 read is unchanged (verified by rerun); within-set contrasts stand as measured. A2's training
  pool 0 rebuilds to identical identities and weights across seeds and λ for every run after 2026-10-08; the September random-pool
  runs are not recoverable and are not claimed (`REBUTTAL/B0/a2_pools.json`).
- **Inventory:** 84 rows (checkpoints, head sets, reference means, evidence sets) agree on count, bytes and hashes on both clusters;
  five differences explained (`REBUTTAL/B0/inventory_compare.md`). **Split:** §1. **Novelty matrix:** paper repo
  `reviews/results/B0-novelty-matrix.md`. The DT-002 record is audited in this repo only (`PLAN/DT-002-QWQ.md` §9); it is outside
  the paper by the author's decision.

### 5.2 B2 — the adapter, the event audit and the development gate (Stages 2–3)

**Stage 2 (closed 2026-10-23 ≈ 03:20 ET).** The task registry keeps the ICD path behaviour-identical (regression test) and adds
MuSiQue; one complete QA path ran on a synthetic fixture; a 10-question teacher smoke on AICR read by content (memo B2 §3.0;
`DT-004/smoke10/THROUGHPUT.md`): every trace closed and parsed, median 472 generated tokens, EM 0.40 / F1 0.60. Prompt v2 (one final
`Answer:` line) shortened answers from 6.1 to 2.5 words.

**First development batch** (100 questions, `dev_v1`; later found to be one component of the split, so it supports no grouped
interval): teacher EM 0.59 / F1 0.73; under adapter v1.3, `HD-MQ-dev` on 50 questions — P2 necessity +0.58 and knock-in +0.39 at
k = 40 against random +0.02, on 47 / 50 and 50 / 50 questions; P2C knock-in reached only 3 questions. An AI review (a second assistant; checked,
not the author's adjudication) found mask defects and the one-component prefix: adapter v1.4 (abstentions carry no events;
same-referent alternatives removed; clause and role filters), pairs-v2 masks and `order_v2` followed (memo B2 §3.2).

**`dev2`** (150 questions from 150 groups, adapter v1.4; AICR 1484739; memo B2 §3.4):

| measure | value |
|---|---|
| teacher EM / F1 (official) | 0.673 / 0.737 |
| base Qwen3-4B F1 / EM | 0.682 / 0.613 |
| questions with ≥ 1 final-line P2 / final-line P2C | 139 / 23 of 150 |
| `HD-MQ-dev2` P2 at k = 40 (60 questions, 54 with P2 events): necessity / knock-in vs random | +0.63 / +0.49 vs +0.02 / +0.02, 54 / 54 each |
| the same top-40 at final-line events only: necessity / knock-in vs random | +0.71 / +0.50 vs +0.00 / +0.01 (53 / 54, 54 / 54) |
| P2C contrast: significant heads (BH q 0.05) | 0 |
| base M1 at the final line, P2 / P2C | 0.986 (n 214) / 1.000 (n 32) — saturated |

The P2 ranking pooled 84 final-line and 112 trace-site events; re-ranked on final-line events only it keeps its top four heads and
33 of its top 40 (`HD-MQ-dev2/head_sets_contrast_final.json`, the set the author chose). Measured at final-line events with
final-line donors, the chosen set keeps its effect: necessity +0.70 vs random +0.00 (53 / 54 questions) and knock-in +0.44 vs +0.01
(54 / 54) at k = 40 (`HD-MQ-dev2-final/KNOCKIN.log`).

**The event audit** (100 sampled events, 25 per stratum; AI drafts by two assistants agreed on 96 / 100 validity calls;
the author adopted the second assistant's labels with four amendments, 2026-10-24; `REBUTTAL/B2/event_audit_dev2/READ.md`). An event is valid when it
is in answer role, is the decision point, and — for P2C — the alternative is a genuine exclusive competitor:

| stratum | valid | question-clustered 95 % interval |
|---|---|---|
| final-line P2 | 24 / 25 | [0.88, 1.00] |
| final-line P2C | 6 / 25 | [0.07, 0.45] |
| trace-site P2 | 1 / 25 | [0.00, 0.12] |
| trace-site P2C | 0 / 25 | [0.00, 0.00] |

**The development gate.** The full adapter did not pass: its contrastive event is rare (23 / 150 questions) and mostly invalid,
and the reasoning-site events are mostly copied facts and bridge entities. The plan's alternatives were EURLEX57K or a named
answer-event-only adaptation with its narrower claim; the author chose the adaptation (memo B2 §7, L1).

**`EF-MQ-dev2`** (memo B2 §3.3, §3.5–§3.6): from the 100 teacher-correct dev2 bases, a determinate, coherent one-sentence bridge
flip existed for 15 (all two-hop; 85 dispositioned with reasons, most for lack of a second-hop alternative). The author accepted
**11 pairs from 11 groups**; the four rejected are an edit that writes the answer into the passage (kept as a labelled diagnostic),
two with a surviving cue for the old relation, and one whose edit does not securely change the asked relation. Among the accepted,
the irrelevant edits are 5 factual and 6 paraphrases. At this yield (11 per 126 two-hop development questions) the 385 two-hop
`mq_pairs` bases project to about 34 accepted pairs (19–58: the yield's Wilson limits × 385 — a planning projection, not a
prediction interval).

### 5.3 B1 — the operator comparison and calibration (Stages 2–3)

The teacher ran on the 19 development cases under both regimes (clean, token-matched sham, target and three matched random draws on the
HD-002 P2C top-40 and on the named pair; both conditions; N 4; 1,672 generation files per regime; complete 2026-10-24 04:09; memo B1 §2–§5;
`REBUTTAL/B1/read/dev_teacher.md`). Read against the bands written before any output (patient-clustered 95 % intervals, n = 19):

| teacher, top-40 | prefill-inclusive mask (the verdict) | decode-only mask (A1's operator) |
|---|---|---|
| E_D = D_sham − D_target | −0.013 [−0.105, +0.072] | +0.086 [−0.013, +0.184] |
| E_D^rand = D_random − D_target (3 draws) | +0.015 [−0.050, +0.079] | **+0.099 [+0.037, +0.160]** |
| sham and validity bands | met | met |
| development verdict | **not CALIBRATED** (band (v) splits: INCONCLUSIVE on the sham contrast, NOT CALIBRATED on the random one) | INCONCLUSIVE |

Masking the evidence keys during prompt processing as well did not strengthen the decode operator's effect; it removed its specificity
against random heads. With no operator calibrated on the teacher, no student claim is possible from B1 and the EF-conf follow-up is not
triggered; B1 contributes an instrument-boundary statement with its precision. The author decided both open points on 2026-10-24: NOT
CALIBRATED takes precedence over INCONCLUSIVE, and the bf16 pair is not run.

### 5.4 The lock (Stage 4, 2026-10-24)

The author decided every lock-brief item (memo B2 §7) and approved §1b after two review rounds; memo B2 §1b and memo B1 §1b were written
once (paper commit 8c60508, tag `dt004-lock`) and `DT-004/LOCK.json` (full digests of every fixed input and named script, the 2,000 training
ids, the 385 screening bases, the decisions) was written and verified. **The locked B2 design:** the answer-event-only adaptation; CoT-KD,
MISTILL and one random pool on A2's bf16 recipe, λ ∈ {0.03, 0.1, 0.3} with at most one outward cell, three seeds at the picks; selection on all
1,203 `mq_val` questions (valid-answer floor 0.95; the smallest λ within 0.017 of the best); a fixed sequence — (1) own-heads final-line P2
recovery, MISTILL − CoT-KD, on common support with a group bootstrap (lower bound > 0), (2) the task gate on all 1,610 `mq_eval` questions
(lower bound > −0.02, an explicit tolerated loss), (3) G_P,clean on the final evidence pairs (lower bound > 0), (4) the causal route — the last
only after the teacher passes the calibration bands on the final pairs with the prefill-inclusive mask, each student then measured with its
own heads; magnitude bounds ±0.03 (recovery) and ±0.10 (paired correctness) reported only as "bounded within". **B1:** the prefill-inclusive
operator NOT CALIBRATED with both readings retained (the precedence resolved after the read); no student claim; the bf16 pair not run.

### 5.5 B2 — characterization, training, selection and evaluation (Stages 5–7)

**Teacher traces (Stage 5; `TR-011-*`, vLLM, the locked decoding).** Qwen3-14B's exact match on its own traces: 0.569 on the 2,000 training
questions, 0.431 on the 102 ranking questions, 0.608 on the 1,203 selection questions, 0.506 on the 385 original questions of the pair
screening (the declared eligibility exception; no edited question was generated before the freeze).

**Head rankings (`HD-MQ` teacher, `HD-MQ-base` untrained student; all 102 `mq_rank` questions, teacher-forced on the teacher's traces).**
90 of the 102 questions carry a final-line answer event. Both rankings pass their contrast calibration (the attribution's null split-half check — this characterizes the answer event; it is not the evidence-mask teacher gate, which comes at Stage 8). At final-line events the teacher's top-40 heads are
necessary (the knock-in readout's necessity effect +0.72 vs +0.02 for random heads, 90 / 90 questions) and sufficient in part
(knock-in +0.35 vs +0.01, 66 / 72 questions above the range gate; `KNOCKIN_final.log`); the untrained student's top-40: +0.90 vs +0.03 (89 / 90)
and +0.28 vs +0.01 (62 / 73). So the answer-emission event has a located head set in both models before any distillation.

**Pools and targets.** MISTILL's pool is the untrained student's final-line top-40 with the HD weight profile; RandHeads pool 0 keeps the
weights and redraws the heads (`pool_seed` 0); both are serialised and enforced by the trainer. Logit targets cover all 2,000 training
questions; final-line mechanism targets cover 1,919. The other 81 have no final-line event under the frozen adapter — 70 traces end in an
abstention ("the passages do not say"), which the adapter excludes from mechanism events by design, and in 11 the adapter locates no answer
event on the final line. Those 81 stay in every arm's training set and receive the CoT-KD loss only, so the three arms train on the same
2,000 questions in the same order and differ only in the objective (memo B2 §1b §5).

**Training and selection (Stage 6; AICR RTX Pro 6000, bf16, lr 1e-5, global batch 8, two epochs over the 2,000 locked questions; MISTILL λ 0.03
s0 on a Runpod RTX PRO 6000 of the same type).** The mechanism arm leaks GPU memory within a process (≈ 0.7 GiB per step for the 17-layer HD
pool, ≈ 1.0 for the 28-layer random pool; a defect first met in DT-001), so every mechanism cell ran as a chain of short exact-resume
segments — the launcher's own checkpoint-and-resume, no code change — with the resumed losses tracking an uninterrupted run within ±0.3 %.
Fifteen cells in all — the thirteen planned (CoT-KD ×3; MISTILL and RandHeads at λ 0.03 / 0.1 / 0.3 at seed 0, then seeds 1–2 at the pick) plus the two outward λ 0.01 cells; every evaluation accepted only after a per-question check (all 1,203 selection questions generated once by vLLM at the locked
seeds, no fallback). Selection on `mq_val` by the pinned rule: MISTILL's λ 0.01 / 0.03 / 0.1 / 0.3 scored F1 0.643 / 0.644 / 0.656 / 0.649, all
within the 0.017 band, so the smallest λ was taken, **0.01** (λ 0.01 is the one pre-registered outward step from the grid's edge). RandHeads:
0.641 / 0.639 / 0.622 / 0.612, with λ 0.1 and 0.3 below the 0.95 validity floor — their students generate much longer and hit the token cap
(5.7–7.8 %) — so again **λ 0.01**. Seeds 1 and 2 at both picks; the configurations of every compared pair are identical outside the arm's own
keys, the student pools byte-identical to the frozen files.

**The native task (step 2 of the fixed sequence; `mq_eval`, all 1,610 reserved questions, every one in the denominator; one card type for all
ten evaluations).** Official answer F1: base 0.547; CoT-KD 0.550 / 0.536 / 0.531; MISTILL 0.541 / 0.526 / 0.545; RandHeads 0.533 / 0.526 /
0.540 (valid ≥ 0.993). **MISTILL − CoT-KD −0.002 [−0.011, +0.007]** over 1,610 questions in 398 groups (three seed pairs; group bootstrap) —
the lower bound clears the tolerated loss of −0.02: **noninferiority established**; MISTILL − RandHeads +0.004 [−0.005, +0.014]. The same model
evaluated on an RTX Pro 6000 and on an A100 differs by up to ±0.014 F1 (about 80 % of per-question answers identical), the size of the arm
contrasts, which is why all ten evaluations share one card. Two epochs of distillation leave the native score where the untrained student's
is.

**Recovery (step 1; each student's own final-line top-40, located by the same attribution on the 102 ranking questions, knock-in at k = 40
at final-line events).** Every trained student's own set is recoverable — mean own-heads recovery 0.42–0.45 (CoT-KD, MISTILL) and 0.51–0.52
(RandHeads) against the untrained student's 0.28 — but the arms do not differ: **MISTILL − CoT-KD −0.002 [−0.025, +0.019]** on the 73
questions (41 groups) in common support (per seed pair +0.007, −0.010, −0.002; note-clustered group bootstrap). The criterion (lower bound > 0)
is not met and the interval lies within the declared ±0.03: **no detectable recovery transfer, bounded within ±0.03.** The secondary contrast
is negative — **MISTILL − RandHeads −0.068 [−0.103, −0.035]**, every seed pair below zero: the student trained against a random, layer-broader
head pool has the *more* recoverable own final-line set. We report this; we do not offer an explanation for it.

**Behaviour (step 3; the 16 frozen evidence pairs in 11 groups, four conditions × four samples, vLLM).** Paired correctness P (A on the
original and B on the flip, sample-paired): base 0.781; CoT-KD 0.672 / 0.719 / 0.656; MISTILL 0.703 / 0.703 / 0.719; RandHeads 0.672 / 0.703 /
0.672; no invalid answers; irrelevant-edit stability 0.88–0.97. **G_P,clean = MISTILL − CoT-KD +0.026 [−0.013, +0.050]**, unresolved and within
the declared ±0.10; vs RandHeads +0.026 [−0.021, +0.071]. As the lock anticipated for an attained cohort of 16 pairs (the planning projection
was ≈ 34), the interval cannot resolve differences of this size. Every trained checkpoint's P is below the untrained student's — a descriptive
remark, not a tested claim.

### 5.6 The causal half (Stage 8)

**Teacher gate on the frozen cohort** (Qwen3-14B; the prefill-inclusive evidence-key mask over its frozen final-line top-40; clean / sham /
target / three layer-matched random draws; N 4; 1,536 slots on a 2× H100 node in 36 minutes; read by the locked reader, group-clustered):
clean P 0.917 [0.826, 1.000]; **E_P = P_sham − P_target +0.110 [0.000, 0.273]**; **E_P^rand +0.087 [−0.025, +0.253]**; sham band 0.023 and
validity met; detectable δ ≈ 0.19–0.20 against δ₀ = 0.10. **INCONCLUSIVE** on both contrasts — the same picture, at the same sign, as the
development pilot. Under the lock's gate rule the teacher is not CALIBRATED, so **no student causal run was made** and no student causal
claim exists for MuSiQue; the route closes as an instrument-boundary statement with its precision, as B1's did on the clinical task: masking
the audited bridge-evidence keys moves the teacher's paired correctness by about a tenth in the expected direction on this cohort, with an
interval that includes zero.

## 6. What the paper should say — the author's decision of 2026-10-26 (scope framing)

*Merged 2026-10-27 after the author's review of the staged diff (the final assessment of 2026-10-26 and the staged-integration review); numbers reached the manuscript only through the pipeline (`run5`, 14,948 numbers reproduced by presubmit).*
The author's assessment (`stamp/review simulation/dt004_final_assessment_2026-10-26.md`) set the framing: **scope, not an explained
boundary** — a compact, accurately scoped negative extension (one Limitations passage and one appendix), with the CoT-KD comparison and the
unfavourable random-pool comparison reported together, the clinical characterization and A1–A4 left central, no abstract or §4 change, and no
new explanatory contribution. Two corrections to the earlier draft of this section are adopted: MuSiQue tested the **answer-emission (P2)**
adaptation after the contrastive event failed the development audit, while the clinical headline concerns **contrastive (P2C)** recovery, so
"the clinical mechanism does not transfer" is too strong — the supported statement is that this declared adaptation did not detect the
recovery advantage; and "task held" / "without harm" become "met the prespecified 0.02-F1 noninferiority criterion", with the task
comparison keeping its descriptive status after the primary recovery step failed.

**The Limitations sentence (as merged; the author's page-budget replacements of the evidence-flip and mention-order passages paid for it).**
"On MuSiQue-Ans, a preregistered answer-emission adaptation did not detect a recovery advantage over Vanilla CoT-KD (−0.002 [−0.025, +0.019];
73 questions / 41 groups), the selected random-head configuration recovered more, and no student causal claim is made there (Appendix O)."
The RandHeads contrast (−0.068 [−0.103, −0.035]; 71 / 41), the task gate (the numerical −0.02-F1 noninferiority criterion met, −0.002
[−0.011, +0.007]; 1,610 / 398, descriptive after step 1), the behaviour test (unresolved, +0.026 [−0.013, +0.050]; 16 pairs / 11 groups)
and the inconclusive teacher gate (clean P 0.917 equal-group recorded, 0.891 equal-pair) are in the appendix, not the main text.

**The appendix (App. O, `app:musique`; three generated tables).** The adaptation and how it differs from the clinical event (teacher final-line events as targets; teacher-forced evaluation; a declared extension, not a matched replication); the locked splits, selection record and cell accounting (15
cells: 13 planned + the two outward λ 0.01 cells); coverage; the four reads with both counts and intervals; the per-arm F1 / P table; the
teacher-gate table in the recorded equal-group weighting with the equal-pair sensitivity labelled beside it; the cross-card note; run
accounting. The development chronology stays in the experimental record (this walkthrough, the plan, the logbook, memo B2).

**Not said:** that MuSiQue "fails" (the instrument transfers; the native criterion is met); that the random pool's advantage is understood
(one frozen pool; a hypothesis about layer coverage, untested); that behaviour is unchanged (unresolved); that generality is established or
refuted beyond this declared adaptation.

## 7. Reproducing

`source slurm/site-aicr.sh`; `A=$MISTILL_DURABLE/artifacts`; `B=$A/REBUTTAL/B2`; CPU steps under `srun -p cpu`.

```bash
# development batches (render -> traces -> pack -> HD-MQ-dev[2] -> base eval + M1 -> audit export)
sbatch -p rtx-devel -t 04:00:00 --export=ALL,DEV_TAG=dev2,ORDER_KEY=dev_v2,N_DEV=150,N_RANK=60 scripts/dt004/dt004_dev.sbatch
# the event audit read (canonical sheet, question-clustered bootstrap)
python scripts/dt004/event_audit_read.py --audit $B/event_audit_dev2 --md $B/event_audit_dev2/READ.md --cluster example_id
# the final-line ranking and the pooled set's interventions at final-line events
python scripts/read_attribution.py --contrast --run-dir $A/HD-MQ-dev2 --site final --out $A/HD-MQ-dev2/head_sets_contrast_final.json
python scripts/read_knockin.py --run-dir $A/HD-MQ-dev2 --site final
# the final-line set's own necessity / knock-in (GPU)
sbatch -p rtx-devel -t 01:00:00 --export=ALL,DEV_TAG=dev2,SITE=final,N_RANK=60 scripts/dt004/dt004_knockin_site.sbatch
# the MuSiQue teacher calibration (both regimes; claim workers)
sbatch -p rtx-batch -t 06:00:00 --export=ALL,REGIME=prefill,STOP=20000,CLAIM=1,SLOT_ORDER=reverse scripts/dt004/dt004_calibrate.sbatch
# B1 teacher (both regimes)
sbatch -p rtx-batch -t 24:00:00 --export=ALL,REGIME=decode,STOP=84600,CLAIM=1,SLOT_ORDER=reverse scripts/dt004/dt004_b1_teacher.sbatch
# Stage 5: traces of the locked sets, the two rankings, pools, targets, the no-event list, the artifacts lock
for s in train2k rank val pairs; do sbatch -p rtx-batch -t 06:00:00 -J dt004tr_$s --export=ALL,SET=$s scripts/dt004/dt004_traces.sbatch; done
for w in teacher student; do sbatch -p rtx-batch -t 08:00:00 -J dt004rk_$w --export=ALL,WHO=$w scripts/dt004/dt004_rank.sbatch; done
python scripts/dt004/dt004_pools.py --head-sets $A/HD-MQ-base/head_sets_contrast_final.json --model $D/models/Qwen3-4B --out $A/DT-004/pools
for k in logit mech; do for i in 0 1 2 3; do sbatch -p rtx-batch -t 06:00:00 -J dt004tg_${k}_$i --export=ALL,KIND=$k,SHARD=$i/4 scripts/dt004/dt004_targets.sbatch; done; done
python scripts/dt004/mech_no_events.py --data $D/data/musique/mq_train2k --traces $A/TR-011-train2k --mech-dir $A/DT-004/targets_mq_mech --model $D/models/Qwen3-14B
python scripts/dt004/dt004_artifacts_lock.py --durable $D && python scripts/dt004/dt004_artifacts_lock.py --durable $D --verify
# Stage 6: one cell (train, then the mq_val evaluation); the selection per family
sbatch -p rtx-batch -J dt004tr_mech_l0.1_s0 --export=ALL,ARM=mech,LAM=0.1,SEED=0 scripts/dt004/dt004_train.sbatch
python scripts/select_lambda.py --eval-dir $A/DT-004/eval --task musique --family mech_mq --tie-rule smaller --tie 0.017 --valid-floor 0.95
```
