<!-- Plan for DT-004, the generality campaign of the DISTILLATION half (approved 2026-10-23, revision 3 after two plan reviews): a public multi-hop QA task (MuSiQue-Ans) with the full distillation comparison (B2); a calibrated prefill-inclusive causal operator on the clinical evidence-flip population (B1); read-only audits of what is already stored (B0); a bounded outside-lineage feasibility screen (B3); the integration under the user's review (B4). Rewritten to current state after each stage; the status block is refreshed while jobs run. Siblings: WALKTHROUGH/DISTILLATION-GENERALITY.md (the paper-facing account), LOGBOOK.md (run records, decisions), scripts/dt004/README.md (launchers and readers). §1 records the scientific aims (fixed at Stage 0) and the PROVISIONAL definitions that the Stage-4 lock freezes into the memos' §1b; after the lock §1b is never edited and results go into §7 against it. This file holds the scientific plan only. -->

# DT-004 — generality and functional meaning: does event-local distillation travel to a public multi-hop QA task, and does a calibrated operator connect recovery to evidence use?

> **Status (2026-10-27 00:39 ET): Stage 9 MERGED — the author approved the staged diff (stamp `main` 0b3ad5a, tag `iclr2027-discussion-20261027`);
> the anonymized release re-synced (tag `iclr2027-revision` at the anonymized head 3ad7d72; the Anonymous GitHub mirror refresh is the author's
> step); presubmit 25 PASS / 3 WARN / 0 FAIL; Stage 10 CLOSED 00:49 ET — final two-sided audit 54 / 54 equal. CAMPAIGN CLOSED.** What entered the paper, through `run5` of the
> numbers pipeline (14,948 numbers reproduced): one Limitations sentence; App. O (`app:musique`; the result index becomes P) with the three
> generated tables; a claims-table row and the Scope row; R-D37–R-D40; the AI-use and reproducibility statements; `RESULTS_INDEX.md`. No abstract
> or §4 change; no student causal claim. The fixed sequence, read by the pinned readers against §1b (memo B2 §3.12–3.16): **(1) recovery**
> MISTILL − CoT-KD **−0.002 [−0.025, +0.019]** on 73 questions / 41 groups — not met, bounded within ±0.03 (MISTILL − RandHeads −0.068
> [−0.103, −0.035]: the selected random-head configuration recovers more); **(2) task gate** −0.002 [−0.011, +0.007] on 1,610 / 398 groups —
> the numerical −0.02-F1 noninferiority criterion met, descriptive after step 1 (all ten `mq_eval` on one card type; the RTX-vs-A100 card
> effect, ±0.014, matches the arm contrasts' size); **(3) behaviour** G_P,clean +0.026 [−0.013, +0.050] on 16 pairs / 11 groups — unresolved,
> within ±0.10; **(4) causal** teacher gate INCONCLUSIVE (clean P 0.917 [0.826, 1.000] equal-group recorded; 0.891 equal-pair) → no student run.
> Every trained student's own final-line set is recoverable (0.418–0.523 vs the untrained 0.28). Outcome: a **bounded null on recovery
> transfer** under a declared answer-emission adaptation — not a matched replication of the clinical P2C result. Selection: both families
> λ 0.01 (pinned selector on recorded views). Nothing running anywhere.
> Stage 4 locked (memo B2 / B1 §1b, paper commit 8c60508, tag `dt004-lock`; `DT-004/LOCK.json` sha256 a7161218…). Stage 5: every teacher trace set (train 2,000 EM 0.569; rank 102 EM 0.431; val 1,203 EM 0.608;
> the 385 `mq_pairs` originals EM 0.506); `HD-MQ` / `HD-MQ-base` (final-line top-40 knock-in +0.35 / +0.28 vs random +0.01;
> answer-event characterization: the attribution contrast's null split-half calibration PASS — not the evidence-mask teacher gate, which is Stage 8); the two pools serialised; logit targets for all 2,000 training questions, final-site mech targets for 1,919 — the other 81 have no
> final-site event under the frozen adapter (70 abstentions, 11 with no locatable final-line event), listed in `no_events.json` and kept in
> every mech arm on L_CoT only, so all arms train on the same 2,000 locked ids in the same order (memo B2 §1b §5 "identical examples");
> **`DT-004/ARTIFACTS.lock.json` written and verified** (sha256 18172a19…; rankings, pools, targets, traces, 34 code files at 826bd10;
> copy in `PLAN/locks/`; both clusters). `EF-MQ` frozen: 16 pairs from 11 groups. B1: the prefill operator NOT CALIBRATED (both readings
> retained), no student claim. Next: the seed-0 `mq_val` reads → the picks (`select_lambda --tie-rule smaller --tie 0.017 --valid-floor
> 0.95`, at most one outward cell per family) → seeds 1, 2 at the picks; every training's loss trajectory read.

## Context

DT-003 closed on 2026-10-22 (paper repo `main` 88a6f32, tag `iclr2027-discussion-20261022`). The paper now carries the
clinical characterization (replicated in a second reasoner of the same lineage), the own-heads recovery result for the
student (A3: pooled +0.030 [+0.023, +0.037] over three fp32 seed pairs; A2: +0.065 [+0.053, +0.077] over a matched random
configuration), and the evidence-flip test on a fresh clinical cohort, which was tested and not detected (A1: pooled ΔD
+0.019 [−0.023, +0.061]; L −0.038 [−0.121, +0.045]). The manuscript-focused extension plan of 2026-10-22 (paper repo,
`review simulation/`) narrows the next campaign to one organising question and two gaps:

> **When does supervising causally identified decision events transfer a useful dependency, and when does it transfer
> recoverability without that behavioural consequence?**

1. **Generality.** Every trained-transfer result is on one clinical coding task → **B2**, the same distillation comparison
   on a public, inspectable multi-hop QA task (MuSiQue-Ans, passage-grounded), with a separately named derivative
   evidence-pair test of whether the student adopts the newly supported answer when a necessary bridge changes.
2. **The recovery-vs-behaviour boundary.** A1's operator masked the evidence keys during decoding only, after a clean
   prefill → **B1**, a prefill-inclusive operator with its cache rebuilt, calibrated on the teacher before any student claim,
   then applied to the A1 population as a follow-up analysis. **B0** reads what is already stored before anything is
   regenerated; **B3** screens an outside-Qwen teacher for feasibility; **B4** integrates under the user's review.

Three links are kept separate throughout: teacher structure → supervision target; supervision → student recovery; student
recovery → evidence-dependent behaviour. The paper is strongest on the first two; B1 and B2 address the third.

## 0. What DT-003, the stored artifacts and the plan reviews hand over

- **Checkpoints.** The bf16 pair `Qwen3-4B__mech__s{0,1,2}` vs `Qwen3-4B__vanilla_bf16__s{0,1,2}` (A1's primary pair; the
  causal half used seed 0); the selected fp32 pair `Qwen3-4B__mech_fp32_l0.01__s{0,1,2}` vs `Qwen3-4B__vanilla__s{0,1,2}`
  (DT-000 / DT-001 runs); A2's picks `mech_l0.03__s{0,1,2}`, `mech_randheads_pool0_l0.3__s{0,1,2}`. All under
  `DT-000|DT-001/runs/<arm>/final` on both clusters.
- **Evidence-flip material.** The 19 accepted development cases (`REBUTTAL/A1/pilot_dev30_au2`, sets `ef_pilot30a2_*`) with
  the pass-2 development outputs `hf/<arm>/{clean, named, top40 × sham, target, necessity, randheads_d0, randsets_d0}` for the
  teacher, `mech__s0` and `vanilla_bf16__s0` — never written up (§1.4); the reference means `ref_means/<arm>.pt`; EF-conf
  (33 accepted cases, `REBUTTAL/A1/efconf`, sets `ef_conf_*`, frozen ledger) with its decode-operator outputs.
- **The runner.** `scripts/rebuttal/ef_intervene_generate.py` already implements `--regime prefill` (the key mask applied to
  the prompt's own queries during a chunked prefill, the cache rebuilt per arm; `src/mistill/keymask.py`, checked by
  `tests/test_ef_intervene.py` tests 2–3), the same-layer `randheads` substitutes, and the mean-ablation `necessity` /
  `randsets` arms. B1 runs it; it does not rebuild it.
- **The instrument, hard-wired to ICD.** Prompts, buckets, events (P1 chapter letter, P2 later characters, P2C sibling
  divergence), regions, the parser, the donor rule, the locus suffix, the generation probe, the read-side categories and
  `data/mimic4/` in seven launchers (§5.1). There is no task abstraction; B2 adds one.
- **DT-002.** A seed-0 distillation record with QwQ-32B (branch B; `PLAN/DT-002-QWQ.md`) — out of the paper by the user's
  decision of 2026-10-14; audited in B0 for what it rules out, nothing more (U2).
- **Two plan reviews (2026-10-23, paper repo `review simulation/dt004_plan_review_2026-10-23.md`)** whose corrections are
  built into §1–§6 and listed in §9.

## 1. Questions and readings — aims fixed at Stage 0; definitions locked 2026-10-24 in memo B2 §1b / B1 §1b (where this section differs, §1b governs)

### 1.1 Quantities (the sign convention is fixed)

For a base case with validated answers A (original) and B (flip), parse the final answer; v = +1 A-only, −1 B-only, 0 both /
neither / invalid; average decoding repetitions within case.

```text
D_m        = mean_cases[(mean v_original − mean v_flipped) / 2]        (A1's directional statistic)
P_m        = Pr(answer A on the original ∧ answer B on the flip)       (paired correctness; estimator declared at the lock)
G_D,clean  = D_MISTILL,clean − D_CoT,clean      G_P,clean  = P_MISTILL,clean − P_CoT,clean
E_D,m      = D_m,sham − D_m,target              E_P,m      = P_m,sham − P_m,target
E_D,m^rand = D_m,random − D_m,target            E_P,m^rand = P_m,random − P_m,target
             (random = the prespecified MEAN over the matched random draws; same endpoint, same cases)
L_D        = E_D,MISTILL − E_D,CoT              L_P        = E_P,MISTILL − E_P,CoT
```

Positive E means the target intervention harms the behaviour more than the sham. Specificity against the random control is
the separate contrast **E^rand > 0** with the declared interval criterion (the target harms more than the matched random
control on the same endpoint); it is never written as `E^rand < E`, which can pass when the random control harms more. Harm
relative to clean, if ever reported, is a separately named quantity (H_m = score_clean − score_target) and target harm is
then compared with random harm. Every memo, reader column and paper sentence uses these names; "target − sham" never
appears as a success criterion.

### 1.2 B2 — MuSiQue (memo `B2-musique.md`, paper repo `reviews/results/`) — Stages 2–8

| family | estimand (locked in memo B2 §1b; the bracketed notes record the decisions) | interval requirement |
|---|---|---|
| recovery (primary) | **mean within-question paired difference** of own-heads P2C recovery at k = 40 [**2026-10-24, L1 a: the event is the final-line P2 — own-heads P2 recovery is the primary; P2C secondary; formalised in §1b**] (student heads from `HD-S-<arm>` on `mq_rank`; exact token-event effect; raw clean / corrupted / patched margins beside the normalised value; `--min-range 1.0`), MISTILL(pick) − CoT-KD, **averaged over the three fixed seed pairs**; the median difference secondary; uncertainty by a bootstrap over **base-question groups** (shared support chains / source documents = one unit), conditional on the observed checkpoints; the per-seed estimates listed beside it as the seed-variability evidence it is, not a seed-robustness guarantee | lower bound > 0 |
| task (gate) | native answer F1 (official semantics: per-example unrounded, max over aliases separately for EM and F1, macro-average; EM beside), `mq_eval`, every question in the denominator, MISTILL − CoT-KD paired per question, three seeds; **noninferiority margin fixed at the lock from a task-specific justification or reported as a trade-off** — −0.02 is a planning value, not a validated margin | lower bound > −margin |
| selected-configuration comparison (secondary) | MISTILL(pick) − RandHeads pool-0(pick), the recovery estimand; **this measures selected-configuration performance, not the ranking in isolation**; a fixed-configuration contrast is not run unless the cost gate allows | lower bound > 0 |
| behaviour (primary) | G_P,clean on EF-MQ, three seeds, vLLM; beside it B-only adoption, D, irrelevant-edit and control stability, validity, native F1 on the pair originals | lower bound > 0 for a positive claim |
| causal (primary, checkpoint-specific) | L_P under the locked operator, **teacher + the seed-0 pair, HF backend**, with G_P,clean, G_P,sham, G_P,target **computed on the same seed-0 checkpoints, cases and HF configuration**; the HF-vs-vLLM clean offset measured on the new task; L_D beside it for A1 continuity | lower bound > 0 on the same runs, inside the seed-0 route conjunction below |

**Hierarchy (fixed-sequence).** The primary sequence is (1) recovery MISTILL vs CoT-KD → (2) the task noninferiority gate →
(3) G_P,clean (three seeds, vLLM) → (4) the seed-0 route conjunction. A later step is eligible for a confirmatory claim only
if every earlier step holds; every step's estimate and interval is reported regardless, labelled *descriptive* once an
earlier gate has failed. **MISTILL vs RandHeads sits outside the primary sequence** as a declared secondary test (recovery and
behaviour, the same interval criterion) supporting the separate claim "the selected ranked configuration beats the selected
random configuration"; it is neither a gate for nor a part of the functional claim.

**Verdict fields per family, recorded separately (they are not mutually exclusive states):**

| field | values | rule |
|---|---|---|
| direction | positive / unresolved / negative | the interval vs 0: excludes 0 above / includes 0 (the detectable δ at the achieved precision stated) / excludes 0 below |
| magnitude | equivalence met / not met | the interval lies within ±δ_eq (δ_eq fixed at the lock per family) |
| task gate | noninferiority established / not established | the lower bound vs the null boundary **−margin**, not 0 |
| hierarchy | confirmatory / descriptive | every earlier step of the primary sequence held / an earlier gate failed |

"Recovery improvement not established" (direction unresolved) is never summarised as "no transfer"; "small or null" needs
magnitude = equivalence met at adequate precision.

**Claims are conjunctions of fields:**

| claim | needs |
|---|---|
| behavioural benefit (three seeds) | recovery direction positive ∧ task gate established ∧ G_P,clean (vLLM, three seeds) direction positive — all confirmatory |
| **the nominated route contributes to the observed seed-0 HF advantage** (checkpoint-specific) | on the same HF seed-0 pair, cases and configuration: G_P,clean^HF,s0 positive ∧ teacher E_P > 0 ∧ **MISTILL E_P > 0** (each with the sham change and validity within the declared bands and E_P^rand > 0) ∧ L_P > 0 on those same runs — all with the declared interval criterion. If the HF clean advantage or the MISTILL dependency is not established, L_P and its components are reported without calling them evidence that the route explains a benefit |
| useful transferred dependency | both rows above |
| recovery transfers; behaviour unresolved | recovery positive ∧ (G_P,clean or the route conjunction unresolved, δ stated) |
| recovery improvement not established | recovery direction unresolved (δ stated) or negative; the target component statistics shown as context |
| selected ranked configuration beats the selected random one (secondary) | MISTILL vs RandHeads recovery (and behaviour) direction positive |
| adapter failed its development gate | the Stage-3 pass condition not met → recorded screen; EURLEX57K, or a named answer-event-only adaptation with its narrower claim; never described as a replication of ICD chapter organisation |

**Fixed aims.** Qwen3-14B → Qwen3-4B; the existing two-term objective (`attn,inter`, `znote`, k = 40) with a declared adapter,
no new loss; CoT-KD on identical examples, traces, filters, optimiser policy and precision (bf16 as A2; `config.json`
diffed); three paired seeds; one frozen random pool (three if the cost gate allows); human support labels and the question
decomposition used for evaluation only; all generation failures in the behavioural denominator; own-trace eligibility
reported as coverage; raw margins, common-support checks and coverage preserved.

### 1.3 B1 — the clinical operator (memo `B1-clinical-boundary.md`) — Stages 2, 3, 8

| operator (all in `ef_intervene_generate.py`) | question | control |
|---|---|---|
| `--regime decode` evidence-key mask (A1's) | continued direct reading after a clean prefill | A1's same-head token-matched sham |
| **`--regime prefill`** evidence-key mask, chunked masked prefill, cache rebuilt per arm | the same route when access is also blocked during prompt processing | the same sham under the same regime; `randheads` same-layer substitutes |
| `necessity` mean-ablation vs `randsets` | set-level contribution beyond generic disruption | size- and layer-matched random sets |
| same-condition restoration (conditional) | does restoring the clean signal rescue behaviour | irrelevant donor; a donor that cannot inject the answer |

**Calibration on the teacher**, development cases (19), N fixed at Stage 2, **numeric criteria written before the read**:
CALIBRATED if E_D,prefill > 0 with an interval excluding 0, the sham-vs-clean change in D and the validity change within
declared bands, and **E_D^rand > 0** with the declared interval criterion (the target harms D more than the mean over the
matched random draws); NONSPECIFIC if target and sham (or random) both collapse validity or D beyond the band;
**INCONCLUSIVE** if the interval includes 0 and the detectable δ at n = 19 is above the planning effect (reported with
precision; never "the operator cannot detect a dependency"); NOT CALIBRATED otherwise. Only CALIBRATED unlocks a student
claim. Then one operator + one head-selection rule are locked → **follow-up analysis on EF-conf's 33 cases** (teacher,
`mech__s0`, `vanilla_bf16__s0`): E_D,prefill per arm, L_D,prefill with components, the 29-case sensitivity. Reading labelled
*follow-up on the A1 population* (its outputs under the decode operator are already known; it is not a fresh
confirmation). NOT CALIBRATED / NONSPECIFIC / INCONCLUSIVE → an instrument-boundary statement with precision; no mediation
claim.

**B1's verdict does not validate B2's operator.** B2 runs its own teacher calibration on the EF-MQ development pairs
(input-level answer sensitivity, matched sham / random with E_P^rand > 0, validity, the P readout) at Stage 3 with the
development head set (2026-10-24: the `HD-MQ-dev2` final-line P2 top-40, memo B2 §1.1a), and freezes its operator from that evidence; the two verdicts may differ. The verdict
attaches to the operator, k and the sham / random construction, not to the pilot head identities: the frozen set `HD-MQ`
replaces them at Stage 5, and the teacher's run on EF-MQ with the frozen set is read first at Stage 8 as a re-check before
any student read.

### 1.4 B0 and B3 — deliverables, not outcomes

**B0** (memo `B0-audits.md`; Stage 1; CPU): (a) the pass-2 contrasts read as stored (`necessity − randsets`, `randheads`;
`read_ef.py`), what they rule out and what was never read; (b) the DT-002 audit — the median paired contrast −0.011 against the
displayed means 0.864 / 0.879, 56 / 94, sign p 0.0024; task −0.015 [−0.038, +0.008]; the confounds (one seed pair, transferred
λ, capped longer traces, 377 vs 493 notes, D1 vs D1′ pools); what the D1′ gate did and did not test — **this repo only**;
(c) the inventory of checkpoints, sets and reference means on both clusters; (d) the two provenance defects of §5.5 with
their versioned fixes and a verified statement of whether any A1 read changes; (e) the novelty matrix (IIT, AIR, the
latent-CoT study, patching methodology), one page. **B3** (memo `B3-outside-lineage.md`; after Stages 5–8 are secure): hooks
no-op check, text-only run, trace / event yield on 10 shortlist notes → ELIGIBLE / NOT ELIGIBLE; nothing more in this
campaign.

## 2. Design decisions (aims; each with the alternative and why; the items once marked provisional were decided at the Stage-4 lock, memo §1b)

| id | decision | alternative not taken | why |
|---|---|---|---|
| E1 | Task = MuSiQue-Ans, passage-grounded (20 passages per question, 2–4 hops), native QA scoring; the derivative pair test `EF-MQ` is a separately named evaluation | EURLEX57K first | tests the evidence-use question directly on a public, inspectable task; EURLEX is the fallback at Stage 3 |
| E2 | Qwen3-14B → Qwen3-4B; the new-task student trained on new-task traces | zero-shot transfer of a clinical checkpoint | portability of the method, not of a checkpoint |
| E3 | The existing objective + an explicit task adapter; no new loss | counterfactual / interchange loss | a new loss is a new variant with its own matched-data controls |
| E4 | Arms CoT-KD, MISTILL, RandHeads pool-0 (+ base); three paired seeds; one pool (three if the cost gate allows; **L9 2026-10-24: one pool**, the comparison stated as conditional on it); boundary cells budgeted | five seeds / three pools mandatory | U1; counts frozen at the lock |
| E5 **locked** (adapter v1.4, d4b5ce8; v1.1, 2026-10-23: the FINAL answer line is the primary event site, reasoning mentions secondary; P2C only between same-type candidates; the final-line P2C reserved from the cap — `PLAN/DT-004-ADAPTER-SPEC.md` §6; v1.4 2026-10-23; **decided 2026-10-24 (L1 a, L2, L3): final-line P2 primary; P2C secondary under the exclusive-alternative convention (nested and unconstrained multi-valued relations ineligible); trace-site events diagnostics only, never in targets, ranking, calibration or selection; locks at §1b**) | QA decision events, initial development design: **P2** = the token at which the emitted final answer first diverges from the **answer-role candidate set** (a label-free rule: entities and values in answer role in the passages — titled entities, dates, quantities, phrases extracted by a declared heuristic — plus alternatives the trace names *as candidate answers*, not merely as mentions); **P2C** = the divergence token from an alternative the trace considered and rejected (a declared trace-role rule, audited as an actual alternative-answer decision, not a choice between two unrelated entities). Handling fixed in the adapter specification: shared first tokens (divergence at the shared prefix's end), prefix answers, aliases (one canonical surface per candidate), dates / numbers, empty competitor sets (no mechanism event; the question stays in behavioural scoring). No gold answer ever repairs the candidate list. | the first token of the final answer vs the first tokens of passage-title entities | the first token can distinguish wording without distinguishing answers; earlier mention is not rejection |
| E6 **locked** (adapter v1.4) | Buckets: `passage:<i>`, `question`, `instr`, `trace:<i>`, mentions, `prefix`; regions for the terms: the **answer-mention region** (passages containing the emitted answer; a supervision proxy, not the necessary bridge evidence — the functional test decides whether effects extend to the bridge), the alternative-mention region, S / N, prefix; gold support labels and the decomposition never enter target construction | a supervised-support variant | equal information for MISTILL and controls |
| E7 | Splits from the public files, grouped by base question, derivatives and shared source documents: `mq_train` (traces, adapter development), `mq_rank` (disjoint ≈ 100, head ranking), `mq_val` (selection), and **two reserved slices of the labelled dev split**: `mq_eval` (native QA) and `mq_pairs` (EF-MQ base questions), disjoint from each other and from everything above; the official single-hop-overlap id list is recorded and applied to **training sources** as the guidance intends (it does not remove reserved evaluation questions) | call the reserved slice "test" | honest naming; the official test answers are hidden |
| E8 | Pairs: bridge-relation edits (both answer passages present; both answer strings present in both conditions where feasible); four conditions (original, answer-changing, irrelevant edit, meaning-preserving control); both directions; **`EF-MQ-dev`** (pilot; bases from `mq_train`) and **`EF-MQ`** (final; bases from `mq_pairs`) as separate manifests; reversed directions, paraphrases and multiple edits of one base grouped as one unit; a frozen proposal order and budget; exclusions never conditioned on student success; AI-drafted, author-adjudicated on named fields (original chain supports A; flipped chain supports B; the old chain is no longer supported; unrelated evidence coherent; controls preserve the answer); automated string / alias checks are screening aids only; aliases for A and B locked, collisions rejected, substring ambiguity audited in the classifier; evidence / sham masks audited in every condition with a prespecified disposition for empty masks and deficits; `FROZEN.txt` before any model output on the final set. **2026-10-24 (L7 a, L8 a):** one-sentence edits of the asked relation; no surviving or unresolved cue for the old asked relation; the endpoint a different referent from the edited bridge entity, reached through the unchanged downstream relation; "city" = a named populated locality; controls labelled by type (irrelevant factual edit / irrelevant paraphrase / evidence-preserving paraphrase); every eligible two-hop `mq_pairs` base screened in a frozen order, each accounted for | direct answer-string replacement as the central test | string replacement is a diagnostic control |
| E9 | Selection on `mq_val` by the rule of §5.4; `mq_eval` opened once, after the lock | select on the reserved split | the test is not a search surface |
| E10 | B1 develops on the teacher + bf16 pair on the 19 accepted development cases + pass-2 data; EF-conf reuse is a follow-up analysis of the A1 population whose decode-operator outputs are known; a fresh cohort is post-Nov-4 | re-run EF-conf and call it confirmation | the label must match the cohort's prior use |
| E11 | Precision for P, D and recovery from development variance of the new task / operator; **L_P from declared planning assumptions** (A1's per-case L SD as an assumed range with a ±50 % sensitivity), labelled assumed, never observed — no development student pair is trained before the lock; the crossed seed × group design simulated; the attainable precision recorded after Stage 8 | reuse A1's SD as if measured | different task, operator and unit |
| E12 | One primary per family with the fixed-sequence hierarchy of §1.2; sensitivity analyses named | multiple primaries | multiplicity |
| E13 | Task-specific head sets are **located, not assumed**: teacher `HD-MQ` and the untrained student's `HD-MQ-base` on `mq_rank`, both teacher-forced on the teacher's `mq_rank` traces (the HD-S convention); `HD-MQ-dev` / `HD-MQ-dev2` (teacher, development questions; the calibration uses the dev2 final-line P2 top-40) for Stage 3 only; post-training `HD-S-<arm>` for evaluation; neither identical nor different identities across tasks are assumed | reuse clinical head ids | the heads are an empirical object per task |
| E14 | Target component statistics (region mass, |c|, m·c, entropy) recorded, not gated | DT-002's D1′ thresholds | development choices, not universal conditions |
| E15 | The task registry keeps the ICD path **behaviour-identical**: deterministic data / target contents compared exactly, model numerics within stated tolerances; tests catch changed behaviour; one complete QA path built end to end before launchers change | fork the pipeline | DT-000…003 keep reproducing |
| E16 | Provenance: inference random draws seeded by a stable full-key hash under a versioned draw protocol with resume rejection on a hash mismatch; training pool identities and weights serialised; A2's historical pool identities verified before any statement about them | leave as is | §5.5 |
| E17 | Causal scope: teacher + the seed-0 pair, checkpoint-specific; three-seed support for behaviour and recovery only; never summarised as three-seed causal replication | three-seed causal | U1; budgeted as a continuation if the claim becomes central |

**Priority if time runs short:** B0 → B2 adapter + development gate → B1 calibration → B2 training (one pool) → B2
evaluation → B1 EF-conf follow-up (not triggered: B1 NOT CALIBRATED, 2026-10-24) → B2 causal half → B3. **Not scheduled by default:** EURLEX57K (fallback), a ProofWriter
instrument suite (only if B1's calibration is ambiguous), the within-QwQ experiment (U2), SmolLM3 on MuSiQue, five seeds,
three-seed causal replication, a layer-matched training pool, the discriminating-prediction experiment for an explained
limitation (motivated later by the target statistics and the calibrated assays; descriptive target statistics are never
presented as a causal explanation).

## 3. Arms, manifests and names

### 3.1 Arms

| workstream | arm (run name) | seeds | role | status |
|---|---|---|---|---|
| B2 | `Qwen3-4B__vanilla_mq__s{0,1,2}` | 0, 1, 2 | CoT-KD on the MuSiQue traces (bf16; the fixed recipe) | ✅ s0 / s1 / s2 trained + `mq_val` evaluated 2026-10-24 19:41–19:45 (AICR 1496985–87; first submission lost to the `/work` quota); both clusters |
| B2 | `Qwen3-4B__mech_mq_l{0.03,0.1,0.3}__s0` (+ a boundary cell if the pick sits on an edge) → seeds 1, 2 at the pick | 0 (+1, 2) | MISTILL with the frozen task adapter, λ grid under the matched protocol | ✅ 2026-10-25 22:26 — grid incl. the outward cell (λ 0.01 / 0.03 / 0.1 / 0.3: F1 0.643 / 0.644 / 0.656 / 0.649) → **final pick λ 0.01**; seeds 0 / 1 / 2 at λ 0.01: F1 0.643 / 0.645 / 0.667, valid ≥ 0.995, all `verify_eval` PASS; both clusters; pool byte-identical across cells |
| B2 | `Qwen3-4B__mech_mq_randheads_pool0_l{0.03,0.1,0.3}__s0` (+ boundary) → seeds 1, 2 at the pick | 0 (+1, 2) | frozen random pool 0 (identities + weights in `pools/`), same protocol | ✅ 2026-10-26 03:22 — grid incl. the outward cell (λ 0.01 / 0.03 / 0.1 / 0.3: F1 0.641 / 0.639 / 0.622 / 0.612; λ 0.1, 0.3 below the validity floor) → **final pick λ 0.01**; seeds 0 / 1 / 2: F1 0.641 / 0.654 / 0.662, valid ≥ 0.993, all `verify_eval` PASS; both clusters |
| B2 | pools 1, 2 | — | not run: one pool (L9, the author's decision 2026-10-24) | ⛔ |
| B2 refs | `Qwen3-4B` base; teacher Qwen3-14B | — | context rows; the teacher's own behaviour and calibration | teacher calibration on the 11 `EF-MQ-dev2` pairs ✅ read 2026-10-24 04:04 / 04:30 (neither regime CALIBRATED on development; memo B2 §3.7); the teacher gate on the final `EF-MQ` is Stage 8 |
| B1 | teacher Qwen3-14B; `Qwen3-4B__mech__s0` vs `Qwen3-4B__vanilla_bf16__s0` (exist) | 0 | the operator comparison (the EF-conf follow-up was conditional on a CALIBRATED operator) | teacher ✅ both regimes, read 2026-10-24: prefill-inclusive operator not CALIBRATED, decode INCONCLUSIVE (memo B1 §5); the pair not run (the author's decision B1-pair: no); EF-conf follow-up not triggered |
| B3 | Magistral-Small-2509 (pinned revision) | — | feasibility screen only | ⬜ |

### 3.2 Manifests (filled when each set is frozen, never changed afterwards)

| set | role | source | grouping unit | n | status |
|---|---|---|---|---|---|
| `mq_train` | traces, adapter development, training | MuSiQue-Ans train (19,938) | connected components over composing single-hop ids (`split_v1`; the four groups > 300 questions assigned here by rule) | 18,633 Qs / 829 groups (2 / 3 / 4-hop 13,240 / 4,236 / 1,157); the traced prefix sized at Stage 2 from the measured pace. **Amended 2026-10-23 (Stage 3, before any training): sizes are prefixes of `split_v1_orders/mq_train_order_v2.json`, not of split_v1's order** — split_v1 lists the four oversized groups first, so its first 100 questions are one component (t407) and its first 2,000 two; order_v2 is a group-proportional interleave (first 100 / 2,000 span 83 / 461 groups), the development questions (`dev_v1` = split_v1's first 100, `dev_v2` = one question per group, 150 groups) last; memberships and split_v1's hashes unchanged | ✅ split frozen 2026-10-23 (seed 20261023; 11 / 11 hashes equal on both clusters); order_v2 written 2026-10-23; the first 2,000 of order_v2 locked (`LOCK.json`, 461 groups) and traced at Stage 5 |
| `mq_rank` | head ranking (teacher `HD-MQ`, student `HD-MQ-base`) | train, disjoint from `mq_train` | same; groups ≤ 6 questions, ≥ 28 multi-hop taken first | 102 Qs / 45 groups (72 / 30 / 0) | ✅ |
| `mq_val` | λ selection | train, disjoint | same; groups ≤ 40 | 1,203 Qs / 138 groups (1,064 / 121 / 18); all 1,203 used (L6) | ✅ frozen; teacher traces done |
| `mq_eval` | native QA, reserved | labelled dev (2,417), reserved slice | same | 1,610 Qs / 398 groups (867 / 460 / 283); all 1,610 evaluated, every question in the denominator | ✅ frozen; no model output before the lock |
| `mq_pairs` | EF-MQ base questions, reserved | labelled dev, disjoint from `mq_eval` | same | 807 Qs / 146 groups (385 two-hop); every eligible two-hop base screened (L8 a) | ✅ frozen; the 385 originals traced at Stage 5 |
| `EF-MQ-dev2` (replaces `EF-MQ-dev` v1 / r2, one component, kept as history) | pair pilot and the MuSiQue teacher calibration (never a claim) | bases from `dev_v2` (`mq_train`, one question per group) | base case (all directions / edits) | 15 drafted from 15 groups; **11 accepted** | ✅ adjudicated (U3 2026-10-24; `REBUTTAL/B2/ef_mq_dev2/approval_ledger.csv` sha256 2b5ea9c8…) |
| `EF-MQ` | the pair test | bases from `mq_pairs` | same | 385 screened → 195 eligible → 17 built → **16 accepted from 11 groups** (planning projection was ≈ 34) | ✅ frozen 2026-10-24 (`REBUTTAL/B2/ef_mq/FROZEN.txt` sha256 f80321b1…; ledger dacbd488…; the author's U3) |
| B1 development | operator comparison, calibration | the 19 accepted development cases (A1) | case | 19 | exists |
| B1 follow-up | the A1 population | EF-conf (33 accepted) | case | 33 | exists; not used — the follow-up is not triggered (B1 NOT CALIBRATED) |

### 3.3 Names

- Artifacts under `$DURABLE/artifacts` on both clusters: `DT-004/runs|eval/<arm>` (on AICR `DT-004/runs` is a link to `/scratch/$USER/mistill/DT-004-runs`; the MISTILL / RandHeads cells train on Explorer H200 (> 95 GB peak) into Explorer's `DT-004/runs` — training checkpoints are 24 GB each and the `/work` project quota is 1 TB; each finished run's `final/` + `config.json` / `metrics.jsonl` / `done` are copied to Explorer's `DT-004/runs/`); `HD-MQ-dev/`, `HD-MQ-dev2/` (+ `HD-MQ-dev2-final/`, the final-line knock-in), `HD-MQ/`, `HD-MQ-base/`,
  `HD-S-<arm>/`, `M6mq-<arm>/`; `TR-011/` (the teacher's MuSiQue traces); `REBUTTAL/B0/`, `REBUTTAL/B1/`, `REBUTTAL/B2/`,
  `REBUTTAL/B3/` for readers' outputs; `DT-004/LOCK.json` (the Stage-4 design lock) and `DT-004/ARTIFACTS.lock.json` (the
  Stage-5 pre-training artifact freeze).
- Data under `data/musique/{mq_train, mq_rank, mq_val, mq_eval, mq_pairs}` and `data/musique/ef_mq_dev2_<cond>/` (the v1 / r2 sets kept as history),
  `data/musique/ef_mq_<cond>/` (public; the same on-disk layout as `data/mimic4/*`: `manifest.jsonl`, `<ex>/prompt.txt`,
  `<ex>/spans.json`, plus `candidates.json`).
- Run names follow `RUN_RE` (`<student>__<arm>__s<seed>`) with the task token `mq` inside the arm; λ inside the arm token.
- Race copies on a second host are renamed `_race_<host>.<dir>` the moment the winner is chosen.
- Paper result ids reserved: R-C16 (the teacher's MuSiQue characterization), R-D37… (B2 recovery / task / behaviour / causal,
  B1's instrument-boundary statement — the EF-conf follow-up is not triggered); the pipeline block `run5` in `scripts/paper_numbers_rebuttal.py`.

## 4. Budget and compute routing (measured at Stages 2–3; the cost gate decided one pool, L9)

```text
training runs      = seed-0 cells (1 + 3 + 3·pools) + boundary cells (≤ 1 per supervised family) + 2 seeds × (1 + 1 + pools)
                   = 13 (one pool) … 15 with boundary cells; 23 … 27 with three pools
student chains     = 3 × (1 + 1 + pools) = 9 (one pool) / 15 (three pools), each HD-S + recovery cell
rankings           = HD-MQ-dev (teacher, ≈ 50 development Qs, Stage 3) + HD-MQ (teacher) + HD-MQ-base (student) on ≈ 100 Qs,
                     each attribution + knock-in
selection extras   = the tie-break measurement (M1-type, eval_mechanism through the task) for every validation cell
causal generation  = Σ_checkpoints Σ_base-pairs × input conditions (2–4) × arms (clean + sham + target + 3 randheads draws = 6
                     per set [+ necessity + 3 randsets if used]) × repetitions N — for B1 development (3 ckpts × 19),
                     EF-conf (3 × 33), B2 calibration (teacher × EF-MQ-dev), B2 causal (3 × EF-MQ)
GPU-hours          = Σ runs × measured h/run + traces + rankings + chains + causal + 15 % contingency
```

| item | reference rate (DT-003) | note |
|---|---|---|
| **measured 2026-10-23 (10-question smoke, RTX Pro 6000)** | traces 9.3 s / question incl. load (median 472 generated tokens, 218 gen tok/s); attribution 24 s / question; targets 2.5 s / question; mech training 1.6 s / step at batch 1 (≈ 13 s at batch 8), vanilla 3.0 s / step incl. load; evaluation 7.6 s / question incl. load; HF key-mask slot on a 27.6k-token clinical prompt: prefill 6–8 s, 17.6 steps/s masked, 31 clean, both regimes | `DT-004/smoke10/THROUGHPUT.md`; `scripts/dt004/dt004_cost.py` → one pool ≈ 577 GPU-h / three ≈ 789 with knock-in and recovery-eval rates ASSUMED (300 s / question) until Stage 3 measures them |
| **measured 2026-10-23 (100-question development batch, RTX Pro 6000; `DT-004/DEV_TIMING.jsonl`)** | traces 2.2 s / question (vLLM, 100 in one chunk); attribution 28.9 s / question (v1.2 events) → 24.7 (v1.3); **knock-in 17.2 s / question (v1.2) → 8.7 (v1.3)**; base evaluation + M1 3.3 s / question; B1 clinical HF slot (27.6k-token prompt, N 4, 5–9k generated tokens per row at ≈ 12 steps/s) 800–1,000 s, prefill ≈ +7 s | `REBUTTAL/B2/cost_gate_dev.md`: one pool **866 GPU-h** / three 956 (recovery-evaluation rate ASSUMED = the teacher's knock-in rate; the MuSiQue HF slot still priced at the smoke's clinical rate until the EF-MQ-dev calibration measures it); B1 = 520 h of free-lane work (shard on `rtx-batch`); training cells 52 h (one pool) / 87 h (three) |
| bf16 training cell | a Lambda 1× H100 incl. eval at 493 clinical notes (≈ 16k-token prompts); MuSiQue passage text p50 9.4k / p90 12.7k characters per question (≈ 2.5–3.5k tokens before the instruction) | step time and memory re-measured at the Stage-2 smoke |
| teacher traces (vLLM) | Explorer `multigpu` / AICR `rtx-batch` (free) | the training-set size follows the measured pace |
| HD passes | CPU-bound, x86, 3 lanes per GPU; AICR `rtx-batch` 1-GPU shards | playbook rule 54 |
| HF causal slots | decode fast path 16–22 steps/s; masked prefill has no flash kernel — measure | `rtx-batch` shards (free) or Lambda |
| precision | P, D, recovery from development variance; L_P from declared assumptions | E11 |

**Stage-6 routing (the user, 2026-10-24):** AICR first while it is uncontended, Lambda for cells that do not start in reasonable time
(≈ 1 h), or a split. **CoT-KD fits one RTX Pro 6000** (peak 37.5 GiB, flat); **the mech arms do not**: MISTILL ran out of memory on the
95 GB card at step ≈ 76 (peak 87.7 GiB and rising with the longer questions; 2026-10-24) — the 10-question smoke's 40 GB was not representative
— a B200 run OOM'd too (step ≈ 186): the mech path leaks ≈ 0.70 GiB per optimizer step within a process, so the mech cells run as chained
330-s resume segments on the RTX Pro 6000 (the launcher's exact resume), trained and evaluated there. A cell = 500 steps + the 1,203-question `mq_val`
evaluation (≈ 40 min on one RTX Pro 6000, the tie-band repeats).

Rules in force (memory `gpu-routing-rule`, `lambda-gpu-workflow`, `mistill-campaign-playbook`, `runpod-smoke-workflow`,
`check-loss-trajectories`; playbook rules 49–60): Lambda first within U1, rent only when a batch is READY; queue wait
> 30–45 min → Lambda; Explorer fairshare kept for > 96 GB jobs; smoke every first-time config on `rtx-devel` / a box;
stage boxes from AICR; verified pull-back by containment before teardown; read the loss trajectory of every training;
exclude every unreviewed cell when regenerating paper numbers (`PN_EXCLUDE_RUNS`); a stage is "done" by its outputs; validate
every id against the live inventory before stopping anything; the two-sided audit compares count AND bytes; AICR scratch
weights and the `repo` link re-touched before ~Nov 7.

## 5. Files — the implementation scheme (built in the launch session; reuse vs new)

### 5.1 The task registry (Stage 2; bounded)

Hard-wired ICD surfaces today: `src/mistill/prompts.py` (`build_prompt`, `spans_from_prompt`), `buckets.py`
(`build_buckets`), `events.py` (`CODE_RE`, `Inventory`, `extract_events`), `mech.py` (`teacher_events`, `EVENT_BUCKETS`),
`targets.py` (`PHASE_OF`, `POOL_OF`), `scripts/pilot_teacher_mimic.py` (`parse_answer`, `prf`), `attribute_heads.py`
(`LOCUS_SUFFIX`), `knockin_bins.py` (`choose_donor`, `KINDS`), `read_side.py` (`CATS`), `train_student.py`
(`generation_probe`; `MechArm` loads P1 / P2 / P2C unconditionally and defaults the locus pool to P1),
`precompute_targets.build_pools` (same), `mech.head_pool` (`sets[kind]`), `ef_common.classify`, and `data/mimic4/` in
`slurm/dt_train_body.sh`, `dt_eval_body.sh`, `dt_targets_mech.sbatch`, `hd001_attribute.sbatch`, `hd001_knockin.sbatch`,
`dt001_s6_chain.sh`, `scripts/rebuttal/plan3/ef_arm.sbatch`.

`src/mistill/tasks/base.py` — a `Task` protocol that **separates three concepts**: `event_kinds` (what the extractor emits),
`pool_kinds` (which head pools are loaded; `locus` optional), `loss_phases` with `phase_of(kind)` and `pool_of(kind)` (what
the loss sums over) — plus `build_prompt`, `spans_from_prompt`, `build_buckets`, `candidates(example)` (the answer-role
candidate set, E5), `extract_events`, `event_regions` (answer-mention / alternative-mention / S / N / prefix),
`parse_answer`, `score` (per-example, unrounded), `primary_metric_key`, `validity_key`, `locus_suffix | None`,
`choose_donor` (QA: a donor whose contrast holds at *every* event of the row, audited), `generation_probe`,
`read_side_categories`, `classify_ab`. `icd.py` wraps the existing functions with `event_kinds = pool_kinds = (P1, P2, P2C)`
+ `locus`, `loss_phases = (P1, P2)`, `phase_of = PHASE_OF`. `musique.py` declares `event_kinds = (P2, P2C)`, `pool_kinds =
(P2, P2C)`, `loss_phases = (P2,)`, no locus. `build_pools`, `MechArm.__init__`, `_resample`, `mech_loss` / `phase_loss`,
`build_plan` and `knockin_bins.KINDS` iterate over the task's declarations; a **P1-free target-generation + training smoke
with no dummy P1 data** is a required test. `--task icd|musique` (default `icd`) on every script; launchers get `TASK` and
`DATA_ROOT` with today's defaults — **after** the end-to-end QA path works on a synthetic fixture. Regression: the full
`tests/` suite + exact equality of ICD data / target contents + stored-vs-online targets within tolerance.

### 5.2 The MuSiQue adapter (Stage 2 specification → Stage 3 audit → Stage 4 freeze)

**The one-page specification is `PLAN/DT-004-ADAPTER-SPEC.md` (v1 → v1.4, 2026-10-23; frozen at d4b5ce8 and locked in memo B2 §1b; dated notes in its §6).** The items below
are its summary.

- **Split first, render second.** Stage 1 froze `data/musique/split_v1/<set>/examples.jsonl` (the raw MuSiQue records in the frozen
  order with `group_id`, `n_hops`, `composing_ids`, `support_idx`; `split_manifest.json`, `SHA256SUMS`); Stage 2 renders the sets
  below from it through the task adapter (`build_musique_sets.py render`), so the prompt format is defined once, in `tasks/musique.py`.
- **Data layout = the existing one:** `data/musique/<set>/manifest.jsonl` (`example_id`, `split`, `gold` = answer + aliases,
  `prompt_sha256`, `base_id`, `group_id`, `n_hops`, `support_ids` for evaluation), `<set>/<ex>/prompt.txt` + `spans.json`
  (passage spans; pair sets add `evidence` / `sham` channels), `<set>/candidates.json` (the label-free answer-role candidate
  set per example, with the heuristic's version). Runs `TR-011/examples/<ex>/{trace.txt, record.json}` with the fields every
  consumer expects (`answer_valid`, `think_closed`, `degenerate`, `pred`, `n_gen_tokens`, `hit_token_cap`).
- **Prompt:** titled, numbered passages; the question; an instruction fixing the final-answer line; thinking on. **Parser:**
  the last `Answer:` line after `</think>`; validity, closure and degeneracy as today.
- **Scorer:** `metrics.qa_em_f1` ported from the official `metrics/answer.py` (normalise: lower, strip punctuation, remove
  articles, whitespace; EM exact; F1 token overlap; max over `[answer] + answer_aliases` separately for EM and F1;
  macro-average; **per-example values kept unrounded** for selection and inference; the evaluator's 3-decimal rounding is
  display only) with a comparison suite against the official implementation on aliases, punctuation / articles, empty
  strings and quantities.
- **Events:** E5 as the development design; `Inventory` generalised to a multi-token candidate trie; `decides_at`,
  `pair_events`, `MAX_P2C_PER_PAIR` reused; NULL events as today; the Stage-3 audit outputs (precision, roles, coverage,
  failures) are the pass condition.
- **Buckets / regions:** E6; `token_bucket` reused; no gold support anywhere in this path.
- **Rankings:** `attribute_heads.py --mode full` with `locus_suffix = None`; `HD-MQ-dev` / `HD-MQ` (teacher) and `HD-MQ-base`
  (untrained student) on the teacher's traces; `read_attribution.py --contrast` → `head_sets_contrast.json` with P2 / P2C
  only (reader tolerant of absent kinds); `--site final` ranks on final-line events only → `head_sets_contrast_final.json` (the L5 set).
- **Tests:** QA counterparts of `test_events.py`, `test_buckets.py`, `test_targets.py`, `test_targets_model.py` (tiny-Qwen3
  fixture), `smoke_train.py` (P1-free), the scorer suite.

### 5.3 The pair test `EF-MQ` (Stage 3 pilot `EF-MQ-dev2`; Stage 4 freeze `EF-MQ`)

`scripts/dt004/ef_mq_build_pairs.py`, modelled on `scripts/rebuttal/ef_build_cases.py`: for a base question (2-hop first), an
AI-drafted bridge edit (model, prompt and date recorded), four condition directories with `spans.json` evidence (the edited
sentence) and sham channels (pairs-v2: one sham window per case at exact evidence-token parity on the runner's tokenization, in a passage naming neither A, B, a hop answer nor a flip-introduced term), mask audits per condition with the prespecified
disposition, automated screening (B's passage present; alternative-support string / alias search; alias collisions;
temporal / contradiction heuristics) **as aids**, an adjudication export with the named fields of E8 (`ef_author_export.py`
pattern), the ledger, a frozen proposal order and budget, `FROZEN.txt`. `ef_common.classify` → `task.classify_ab` (alias
match on the parsed final answer; substring ambiguity audited). `ef_generate.py` (vLLM) and `ef_intervene_generate.py` (HF)
run unchanged on the sets; `ef_score.py`, `ef_pooled_pairs.py`, `read_ef.py`, `read_ef_extra.py` gain P and the E / L_P
columns under the §1.1 names, grouped by `group_id`.

### 5.4 The selector (implemented at Stage 2, parameters measured at Stage 3, locked at Stage 4)

The locked rule (memo B2 §1b §6, L6), as code behaviour: `select_lambda.py --task musique --family <mech_mq | mech_mq_randheads_pool0>
--tie-rule smaller --tie 0.017 --valid-floor 0.95`, separately per family at seed 0 on all 1,203 `mq_val` questions. Cells whose
`answer_valid_rate` is below 0.95 are not eligible; among the eligible initial-grid cells, the maximum answer F1 (official semantics,
full precision) and the **smallest λ within 0.017** of it. A pick at λ 0.03 adds λ 0.01, a pick at 0.3 adds λ 1.0 — at most one added
cell per family, no recursion — and the rule is reapplied to the grid plus that cell; the pick is frozen before seeds 1 and 2. No eligible
initial-grid cell → **selection failure** for that family (the floor is not relaxed). The band 0.017 and the floor 0.95 come from five
decoding repeats of the base student on `mq_val` (memo B2 §3.8; the eval-noise floor of one checkpoint, stated as such). The M1-type P2C
fraction-positive is recorded as a diagnostic, never a tie-break: it is saturated at the final line on both development batches
(0.95–1.00). The DT-001 rule (`--tie-rule m1p2c`, band 0.004 on clinical micro-F1) stays the default for the ICD path. Own-heads
recovery is not a selection input. Tests: `tests/test_dt004_lock_rules.py`.

### 5.5 Two provenance defects (Stage 1) — **both fixed 2026-10-23** (memo B0 §3.1, §3.4; `tests/test_ef_draw_protocol.py`, `tests/smoke_train.py`)

1. `scripts/rebuttal/ef_intervene_generate.py`: the random-draw seed is `int.from_bytes(f"{name}:randheads:{d}".encode()[-8:])`,
   which keeps `b'dheads:0'` for every set, so draws are not seeded by set name as the docstring says. Fix: seed from a stable
   hash of the full key; `draw_protocol: 2` recorded in `selection.json` and `config.json`; old outputs and draw manifests
   preserved as `draw_protocol: 1`; **resume rejected when the stored config / selection hash differs from the run's** (new
   directories for new draws; the rejection tested). A reread of old outputs estimates the old intervention; updated
   random-control effects need new generation. A1's within-set comparisons stand as measured; memo B0 states, after
   rereading pass 2, whether any selected heads coincided across sets.
   **Done:** `scripts/rebuttal/ef_draws.py` (`draw_seed`, `build_draws`, `config_key`, `check_resume`), `--draw-protocol` (default 2),
   `draw_protocol` + `selection_hash` in both files; protocol 1 reproduces every stored pilot draw; the pass-2 streams were identical
   across sets (one seed, 3475216937437718628) and the two students' top-40 draws shared 8 / 10 of 40 heads; the A1 reads (pilot and
   EF-conf) are unchanged, verified by rerun.
2. Training pools (`train_student._resample`) are deterministic given `pool_seed`, the ordered `ranking_contrast` and the
   weight profile, and never serialised. Fix: write identities + weights to `pools/<pool>.json` and into `config.json`;
   **recompute A2's pool-0 identities for s0 / s1 / s2 from their configs and compare before any statement about them**;
   DT-004's pool-0 is drawn by the locked algorithm at Stage 5 and frozen in `ARTIFACTS.lock.json`. The unrestricted-layer
   training pool is kept and scoped as "ranked vs a random configuration from the full ranking, same weight profile" (it does
   not isolate within-layer choice; a layer-matched pool is not added by default).
   **Done:** `mistill.mech.resample_pool` + `train_student.student_pools` + `--pool-file` (written on first use, read back and enforced;
   the file wins, a mismatch with the fresh draw is recorded) + `pools` / `pool_source` / `pool_matches_draw` / `pool_seed_effective`
   in `config.json`; A2's eight post-2026-10-08 pool-0 runs (λ 0.3 s0–s2, λ 0.03 / 0.1 / 1 s0, W2.2 s1 / s2) rebuild to identical
   identities and weights (`REBUTTAL/B0/a2_pools.json`); the September `mech_randheads_t1__s0 / s1` pools are not recoverable (pre-fix
   `hash(kind)` mixing) and are not claimed.

### 5.6 B1 — run, don't build

`ef_intervene_generate.py --regime prefill --prefill-chunk 1024 --prompt-cache fresh` already masks the prompt's own queries
and rebuilds the cache per arm. Stage 2 adds only a CPU re-run of the invariance tests, an explicit empty-mask equivalence
check between the regimes, the fast-path provenance per slot, and a pace measurement. Not built unless the verdict needs it:
a prefill variant of the teacher-forced `key_intervene.py` (decode-position only today) and restoration glue
(`hfgen.snapshot / restore` are the primitives).

### 5.7 Launchers and readers (`scripts/dt004/`; every script with its status in its README)

Built and used: `build_musique_sets.py` (download → split → render), `dt004_traces.sbatch` (TR-011 per set via vLLM + the pack step),
`dt004_rank.sbatch` (`HD-MQ` / `HD-MQ-base`: attribution → the final-site contrast → the final-site knock-in), `dt004_targets.sbatch`
(logit / final-site mech targets, 4 shards each), `dt004_pools.py` (the two serialised pools), `mech_no_events.py` (the training examples
without a final-site event, checked against the adapter), `dt004_artifacts_lock.py` (`ARTIFACTS.lock.json`, `--verify`),
`dt004_train.sbatch` (one Stage-6 cell: the locked recipe, then its `mq_val` evaluation; refuses without a matching artifacts lock),
`ef_mq_build_pairs.py` / `ef_mq_sheet.py` / `ef_mq_freeze.py` (the pair cohort), `dt004_calibrate.sbatch` / `dt004_knockin_site.sbatch`
(the teacher calibration), `dt004_tieband.sbatch` + `tieband_read.py` (the band and the floor), `dt004_devvar.sbatch`, `dt004_cost.py`,
`dt004_lock.py` (`LOCK.json`), the readers `dt004_stats.py`, `task_gate_read.py`, `gp_read.py` (tested; pinned). `verify_eval.py` (2026-10-24, outside the lock; tested): the acceptance check for every training and every evaluation — training finished (500 steps, weights), evaluation complete and all-vLLM (the split's ids once each in predictions / generations / `gen_meta`, per-question seeds by the locked rule, token agreement, decoding block, model path, no HF-fallback line in the job log). Still to build: the
Stage-7 chain launcher (HD-S → recovery cells per student), the `EF-MQ` behaviour launcher for the trained students, `CAUSAL_SETS.lock.json`,
and one script running every pre-registered reader in order. Reused as is: `train_student.py`, `eval_student.py`, `precompute_targets.py`,
`attribute_heads.py`, `read_attribution.py`, `knockin_bins.py`, `m4_paired.py`, `select_lambda.py`, the `ef_*` family, `sync_clusters.sh`,
`check_anonymity.sh`.

## 6. Verification gates and stage exits (each logged here with its date)

| stage | exit criterion | state |
|---|---|---|
| 0 Kickoff | this plan; walkthrough §0–§4; `scripts/dt004/README.md`; LOGBOOK entry + decision rows; paper repo: plan copy, stage board, memos B0–B4 (§1 aims + PROVISIONAL), INDEX / ledger rows; memory hand-off; both repos committed, clusters pulled; nothing claimed | ✅ 2026-10-23 ≈ 01:00 ET (docs); commits and the cluster pull recorded in the LOGBOOK entry |
| 1 Audits & inventory (B0; AICR `srun -p cpu`) | pass-2 read; DT-002 audit (this repo only); inventory of checkpoints / sets / ref means on both clusters; the two provenance fixes (versioned; tests incl. resume rejection; A2 pool identities recomputed and compared); MuSiQue download (`download_data.sh`, CC BY 4.0) + the split manifest (E7) on both clusters by hash; novelty matrix; memo B0 §2–§5; no GPU | ✅ 2026-10-23 ≈ 02:10 ET — pass-2 reread identical to the stored read + draw audit; `PLAN/DT-002-QWQ.md` §9; inventory 84 rows equal (five differences explained); fixes + tests green on AICR CPU; A1 reads unchanged by rerun; `split_v1` 11 / 11 hashes on both clusters; `B0-novelty-matrix.md`; memo B0 §2–§5 |
| 2 Instruments | the task registry with `icd` (wrapper) + `musique`; **one complete QA path** (synthetic fixture → targets → a P1-free training smoke → selection → evaluation) before launchers change; the adapter specification (E5 / E6, one page); the official-metric port with its comparison suite; ICD regression; `--regime prefill` invariance on CPU; the teacher smoke on 10 questions (vLLM pace, parse rate, event yield, HF recording and masked-prefill pace, a 20-step training smoke for step time and memory) read by content; the throughput table | ✅ 2026-10-23 ≈ 03:20 ET — every item delivered; the teacher smoke on AICR rtx-devel 1471710 / 1472047 read by content (memo B2 §3.0; `DT-004/smoke10/` on both clusters); the throughput table + cost arithmetic |
| 3 Development gate, calibrations, cost gate | B2: 50–100 development questions → traces → the event audit (precision on an audited subset with its finite n; P2C audited as an alternative-answer decision; whole-question coverage and extraction failures tabulated; donor / corruption audit) → coverage / completion / throughput vs thresholds → MuSiQue vs EURLEX decided on feasibility → `HD-MQ-dev` → `EF-MQ-dev` pilot (≈ 30 pairs, U3) → the MuSiQue teacher calibration with `HD-MQ-dev` → development variance for P, D and recovery (teacher and base student) + the declared planning assumptions for L_P → the tie band from base-student decoding repeats and the validity floor. B1: operators on the teacher, then the pair → verdict. Cost gate: the §4 formula against U1 → one pool or three. Exit = the lock brief (every PROVISIONAL item with a recommendation and its arithmetic) | ✅ 2026-10-24 ≈ 11:20 ET — every Stage-3 measurement done (event audit, HD-MQ-dev2 and the final-line set, EF-MQ-dev2 11 accepted pairs, the MuSiQue calibration — neither regime CALIBRATED, B1's teacher — prefill not CALIBRATED, the tie band, the development variance, the cost gate); MuSiQue kept under the answer-event-only adaptation (L1 a) over EURLEX; the lock brief L1–L10 decided by the author |
| 4 Lock | the user's decisions → memo §1b (B2, B1) committed in the paper repo; `DT-004/LOCK.json` (splits, pair ids + hashes, arms, λ grid, selection rule, seeds / pools and the draw algorithm, endpoints, margins, δ_eq, n, decoding protocol, causal scope; B1: operator, head rule, population) committed **before any new DT-004 reserved-evaluation output is generated** (declared development and eligibility traces allowed; `mq_eval` / `mq_pairs` / EF-MQ model outputs forbidden until then) | ✅ 2026-10-24 11:39 ET — memo B2 §1b + memo B1 §1b (paper commit 8c60508, tag `dt004-lock`); `DT-004/LOCK.json` written and verified (sha256 a7161218…), copy in `PLAN/locks/`; no reserved-evaluation output existed before it |
| 5 Traces, rankings, targets, artifact freeze | TR-011 on `mq_train`, `mq_val`, `mq_rank`; `HD-MQ` and `HD-MQ-base` on `mq_rank`; targets; `DT-004/ARTIFACTS.lock.json` (hashes of both rankings, pool-0 identities + weights drawn by the locked algorithm, `mech_config.json`); component statistics recorded; artifacts on both clusters | ✅ 2026-10-24 17:40 ET — every teacher trace set (rendered ids match the lock); `HD-MQ` / `HD-MQ-base` (answer-event characterization: the attribution contrast's null split-half calibration PASS — not the evidence-mask teacher gate, which is Stage 8); the two pools serialised; logit targets 2,000 / final-site mech targets 1,919 + `no_events.json` (81: 70 abstentions, 11 without a locatable final-line event; L_CoT only in the mech arms, the same 2,000 ids in every arm); `ARTIFACTS.lock.json` written and verified (sha256 18172a19…), copy in `PLAN/locks/`; targets and lock on both clusters (count + bytes); Stage 4b: `EF-MQ` frozen — 16 pairs from 11 groups |
| 6 Training & selection | seed 0: CoT-KD ×1, MISTILL ×3 λ, RandHeads pool-0 ×3 λ (+ boundary cells) → `mq_val` cells with the tie-break measurement for every cell → picks → seeds 1, 2 at the picks; every cell verified by content; `config.json` parity across every compared pair | ✅ 2026-10-26 03:22 ET — 13 cells (CoT-KD ×3; MISTILL λ 0.01 / 0.03 / 0.1 / 0.3 s0 + λ 0.01 s1 / s2; RandHeads the same), every one `verify_eval` PASS (complete, all-vLLM, locked seeds), `config_parity.py` OK; both picks λ 0.01 by the pinned selector (one outward step each); runs + evaluations on both clusters; the mech arm's in-process leak handled by chained exact-resume segments; λ 0.03 s0 trained on a Runpod RTX PRO 6000 (record) |
| 7 Evaluation | `mq_eval` native QA (base + 3 arms × 3 seeds); EF-MQ behaviour (vLLM, 4 conditions × N, all arms); `HD-S-<arm>` → `M6mq-` cells; the HF / vLLM clean offset on the pairs; the primary reads with intervals and fields; coverage tables; artifacts two-sided | ✅ 13:52 ET — `mq_eval` base + 9 (one card type; `verify_eval` ×10), HD-S ×9, EF-MQ behaviour ×10, the three primary reads (memo B2 §3.13–3.16); artifacts on both clusters (count + bytes at every pull-back) |
| 8 Causal half | B1: nothing — the EF-conf follow-up is not triggered (no operator CALIBRATED on the teacher; the author's B1-verdict / B1-pair decisions, memo B1 §5). B2: the teacher's re-check with the frozen set, then the locked operator on EF-MQ (teacher + MISTILL s0 + CoT-KD s0; clean / sham / target / random draws) with G_P on the same HF runs; L_D,prefill and L_P with components; validity; fields | ✅ 12:27 ET — B2: the teacher gate on the frozen cohort INCONCLUSIVE (memo B2 §3.12) → no student causal run (L10 a), `CAUSAL_SETS.lock.json` not needed; B1: nothing (not triggered). Run on a Lambda 2× H100 node (36 min), read by `read_ef.py --task musique`; artifacts on both clusters |
| 9 Integrate under review (B4) | `run5` + macros; the public-task appendix (before the index; letters shift); App. N addendum; claims-table rows; App. O entries; RESULTS_INDEX; statements (AI use per U3; reproducibility range); the small public worked example; figures; presubmit; the user's diff review on `discussion-revision-1`; merge; release re-sync; pending items listed as pending | ✅ merged 2026-10-27 after the author's two reviews (final assessment 2026-10-26: scope framing; staged-integration review: page budget by the author's replacement passages, 'no student causal claim', freeze-exception wording with 21 drafted / 17 built / 16 accepted, clean P in both conventions, recovery range 0.418–0.523 with comparison-specific populations, citation and methods wording; merge review: recovery quotation corrected in the hand-over, index header 14,948 / 2026-10-27). One Limitations sentence, App. O (three generated tables), claims + Scope rows, R-D37–R-D40, statements, RESULTS_INDEX; `run5` 14,948 numbers reproduced; stamp `main` 0b3ad5a, tag `iclr2027-discussion-20261027`; release re-synced (anonymized 3ad7d72, tag `iclr2027-revision`; mirror refresh = the author); presubmit 25 / 3 / 0 |
| 10 Close | two-sided audit (count + bytes) of every DT-004 directory; this plan and the walkthrough rewritten; LOGBOOK close; memory; closing rule MET or the shortfall stated | ✅ 2026-10-27 00:49 ET: final two-sided audit (count + bytes, AICR vs Explorer, on an AICR cpu node) **54 / 54 equal** — 32 directories, 15 run directories (`final/` + config / metrics / done; checkpoints excluded), 7 lock files incl. amendments 3–4 (sha-equal; repo copies `PLAN/locks/DT-004-ARTIFACTS.lock.amend-3/4.json`); this plan, the walkthrough, README, LOGBOOK, memo B2 and the stamp board at current state; closing rule: the sequence was run as locked and read as locked — recovery transfer NOT met (bounded null), task criterion met (descriptive), behaviour unresolved, causal gate inconclusive; the paper carries exactly that (one Limitations sentence + App. O). |

Gates that apply to every stage: a smoke before any first-time config takes a cluster slot; `config.json` of every compared
pair diffed (precision parity); readers reproduce every memo number by containment; nothing pending counted as evidence;
report the observed result, but do not claim a distinguished causal explanation; `check_anonymity.sh` before any snapshot
sync (PLAN/ is a released path); no clinical note or trace text in any document.

## 7. Results against the readings

| workstream | reading (§1) | measured | fields / verdict |
|---|---|---|---|
| B0 | deliverables (§1.4) | all five delivered (memo B0 §2–§5; `REBUTTAL/B0/` on both clusters) | ✅ no outcome by design |
| B1 | calibration verdict; E_D,prefill, L_D,prefill on EF-conf (§1.3) | the teacher, both regimes (memo B1 §5): the prefill-inclusive operator **NOT CALIBRATED**, the decode operator INCONCLUSIVE; both contrast-specific readings retained | ✅ verdict recorded — not evidence of zero effect; the student pair not run (B1-pair: no); the EF-conf follow-up not triggered, so no E_D,prefill / L_D,prefill |
| B2 | recovery / task / behaviour / causal (§1.2) | **recovery** −0.002 [−0.025, +0.019] (73 Q / 41 groups; vs RandHeads −0.068 [−0.103, −0.035]); **task** −0.002 [−0.011, +0.007] (1,610 / 398); **behaviour** +0.026 [−0.013, +0.050] (16 / 11); **causal** teacher gate INCONCLUSIVE (E_P +0.110 [0.000, 0.273]) | ✅ read — step 1 not met (bounded ±0.03), step 2 met, step 3 not met (bounded ±0.10), no student causal run; memo B2 §3.12–3.16 |
| B3 | ELIGIBLE / NOT ELIGIBLE (§1.4) | — | ⬜ |

## 8. Docs and closing rule

- This file is rewritten to current state after each stage (status block first; refreshed while jobs run);
  `WALKTHROUGH/DISTILLATION-GENERALITY.md` is rewritten (never appended) as results land, its §6 a draft for the user's
  review; `LOGBOOK.md` gets one chronology entry per session, a run record per job and the decision rows;
  `scripts/dt004/README.md` lists every script with its status.
- **Nothing enters the paper until the user has reviewed the diff**: every edit is staged on the paper repo's branch
  `discussion-revision-1` with its diff; every result is recorded (memo, ledger row, macros prepared) so integration is a
  review-and-merge step. Numbers reach the paper only through the numbers pipeline.
- §1b of each memo (the Stage-4 lock) is never edited after a run; corrections before a readout are recorded as dated
  amendments; results are read against §1b as written. Before the lock, §1's PROVISIONAL items may change with a dated note.
- `check_anonymity.sh` before any snapshot sync; no clinical note or trace text anywhere in this repo's documents (public
  MuSiQue text and synthetic fixtures are allowed and a small worked example is released).
- Closing rule: the campaign closes when §7 is filled for every workstream that ran (pending items listed as pending, never
  as evidence), the walkthrough's §5–§6 are written with intervals and fields, both clusters hold every artifact (two-sided
  audit), and the paper carries the merged, user-reviewed edits through the pipeline with a green presubmit — or, at the
  Nov 4 stop, the completed subset is integrated and the remainder is identified as the continuation of the same programme.

## 9. Review-corrections ledger (the two plan reviews of 2026-10-23; where each required change landed)

| item | landed in |
|---|---|
| R1 the QA event definition as a development proposal; the event audit; the answer-mention region as a proxy; the donor audit | E5, E6, §6 Stage 3, §5.1 (`choose_donor`), §5.2 |
| R2 the sign convention; MuSiQue's own teacher calibration; numeric bands; INCONCLUSIVE ≠ NONSPECIFIC | §1.1, §1.3, Stage 3, E11 |
| R3 the clean advantage and the interaction on the same checkpoints and backend; the checkpoint-specific scope | §1.2 causal row, E17, Stages 7–8 |
| R4 verdict fields instead of a one-letter classifier; a single recovery estimand; interval requirements; the hierarchy; conditional vs seed intervals; the margin's justification; the group sampling unit | §1.2 |
| R5 `HD-MQ-base` before training; the trace source per ranking; the two locks; the P1-free code path; event kinds / pool kinds / loss phases separated | E13, Stages 4–5, §5.1 |
| R6 the selector named by what the code computes; the validity floor; the tie band measured; the official metric semantics | §5.4, §5.2, Stage 6 |
| R7 versioned draws, resume rejection, old outputs preserved; the pool identities verified; the unrestricted-layer scope | E16, §5.5 |
| R8 separate pair manifests; adjudication fields; aliases / masks; the overlap-id rule; the lock wording; E10's rationale | E7, E8, Stage 4, E10 |
| S1 every budget factor; S2 "selected-configuration" wording; S3 the bounded registry change; S4 public examples allowed; S5 preparation vs registration; S6 two phrases; S7 a continuation path | §4; §1.2; E15 / §5.1 / Stage 2; status block / §8; preamble / §1 heading / Stage 4; E13 / §6 gates; §2 "not scheduled" |
| F1 `E^rand > 0` as the specificity contrast, never `E^rand < E` | §1.1, §1.3 |
| F2 the seed-0 route conjunction with MISTILL's own E_P > 0 and G_P,clean^HF,s0; three-seed behaviour kept separate | §1.2 claims table and causal row |
| F3 `HD-MQ-dev` before the MuSiQue calibration; the base-student tie band; L_P precision from declared assumptions | Stage 3, §1.3, §5.4, E11, §4 |
| F4 direction / magnitude / task-gate (−margin) / hierarchy fields; RandHeads outside the primary sequence | §1.2 |
