<!-- Paper-facing account of DT-003, the transfer-tests campaign (evidence-flip behavioural test with its causal dependency; matched ranked-vs-generic selection; fp32 operating-point replication; cross-family rows), rewritten to current state as results land (never appended). Plan: PLAN/DT-003-TRANSFER-TESTS.md; run records and decisions: LOGBOOK.md; launchers and readers: scripts/rebuttal/README.md (plan-3 section). The DT-001 account it extends is WALKTHROUGH/DISTILLATION.md. No note or trace text: aggregates and metadata only. -->

# Transfer tests for MISTILL — setup, cohorts, what is tested, comparators, metrics

> **Status (2026-10-22): the campaign is CLOSED and the paper carries its results.** Every GPU stage closed by Oct 19; the user's four
> closing reviews (Oct 19) and closing assessment (Oct 21)
> were applied; the integration was merged into stamp `main` (88a6f32), the anonymized code release
> re-synced, and the pre-submission check is green (25 PASS / 3 WARN / 0 FAIL). The three questions, in the
> approved wording of the paper: (1) *evidence use* — **tested, not detected (outcome C)**: on 33 patient-disjoint, teacher-success-conditioned,
> approved evidence-flip cases the teacher shows positive directional sensitivity with incomplete switching (D 0.51) and every student is lower;
> MISTILL showed no detected improvement over CoT-KD (pooled ΔD +0.019 [−0.023, +0.061]; approximate detectable δ 0.061), and decode-time masking
> of the evidence keys through the nominated heads yielded no detected target − sham effect (L −0.038 [−0.121, +0.045]) — the direct reading
> route only (§6; App. N, Tables 54–55; R-D33–R-D35); (2) *the ranking* — **outcome (A)**: under matched validation selection MISTILL λ 0.03
> exceeds frozen RandHeads pool 0 λ 0.3 in own-heads normalized P2C recovery at k = 40 (+0.065 [+0.053, +0.077]) and corpus micro-F1 (+0.032
> [+0.019, +0.044]), conditional on the locked 0.004 rule and the one tested pool (§4.5; App. M.2, Fig. 7, Table 52; R-D31–R-D32); (3) *the fp32
> operating point* — **positive on average across the three tested seed pairs** (+0.030 [+0.023, +0.037]; pairs +0.041 / +0.047 / +0.002), no
> detected task difference (−0.012 [−0.026, +0.003]), the gain specific to k = 40 (§4.3–§4.4, Tables 2–3; App. I.4, Tables 45 and 49; R-D30).
> A4's rows carry their denominators (SmolLM3 s2: 41 complete / 40 measurable; Table 49; R-D36). Provenance, stated in the paper's AI-use
> statement and App. N.1: the evidence-flip counterfactuals were drafted with generative-AI assistance and retained after the author's clinical
> review. Artifacts two-sided on AICR and Explorer (56-dir audit, 0 mismatches). What remains is the user's: the paper upload.

## 0. What this document is for

The revised paper (paper repo `main` 8dad7e7) establishes a causal characterization of the teacher's two-phase
retrieval and a recovery result for the student: event-local attention supervision raises the student's own-heads
causal recovery of the contrastive decision, on the teacher's traces and on its own. Three things it does not yet show
are a measured decision behaviour tied to that recovery, an isolated value of the ranking against a matched generic
comparator, and a replicated fp32 operating point. This document is the account from which those results enter the
paper — as sentences in §4.4 / §4.5 / §6, rows in the tables of App. L / M, and App. N entries — after the user's
review. Every number here will be written by `scripts/paper_numbers_rebuttal.py` from the artifacts, as the rest of the
paper's numbers are.

## 1. Setup and cohorts

**Models.** Teacher Qwen3-14B (thinking mode; YaRN ×4 on the shortlist prompts). Students: Qwen3-4B — the bf16 pair `mech__s{0,1,2}` vs
`vanilla_bf16__s{0,1,2}` (A1's primary pair), the selected fp32 setting `mech_fp32_l0.01__s{0,1,2}` (λ 0.01 both phases, fp32 master
weights) vs fp32 CoT-KD `vanilla__s{0,1,2}` (A1's secondary pair; A3's arms), and the generic comparator fixed at the Stage 5 lock as A2's
pick for the frozen random pool, `mech_randheads_pool0_l0.3__s0` (replacing the uniform attention-only arm). The base student and the
SmolLM3-3B pair were not run in A1 (throughput was reserved for the confirmation cohort and the causal half); SmolLM3 enters only through
A4's own-trace rows. Training recipe, decoding and the own-heads instrument are DT-001's (WALKTHROUGH/DISTILLATION.md §1–§2); nothing in
the objective changed in this campaign.

**Cohorts (A1)** — manifest in PLAN §3.2 and memo A1 §1.1:
- *Development* — the 100 characterization traces (`tr006k`, 94 patients). The 30-proposal pilot (`pilot_dev30_au2`: 20 authored flips
  built, 19 approved) fixed the instrument: the authored-flip procedure, the decode regime, the reference means, SD(ΔD) 0.131 and the
  sample-size plan, and the lock of 2026-10-17 21:59 ET. Never a claim.
- *EF-conf (primary confirmation)* — drawn only after the lock: 300 notes, one per patient, disjoint from the characterization notes and
  the distillation corpus (train and test) by note and by subject; retriever retrained with these subjects excluded; the teacher's
  eligibility-screen traces (`TR-010e`) kept apart from every evaluation output and never shown to the author. The locked eligibility rule
  yielded 232 proposals; the author fixed K = 60 before opening any case and, after authoring those (25 edited), raised it to 80 before any
  generation (dated amendments); 33 flips were authored, hashed and frozen; the four condition sets were built bound to the exact first-80
  identities; the author approved **33 cases** under the four-part rule and excluded 47; 152 proposals were never opened. Frozen 2026-10-18
  22:24 ET (§5.3).
- *Secondary* — the existing 150 test notes: **not run**. The flipped condition requires authored flips (the automatic substitution was
  rejected 0 / 30 on development), which exist for EF-conf only; stated as not run, never as evidence.

**Population.** A case requires that the teacher emitted gold code A with an earlier mention of its Excludes1 partner B. All behavioural
claims are about this teacher-success-conditioned, author-approved population; none are about clinical decision quality in general.

**Hardware and routing (as run).** fp32 trainings on B200; bf16 trainings on H100 / H200 / RTX Pro 6000; vLLM generation on RTX / H100 /
H200 (not B200); HF intervention generations on x86 GPUs with the KeyMask fast path. Measured on EF-conf: vLLM ≈ 390 generated tokens per
second per RTX Pro 6000 (528 generations ≈ 2.5–2.9 h per 4B arm; the teacher ≈ 260 tok/s); HF decode 12–21 steps per second (≈ 6–20 min per
4-row slot). Explorer H200s carried A2, A3 and the development copies; AICR `rtx-batch` (1-GPU jobs start within minutes; backfill looks at
five of our pending jobs at a time, so the behavioural arms ran in resumable 4-h chunks) carried the screen, the behavioural arms and seven
of the ten causal shards; Lambda H100 boxes carried the pilot's causal half and the teacher's three EF-conf causal shards, staged from the
cluster and torn down after verified pulls. Three AICR nodes with uncorrectable-ECC GPUs were excluded.

## 2. What is tested (design)

**A1 — evidence flip (as locked, memo A1 §1b).** For each approved case, four prompts that differ only in the controlled way: (1) the
original note; (2) the *flipped* note — a minimal clinical edit of the evidence sentence(s) toward B, drafted with generative-AI assistance and retained after the credentialed author's clinical review (the generator's
word substitution was rejected on development, 0 / 30, and replaced by reviewed flips before any confirmatory output existed; the evidence
spans are the diff between the original and the flipped note, frozen by hash before any generation); (3) an *irrelevant matched edit* of
as many other-chapter clinical words as the flip changed; (4) an *order control* with A and B swapped in the candidate list. One candidate
list per case is frozen before any condition is built. Expected directions, fixed before any model runs: A, B, A, A. Every arm generates
N = 4 samples per prompt with the eval's decoding (temperature 0.6, top-p 0.95, top-k 20, 16,384 new tokens, YaRN ×2) and a sampling key
shared across conditions (pairing, not determinism); a cap hit or unclosed reasoning is invalid, scored 0 and counted. Approval is the
four-part rule per case (a valid exclusive pair; the edit supports B and no longer A; the rest coherent; the controls preserve the
judgment), by the single credentialed author who also reviewed the flips — a disclosed limitation.

*Causal dependency (as run).* Under HF generation in the decode regime (the KeyMask applied at every forward from the last prompt token),
each fixed checkpoint answers every accepted case in the original and flipped conditions clean, with the authored evidence's key positions
masked on the nominated heads (target), and with a token-matched sham mask on the same heads (control); the criterion is the loss of
directional sensitivity ΔD = D_clean − D_intervened, target against sham; L = G_sham − G_target with G the MISTILL − CoT-KD gap in D. One
operator: mean-ablation with reference means computed once on 20 development notes and fixed. Nominated sets: the teacher's L30H11 + L38H39
and its HD-002 P2C top-40; each student's own HD-S P2C top-40. Fixed checkpoints for the causal half: the teacher, bf16 MISTILL s0 and bf16
CoT-KD s0 (the lock's throughput cut). The component-necessity, random-head and random-set interventions ran on the development cases only
(pass 2; secondary, never promoted) — on development the every-position necessity ablation ran the students to the generation cap (generic
collapse), so it is a validity check, not a dependence test. Teacher and student dependencies are read separately and the causal support is
stated for the tested checkpoints.

**A2 — matched selection.** One protocol for every compared configuration: λ ∈ {0.03, 0.1, 0.3} at 493 training notes,
selection on seed 0 by validation micro-F1 (ties within 0.004 broken by M1 P2C; one step outward if the pick sits on an
edge, disclosed), test evaluated once per locked pick, three seeds at each pick. Families: MISTILL (ranked 40 heads,
attention + interaction) and a frozen random pool of 40 heads at the teacher's positions (pool 0); the uniform
all-heads attention + interaction configuration is an extension tier and a configuration comparison, not an isolation.
The full validation frontier per family is reported; test is never swept.

**A3 — fp32 replication.** Two more training seeds of the selected fp32 setting, identical to seed 0 except the seed,
with their test evaluations, own-heads chains, own-trace knock-in and prefix-edit pass. The reference is fp32 CoT-KD at
the matched seed.

**A4 — cross-family rows.** The own-trace rows missing from the cross-family table (the λ 0.01 arm(s), SmolLM3 seed 2),
paired common-note comparisons for SmolLM3 with full coverage, the both-gates intersection with raw margins, and a
coverage table for the verified-rejection subset. Descriptive; every row carries its denominator.

## 3. Baselines and comparators, and why these

| comparator | role | why |
|---|---|---|
| bf16 CoT-KD (`vanilla_bf16`, 3 seeds) | A1's primary pair against bf16 MISTILL; A2's precision parity | the paper's decisive comparison at matched precision; three seed-matched pairs make the behavioural read note-clustered over seeds |
| fp32 CoT-KD (`vanilla`, 3 seeds) | A3's reference; A1's secondary pair against the selected fp32 setting | the advertised operating point is evaluated in its own setting, with matched seeds on both sides |
| frozen random pool 0 at its pick (`mech_randheads_pool0_l0.3__s0`) | A1's generic comparator (fixed at the Stage 5 lock, replacing the uniform attention-only arm) | tuned under the same protocol as MISTILL (A2), so it is the matched generic arm; the uniform arm differs in term composition, head count and weight |
| frozen random pool 0 (3 seeds at its pick) | A2's matched comparator | tuned under the same protocol; isolates the ranking's value against *this* pool |
| teacher | A1's reference behaviour and the first causal read | the dependency is shown in teacher and student separately; no identical-head requirement |
| base student, SmolLM3 pair | descriptive in A1 — not run (throughput reserved for EF-conf and the causal half); SmolLM3 enters through A4's own-trace rows with coverage | stated as not run |

Sham masks, matched random heads and matched random sets are the intervention controls; HF clean and sham baselines
are regenerated under the same settings as every intervened run, so no number compares across the vLLM / HF paths.

## 4. Metrics — what each usually does, and what it tells us here

- **Directional sensitivity D (A1's sole primary behavioural endpoint).** Per answer v = +1 if A is present and B
  absent, −1 if B present and A absent, 0 if both, neither or invalid; D(case) = [mean v(original) − mean v(flipped)] / 2.
  A constant policy (always A, always B) scores 0; a consistent correct switch scores 1. It separates "changes its
  decision with the evidence" from "answers A more often", which a balanced accuracy cannot. Reported with a
  note-clustered interval; the case is the unit; sampling repetitions are aggregated within the case.
- **s (balanced accuracy)** = [follow(original) + follow(flipped)] / 2 — supporting, because an always-A policy scores
  0.5 and one-sided improvements move it.
- **Both / neither / invalid rates** — reported separately, since a 0 in v pools distinct failure modes; invalid
  (cap hit, unclosed reasoning) is counted, never dropped. **Paired success** over the pre-specified sampling pairs and
  **stability** (original vs irrelevant vs order control) show that the answer moves only where it should.
- **ΔD = D_clean − D_intervened** — the causal criterion: loss of directional sensitivity under the nominated
  intervention versus the same loss under controls, with the behavioural distribution, answer accuracy and validity
  alongside so that generic collapse is visible.
- **L = (G_clean − G_target) − (G_clean − G_control)**, with G the MISTILL − CoT-KD gap in D under each condition — the
  pre-specified interaction; an interval above 0 is what licenses "the tested pathway contributes to MISTILL's
  advantage"; anything else leaves the behavioural advantage and the dependencies as separate findings.
- **Own-heads P2C knock-in recovery at k = 40 / 8** (A2, A3) — DT-001's primary mechanism readout, note-clustered over
  the 150 test notes with seed-matched pairs (`m4_paired.py --cluster-notes`); means and medians stated as such.
- **Task micro-F1, per-note and corpus-level intervals** (A2, A3) — the per-note interval is a paired bootstrap over
  notes of per-note F1 differences; the corpus-level interval resamples notes and recomputes the pooled micro-F1
  (`boot_corpus_f1.py`, 10,000 resamples). Both are reported; neither is read as evidence that a task cost was avoided
  unless a margin was fixed in advance (none is).
- **Coverage** — valid-generation coverage per arm, event coverage for the secondary margin read, completed-trace
  coverage for own-trace rows; every table row names its denominator.
- **Secondary margin read** at the first generated A / B event (logit(A char) − logit(B char), 1-nat gate) — secondary
  because it conditions on the model generating such an event; reported with its event coverage.
- **Reader additions requested at the lock review (memo A1 §1b.1):** the original → flipped transition tables per arm; the decomposition
  of D into the loss of A-only and the gain of B-only answers; a category-level secondary v (any code in B's 3-character category counts
  as B); the valid-B-only follow rate, the paired success and the raw string count kept distinct; the HF backend contrast D(vLLM) − D(HF
  clean) per arm; the control sensitivities with and without the flagged case; sample-size figures labelled as normal approximations.

## 5. Results

Rewritten top to bottom as each workstream lands (host-clock dates). Nothing here is in the paper; §6 is the draft the user
reviews. Every number below reproduces from the artifact and reader named beside it (`scripts/rebuttal/README.md`, plan-3 rows).

### 5.1 A3 — the fp32 operating point over three seeds (Stage 2, closed 2026-10-15 16:13 ET)

**What was added.** Two more trainings of the selected fp32 setting (`Qwen3-4B__mech_fp32_l0.01__s1`, `__s2`: fp32 master
weights, λ 0.01 both phases, attn + inter, k 40, otherwise the tier-1 recipe) and the full read-out each tier-1 arm has:
test eval (150 `dtk` test notes, vLLM, LAS, M1), own head sets ranked on the 100 validation traces (`HD-S-<arm>`), the
teacher-forced own-heads knock-in on the test notes (`M6-<arm>`), the read side (M2 / M3), the own-trace knock-in on each
student's own completed traces (`M6own-<arm>`; the selected seed 0 had none before — built today from its test generations),
and the prefix-edit pass (`REBUTTAL/W3.2/<arm>`). References are the seed-matched fp32 CoT-KD students `Qwen3-4B__vanilla__s0–s2`.
Trajectories of both trainings were read at every refresh (no term rising, no NaN); every eval was verified by content
(metrics + LAS + M1 present, 150 generations).

**The three pre-registered fields (memo A3 §1; read 15:58 / 08:41 ET).**

| field | estimand | measured | reading |
|---|---|---|---|
| Pooled effect (primary) | own-heads P2C recovery at k = 40, MISTILL − fp32 CoT-KD, per-note mean of the three seed-matched pair differences over the 150 test notes; mean with a bootstrap-over-notes 95 % interval, sign test, Wilcoxon | **+0.030 [+0.023, +0.037]**; median +0.032; 118 notes higher / 32 lower; sign p 8.8e-13; Wilcoxon p 1.6e-12 | **positive** (interval above 0; upper bound +0.037 reported, no minimum useful gain was pre-specified) |
| Seed pattern | the three seed-matched pairs, as observed | s0 +0.041 [+0.032, +0.051] (123 / 27); s1 +0.047 [+0.037, +0.057] (121 / 29); s2 +0.002 [−0.007, +0.011] (84 / 66, p 0.16) | "positive on average across the three tested seed pairs; two pairs positive, one near zero" — levels stated as measured without a causal explanation of the third pair (means over notes: MISTILL 0.888 / 0.889 / 0.885, fp32 CoT-KD 0.846 / 0.843 / 0.883; the tables' MEDIAN convention: 0.892 / 0.897 / 0.892 → 0.894 ± 0.003 vs 0.840 / 0.848 / 0.891 → 0.859 ± 0.028, random floors 0.03–0.04) |
| Task effect | corpus-level micro-F1, MISTILL − fp32 CoT-KD, paired bootstrap over notes, seed-averaged | **−0.012 [−0.026, +0.003]** (p 0.10); per pair −0.016 / −0.005 / −0.014, each through 0; vs bf16 CoT-KD +0.032 [+0.017, +0.047] | **uncertain** — "no detected task difference"; never "preserved" |

**Secondary reads (reported, not verdict-bearing).**
- Own traces (`w35_read.py`; notes with events 123 / 125 / 124 for MISTILL, 124 / 119 / 124 for fp32 CoT-KD, of 150 — the
  coverage every own-trace number carries): own-heads recovery 0.914 / 0.902 / 0.885 vs 0.844 / 0.870 / 0.881; own − teacher-forced
  on the same notes +0.028 / +0.014 / +0.009 vs −0.004 / +0.031 / −0.004; seed pairs on shared notes +0.076 (73 / 105, p 7.8e-05),
  +0.027 (59 / 103, p 0.17), +0.003 (55 / 104, p 0.62); **pooled +0.029 [+0.006, +0.051]** over the 137 distinct notes with at least one
  available pair difference (the reader averages the available pair differences within a note; not 137 notes in every pair; 87 / 50, p 0.002)
  — the same direction and size as the teacher-forced primary, conditional on completion and measurable events.
- Prefix-edit transfer — a SEPARATE experiment on the prefix-edit readout (the edited object is the teacher-event prefix, the endpoint the
  per-note mean edit effect; it supplies neither a clinical-note evidence-flip improvement nor a causal result for A1) (`w32_seeded_transfer.py`,
  each seed's own top-2 P2C heads as the mediation set — L34H7 + L35H25 for all three seeds): per-note Δ +0.060 / +0.066 / +0.034; **pooled +0.053 [+0.042, +0.064]** (120 / 150, p 6e-14); vs the untrained base
  MISTILL +0.188 [+0.129, +0.253], fp32 CoT-KD +0.135 [+0.079, +0.197].
- M2 shortlist-region lift of the own top-16 heads — a dimensionless quantity (attention to the emitted code's chapter region within the
  shortlist, normalized by that region's token share; not nats, not clinical-note reading): −0.175 [−0.343, −0.023] / −0.166 [−0.373, +0.010] /
  −0.446 [−0.540, −0.352], pooled **−0.262 [−0.366, −0.170]** — lower under MISTILL in the pooled estimate, with negative point estimates in all
  three pairs and seed 1's interval through zero; to be stated, not hidden.
- k = 8 with the original own ranking: −0.384 / +0.079 / −0.469 (pooled **−0.258 [−0.270, −0.247]**) — **the pooled comparison reverses
  at k = 8**, so the gain is specific to the tested k = 40 setting (a required main-text qualification; it does not change the pre-specified
  k = 40 verdict and gives no licence to re-rank); the association with whether L35H26 is in the own top-8 (s1 yes; s0 / s2 end with L33H31)
  is a diagnostic, not an isolated causal explanation. P1 recovery is saturated in both
  arms (≈ 0.95; pooled +0.004 [+0.002, +0.006]).
- Observation: the own P2C contrast rankings of the three λ 0.01 seeds agree in their top seven heads (L34H7, L35H25, L35H0,
  L35H8, L35H2, L29H5, L24H21).

**What this does and does not establish (closing review 2026-10-19).** The selected setting's own-heads gain over fp32 CoT-KD is not a
one-seed result: it is positive on average across the three tested seed pairs with a tight pooled interval, and the same direction appears on
the students' own completed traces (conditional on completion) and in the separate prefix-edit experiment. One seed-matched pair is near
zero, stated as observed (levels, no causal explanation). The gain is specific to k = 40: at k = 8 the pooled comparison reverses. The task
comparison detects no difference and licenses no "preserved" / "no task cost" / "equivalent" wording (the interval includes a loss of ≈ 2.6
points); Qwen3-4B only. The M2 shortlist-region lift goes the other way.
Reader note: `m4_paired.py` printed the median, sign test and win-rate interval but not the pre-registered bootstrap interval
of the mean; commit e40bcf4 (15:57 ET, before the numbers were read) added that column and nothing else.

Artifacts (both clusters, verified by containment 16:10–16:13): `DT-001/runs|eval/Qwen3-4B__mech_fp32_l0.01__s{1,2}`,
`HD-S-…__s{1,2}`, `M6-…__s{1,2}`, `M6own-…__s{0,1,2}`, `REBUTTAL/W3.2/…__s{1,2}`, `REBUTTAL/W3.5/own/…__s{0,1,2}` (+
`summary_<arm>.json`), `REBUTTAL/W0.1/boot_corpus_f1.json` (predecessors kept as `.pre-*`), `REBUTTAL/A3/` (reader outputs).

### 5.2 A2 — matched selection (Stage 4, closed 2026-10-17 03:49 ET)

**Question.** The paper's RandHeads row compared MISTILL at its historical setting with a random head pool at one λ. The reviewer's
objection was that MISTILL's λ had been tuned and the pool's had not. A2 applies **one selection protocol to both families** and asks two
separate questions at the resulting picks: does MISTILL still recover more of the teacher's P2C events through its own heads (the
mechanism endpoint), and what happens to the task score (reported as a qualifier, never folded into the first answer).

**Protocol (pre-registered, memo A2 §1).** Both families: the tier-1 bf16 line (Qwen3-4B, 493 notes × 2 epochs, global batch 8, attention +
intermediate terms, k = 40, τ-scale 1), the grid λ ∈ {0.03, 0.1, 0.3} on seed 0, selection by **validation** micro-F1 on the 100 `tr006k`
notes with an inclusive tie band of 0.004 broken by M1 P2C; a pick on the grid's edge triggers one boundary cell one step outward,
once. Then three seeds at each pick on the 150-note test set (`dtk` / TR-008), the own-heads chain HD-S → M4 (knock-in at k = 40) and M2M3,
and two readers: `m4_paired.py --cluster-notes` for recovery, `boot_corpus_f1.py --pairs` for the task. No test sweep anywhere.

**Validation frontier (seed 0, 100 notes; micro-F1 / M1 P2C; figure `REBUTTAL/A2/frontier_val.png`).**

| λ | MISTILL (teacher-ranked heads) | RandHeads pool 0 (frozen random heads) |
|---|---|---|
| 0.01 (boundary) | 0.1270 / 0.774 | — |
| 0.03 | **0.1403 / 0.782 (pick)** | 0.1214 / 0.769 |
| 0.1 | 0.1363 / 0.796 | 0.1157 / 0.762 |
| 0.3 | 0.1292 / 0.803 | **0.1256 / 0.747 (pick)** |
| 1 (boundary) | — | 0.0781 / 0.705 |

MISTILL's pick fell on the grid's edge (λ 0.03) with a full-precision gap of 0.0040204002 to λ 0.1, just outside the inclusive 0.004 band;
the boundary cell at λ 0.01 was lower, so the pick is interior and final. RandHeads' pick fell on the other edge (λ 0.3, gap 0.0041750956 to
λ 0.03); its boundary cell at λ 1 collapsed (valid 0.77), so that pick is final too. **Tie-band sensitivity (closing review; read 2026-10-19,
`select_lambda.py --tie 0.005`, `REBUTTAL/A2/select_<family>.tie005.json`):** at a 0.005 band both picks change — MISTILL to λ 0.1 (tie 0.1 /
0.03 broken by M1 P2C) and RandHeads to λ 0.03 (tie 0.03 / 0.3), the latter on the lower edge of its evaluated grid, where the alternative rule
would have required an untrained λ 0.01 extension. This is selection sensitivity over the already evaluated cells, not an alternate
selection-and-testing protocol; the test comparison below is conditional on the locked 0.004 rule and is never presented for the alternative
picks. Approved disclosure: "The locked 0.004 tie band selected λ = 0.03 for MISTILL and 0.3 for RandHeads pool 0. A secondary 0.005-band
check on the existing validation cells instead selects 0.1 and 0.03; the latter is an unextended lower-boundary choice. The reported test
comparison therefore remains conditional on the locked selection rule."
Task F1 and M1 P2C move in opposite directions along λ for MISTILL (F1 peaks at 0.03, P2C rises to 0.803 at 0.3); RandHeads is
non-monotone in F1 and falls in P2C with λ.

**Test cells at the picks (150 notes; micro-F1 / M1 P2C on the 147 notes with events).** MISTILL λ 0.03: s0 0.1690 / 0.789, s1 0.1524 /
0.790, s2 0.1443 / 0.790. RandHeads pool 0 λ 0.3: s0 0.1258 / 0.750, s1 0.1238 / 0.752, s2 0.1210 / 0.752. Own-heads P2C recovery at k = 40
under the tables' MEDIAN convention (random floors in parentheses): MISTILL 0.877 / 0.884 / 0.878 → 0.880 ± 0.004 (0.03); RandHeads 0.819 /
0.819 / 0.824 → 0.821 ± 0.003 (0.04) — the paired analysis below uses means over notes, and its paired mean Δ is a separately labelled
quantity, not the difference of the median summaries. The s0 cells were trained on AICR / Explorer, the seeds on
Lambda 1× H100 boxes (every box pulled back with containment checks and terminated).

**Recovery at the picks (the pre-registered test).** Own-heads normalized P2C recovery at k = 40 (M4: margin recovery per event, summarized
over notes — never an event fraction), paired per note (means over notes), MISTILL − RandHeads:

| pair | mean MISTILL / RandHeads | Δ [95 % bootstrap over notes] | notes higher / lower |
|---|---|---|---|
| s0 | 0.873 / 0.811 | +0.062 [+0.049, +0.075] | 123 / 27 |
| s1 | 0.878 / 0.808 | +0.070 [+0.057, +0.083] | 125 / 25 |
| s2 | 0.875 / 0.812 | +0.063 [+0.049, +0.076] | 119 / 31 |
| **note-clustered (mean of 3 pairs per note)** | — | **+0.065 [+0.053, +0.077]** | 125 / 25 (sign p 3.4e-17) |

**Task qualifier.** Corpus micro-F1, MISTILL − RandHeads at the picks, paired bootstrap over notes, seed-averaged **+0.032 [+0.019,
+0.044]** (per pair +0.043, +0.029, +0.023; every interval above 0).

**Verdict: outcome (A) with the qualifier *improvement on both endpoints* (approved by the closing review 2026-10-19).** Under matched
validation selection MISTILL at λ 0.03 exceeds frozen RandHeads pool 0 at λ 0.3 in own-heads normalized P2C recovery at k = 40 (mean paired Δ
+0.065 [+0.053, +0.077], the three seed pairs averaged within each of 150 test notes — the note is the unit, never "450 observations"; every
pair positive) and in corpus micro-F1 (+0.032 [+0.019, +0.044]; versus RandHeads, not a task claim versus matched-precision CoT-KD). **Scope:**
evidence for ranked supervision under matched tuning against ONE frozen random pool in the tested Qwen3-4B bf16 setup (three training seeds
are not three pools); because the selected λ differ, the comparison is between configurations after the declared tuning procedure, not head
identity at a fixed λ; the note bootstrap conditions on the tested seeds, settings and pool; neither generic attention supervision in general
nor all random pools is ruled out; conditional on the locked selection rule.

**Secondary reads (disclosed, no claim).** k = 8 recovery +0.114 [+0.104, +0.124] (the gap is larger at the sharper head set). **M2
shortlist-region lift of the own top-16 heads −0.426 [−0.650, −0.261] — a dimensionless quantity (attention to the emitted code's chapter
region within the shortlist, normalized by its token share; not nats, not attention to the clinical note); RandHeads is *higher* (4.35 vs
3.92).** Stated as: RandHeads has the higher shortlist-region M2 lift despite the lower own-heads recovery; M2 says nothing about clinical
evidence reading and does not bear on A1. P1 recovery −0.011 [−0.014, −0.007] (0.952 vs 0.963, both saturated). Scope: Qwen3-4B, the bf16
tier-1 line, one frozen pool (pool 0), the 150-note test set.

**Where things are.** Trainings `DT-001/runs/Qwen3-4B__mech_l{0.01,0.03,0.3}__s0`, `…mech_l0.03__s{1,2}`, `…mech_randheads_pool0_l{0.03,0.1,0.3,1}__s0`,
`…pool0_l0.3__s{1,2}`; validation and test evals under `DT-001/eval/`; chains `HD-S-<arm>/`, `M6-<arm>/`; readers' outputs
`REBUTTAL/A2/select_*.json`, `boot_corpus_f1_a2.json`, `m4_paired_M6_*.md`, `frontier_val.{png,pdf}` — all on AICR and Explorer.

### 5.3 A1 — evidence-flip pilot, the Stage 5 lock and the confirmation cohort (Stage 5 closed 2026-10-17 21:59 ET; Stage 5b closed 2026-10-18 22:24 ET)

**Question.** Does a student trained with MISTILL follow the evidence in the note more reliably than a CoT-KD student, and does the
nominated attention pathway carry that sensitivity? The instrument: for an emitted-gold code A with an Excludes1 partner B, four conditions
of the same note — original, the author-reviewed (drafted with generative-AI assistance and retained after the author's clinical review; provenance confirmed by the author 2026-10-21) flip toward B, an irrelevant matched edit, and the candidate list with A and B swapped —
sampled N times; the primary endpoint D = [mean v(original) − mean v(flipped)] / 2 with v ∈ {+1 A, −1 B, 0 neither / both / invalid}
(memo A1 §1.3). The causal half masks the evidence-key positions on the nominated heads (target) against a token-matched sham on the same
heads, under HF generation in the decode regime; L = (G_clean − G_target) − (G_clean − G_control) with G = D_MISTILL − D_CoT-KD.

**How the generator was settled (development only).** Two automatic flip generators were rejected by the author's four-part approval rule
(0 / 30 twice: sibling-code pairs failed mutual exclusivity; word-substitution flips failed "evidence actually changes direction"), so the
flipped condition became **author-reviewed** (memo A1 §1.1a item 6): scripts propose the case and the controls, the flipped note is drafted
with generative-AI assistance and retained after the credentialed author's clinical review, frozen by hash before any generation. On the
development notes 30 proposals → 20 flipped notes → 19 approved.

**Pilot results (19 cases / 19 patients, N = 4; nothing claimed).**

| | teacher Qwen3-14B | MISTILL bf16 s0 | CoT-KD bf16 s0 |
|---|---|---|---|
| D, behavioural (vLLM) [95 % CI] | +0.487 [+0.329, +0.645] | +0.224 [+0.132, +0.322] | +0.257 [+0.164, +0.355] |
| follow original / flipped | 0.750 / 0.355 | 0.368 / 0.171 | 0.395 / 0.197 |
| D, HF clean | +0.487 | +0.283 | +0.178 |
| ΔD sham / target (own top-40) | −0.013 / +0.079 [−0.033, +0.197] | +0.066 / +0.132 [+0.013, +0.243] | −0.033 / −0.026 |
| target − sham | +0.092 [−0.007, +0.197] | +0.066 [−0.046, +0.171] | +0.007 [−0.086, +0.099] |

ΔD MISTILL − CoT-KD (behavioural) −0.033 [−0.092, +0.020]; L (target / sham) +0.059 [−0.072, +0.191], not supported. (Numbers under the corrected scoring of 22:28 ET Oct 17: the first read had scored B answers as "neither" wherever the inserted B lay outside the scoring inventory, 10 of 19 cases — memo A1 §1.1a item 7; the v1 reads are preserved.) **What the pilot
established:** the generation and intervention pipeline is operational and detects signed changes in the A / B response distribution (the
teacher follows the original evidence in three answers of four and emits A in 17 % under the flip; controls agree with the original in 67–80 %
of answers), the HF path reproduces the behavioural level, and validity holds under decode-regime masking (invalid ≤ 0.04 teacher, ≤ 0.12
students); semantic measurement validity remains limited (author approval supports the labels; author-as-generator is the disclosed limitation). **What it also showed:** exact-code switching is partial — the teacher names the exact B in a third of its flipped answers, the students in
17–20 % — so a category-level secondary score is reported beside the exact-code primary; every-position mean-ablation of the
students' top-40 runs every generation to the cap (generic collapse), so component necessity is a validity check, not a dependence test;
and on development the two students are not distinguished.

**Instrument engineering recorded before any slot was read.** On Hopper GPUs PyTorch's SDPA dispatched to cuDNN, which recompiled a kernel
per decode step (0.2 steps/s) — disabled; masked slots then ran at 8.5 steps/s because an explicit mask forces the KV cache to be expanded
to every query head — a GQA-folded fast path (same attention, byte-identical tokens on the RTX for both model sizes; test 6) restored
12–16 steps/s and is the Stage 7 implementation. Pilot HF generation ran as six Lambda H100 shards, the behavioural half on
Explorer H200s.

**The lock (memo A1 §1b, committed before any confirmation draw; stamp eb4573c).** N = 4; δ = 0.10 with n = 14 at 80 % power under the corrected
scoring (SD(ΔD) 0.131; the lock brief saw 0.109 / n 10), the draw planned for ≥ 30 approved cases; 300 notes with tr006 and dt excluded by note and subject, one case per patient,
Excludes1 partners with curated pairs first, P2C cap 20, authored flips, four-part approval; swap control; exact-code primary + category
secondary; cap 16,384; decode regime with the development reference means; behavioural arms = 14 checkpoints, causal = clean / sham /
target on the teacher and the bf16 s0 pair (random controls secondary on 10 cases if budget remains); the shortlist retriever retrained
with the confirmation subjects excluded (RT-003e). Outcome reading unchanged (§1.5).

**The confirmation cohort EF-conf (Stage 5b, closed 2026-10-18 22:24 ET; everything under LOCK.json dde9720 = memo §1b).** Draw 22:07 ET
Oct 17: 300 notes / 300 subjects, disjoint from tr006 / tr006k / dt / dtk by note and by subject (manifest sha 79acb10a…). Retriever
retrained with the EF-conf subjects excluded (RT-003e, 22:41); shortlist 300 / 300 (23:11); teacher eligibility-screen traces TR-010e
(Qwen3-14B, vLLM, TR-008's decoding, 16,384 cap, YaRN ×2; 300 / 300, 02:01 Oct 18; screen output only, never shown to the author).
Proposals under the locked eligibility rule (02:05 / rerun 02:13 byte-identical after an export fix): 5,563 candidate P2C events → 406
candidate pairs → **232 proposals**, one per patient (174 candidate attempts rejected — no A evidence 118, no Excludes1 partner 53, no B words 3 — attempt counts, not patients, since a failed attempt does not exclude its patient from a later valid proposal; 68 patients retained no proposal; unit corrected per the user's closing assessment 2026-10-21). The locked rule yields more than the ≈ 45–50 planned, so the author fixed K = 60 before opening any case (first 60 in draw
order) and, after authoring them (25 edited, 35 unchanged), raised K to 80 before any generation, build or freeze (dated §1b.1 amendments;
adaptive on the author's own yield only). Authored flips 33 / 80 (one-case technical trial first; both the unchanged- and the changed-file
builder paths exercised in scratch builds); FROZEN.txt over all 232 flipped files 21:49:53 (sha ea37b14d…); the authored build bound to the
exact first-80 proposals by `selection_first_80.json` (sha of the proposals file d52c6317…): reviewed 80 = built 33 + author-unchanged 47,
sets `ef_conf_*` × 33, 33 approval sheets, 80-row ledger. The author's ledger (22:18): **33 accepted, 47 excluded** (rule3_coherence 40,
rule1_pair 5, rule2_evidence 2). `freeze` 22:24:27 verified identities (ledger = selection = the first 80 of the unchanged proposals file;
built ⊆ selection; every accepted case with all four sets) and recorded 80 = 33 + 47 and 232 = 80 + 152 not reached (`efconf/cohort_row.json`,
frozen ledger md5 a2331fc3…). No evaluation output exists. Flagged before generation (memo §1b.1 handling note, awaiting the user's
confirmation): four sham-token deficits in four cases, three in the irrelevant condition (which the causal half never masks), one in a
flipped row (position 40, deficit 5); one control-word shortfall (position 55, 33 of 34); three insertion-only flips (positions 21, 60, 71)
whose original-condition masks are empty — a stated limitation of the causal read plus a pre-specified sensitivity L over the other 29.
Artifacts: `REBUTTAL/A1/efconf_prop/` (proposals, `authored/` frozen, `selection_first_80.json`), `REBUTTAL/A1/efconf/` (cases, sheets,
ledger + frozen copy, cohort row), `data/mimic4/ef_conf_*/`, `data/mimic4/ef_conf_corpus/`, `artifacts/RT-003e/`, `artifacts/TR-010e/`,
`LOCK.json`; the pilot under `REBUTTAL/A1/pilot_dev30_au2/`. Stages 6 and 7 run on the 33 accepted cases.

### 5.4 A0 — reporting reconciliation (Stage 1, closed 2026-10-18 00:22 ET) and A4's CPU parts

**A0 (paper repo; no compute).** Closed on stamp branch `rebuttal-revision-2` after the user's prose review (Oct 17: seven of fourteen
items changed) and re-review (Oct 18: approved for 6cda5c7 plus small local copy corrections, stamp 0176629). What the paper now says, on
the branch only (the merge to `main` and the release refresh are Stage 8): §4.3 "no detected task difference at matched precision"
(heading, close, abstract); §4.5 / App. M "event-local attention supervision increases the student's own-heads causal recovery" with no
attribution of the task advantage to the ranking and no dose sentence; App. E's replacement controls described as non-detection ("both
string-copy controls also lower it, and the paired comparisons detect no difference between the tested replacement classes"); App. L.3's
P2 reversal note-clustered; App. L.4 own-trace coverage per arm (119–138 of 150 Qwen3-4B; 41–75 SmolLM3-3B, 40–75 once the s2 row enters), the 0.031 bound scoped to
the trained Qwen3-4B arms at k = 40 with the base (+0.080) and the k = 8 readout stated, SmolLM3 as per-arm completed-trace changes
("the advantage persists on the completed traces"); App. K's corpus-vs-per-note bound 0.012 with the one zero-exclusion exception
(fp32 MISTILL vs bf16 MISTILL); Table 41 note-clustered (100 task notes, 99 with M1 events): task +0.012 [−0.001, +0.025], 54 / 37 / 9,
sign p 0.09 — the pilot's task edge is not supported with the note as the unit; M1 P2C +0.024 [+0.017, +0.031], 79 / 12 / 8; P1 −0.007
[−0.010, −0.004], 21 / 55 / 23; P2 −0.003 [−0.007, +0.001]; Table 53 (claim / evidence / limitation) in App. N. Every number went through
the pipeline with A3's unreviewed seed cells excluded (`PN_EXCLUDE_RUNS`, `PN_W01_JSON`): among existing macros only the corpus bound
changed (0.011 → 0.012), 61 macros added, every generated table byte-identical to 0458608. Build 78 pp, main text ends p. 10; presubmit
21 PASS / 4 WARN / 1 FAIL (the deferred release-currency check). Readers: `pilot_compare.py clustered` (seed-pair differences averaged
within each note, bootstrap over notes, exact sign test; its pooled form reproduces the previous hand macros exactly).

**A4's CPU parts (ran 2026-10-15 as A0.5(c)–(e); memo A4 §2–§5; reviewed with Stage 1).** SmolLM3 own-trace pairs on common completed
notes: k = 40 MISTILL − bf16 CoT-KD (seed 0) +0.562 [+0.324, +0.860] on 24 notes, MISTILL − fp32 CoT-KD (seed 1) +0.271 [+0.092, +0.445]
on 26 (24 and 26 notes: the actual supports); k = 8 −0.027 / −0.136; coverage 41–75 notes with measurable own-trace events of 150 per arm
(40–75 with the s2 row), the all-note task score beside. Both-gates intersection
(teacher-forced P2C k = 40, SmolLM3 MISTILL s0 − bf16 CoT-KD s0): +0.324 [+0.289, +0.359] on 3,128 of 5,529 aligned events (per-arm
gates on the same events +0.288, the paper's cell), raw top-40 knock-in margins +2.61 vs +0.57 nats; at k = 8 no consistent MISTILL − CoT-KD
advantage in this teacher-forced both-gates contrast (a different contrast from the own-trace within-arm change); the Qwen3-4B
seed-0 sanity pair matches the paper. Verified-rejection coverage: 181 labeled events over the listed Qwen3-4B arms and two metrics;
SmolLM3, the λ 0.01 arm, k = 8 and M2 are not covered, and the text says so. **GPU rows:** the Qwen3-4B λ 0.01 own-trace cells exist
from A3's chains (coverage 123 / 125 / 124; §5.1, §6 draft) and await the user's review; `SmolLM3-3B__mech__s2`'s own-trace row ran at Stage 6 (2026-10-19): own-heads recovery at k = 40 on its own completed traces 0.904 (random floor 0.113) vs 0.724 teacher-forced on the same 40 notes, +0.181 from the unrounded values (25 / 40 higher; sign p 0.154, so a higher observed mean rather than a resolved increase); at k = 8 own − TF +0.032. Coverage: **41 traces complete, 40 with measurable P2C events** (the denominator of the statistic). A within-arm comparison with no seed-matched CoT-KD counterpart (there is no SmolLM3 CoT-KD s2), conditional on completion and measurable events; levels across arms on different completion sets are not a controlled cross-arm effect. Approved row prose: "SmolLM3 MISTILL seed 2 has 41 completed traces out of 150, of which 40 support the P2C recovery measurement. On those 40 notes, mean own-trace k = 40 recovery is 0.904 versus 0.724 under teacher forcing on the same notes (paired mean change +0.181). This descriptive within-arm comparison has no seed-matched CoT-KD counterpart and is conditional on completion and measurable events."

### 5.5 A1 — the evidence-flip test on EF-conf (Stage 6 closed 2026-10-19 13:13 ET; Stage 7 closed 21:31 ET) — outcome (C)

**What ran.** On the frozen confirmation cohort (33 accepted authored cases, one per patient; §5.3) every locked checkpoint — the teacher,
bf16 MISTILL s0–s2, bf16 CoT-KD s0–s2, fp32 MISTILL λ 0.01 s0–s2, fp32 CoT-KD s0–s2 and the generic comparator (A2's RandHeads pool 0 λ 0.3
s0) — generated N = 4 answers per case under each of the four conditions (original / authored flip / irrelevant matched edit / order control)
with the eval's decoding, the paired seed key shared across conditions: 14 × 528 generations on AICR rtx-batch (one arm on Explorer), verified
by file counts and held on both clusters. Scoring is the exact-code v (+1 A only, −1 B only, 0 otherwise, invalid = 0 and counted); D(case) =
[mean v(original) − mean v(flipped)] / 2; the case is the unit; percentile bootstrap over cases; exact sign test.

**The locked primary is not detected.** bf16 MISTILL s0–s2 − bf16 CoT-KD s0–s2, seed-matched pairs pooled per case: ΔD **+0.019 [−0.023,
+0.061]**, median 0, 15 higher / 13 lower / 5 tied, sign p 0.85 (Wilcoxon 0.31); per pair +0.038 [−0.034, +0.114], +0.049 [−0.027, +0.114],
−0.030 [−0.102, +0.045]. Precision (a normal approximation on the observed case-level SD — a precision statement, not an exact power
guarantee for the locked bootstrap / sign-test decision): SD of the pooled per-case difference 0.125 → approximate detectable δ 0.061 at n 33,
below the pre-registered δ 0.10. The fp32 secondary pair is likewise not detected: −0.006 [−0.057, +0.042].

**The locked pipeline operated as specified** (the development pilot was calibration and an operational check, not a validation of a general
semantic-use assay; closing review item 3). The teacher shows positive directional sensitivity with incomplete switching: D +0.511 [+0.398,
+0.621], s 0.568, it adopts the flipped answer in 0.447 of the flipped outputs and succeeds on both sides in 0.333 of the sample pairs,
invalid outputs ≤ 0.03. D is a directional-sensitivity score, not counterfactual accuracy or a fraction of correct switches. Every student arm sits well above 0 and far
below the teacher: bf16 MISTILL +0.242 / +0.223 / +0.178, bf16 CoT-KD +0.205 / +0.174 / +0.208, fp32 MISTILL +0.269 / +0.273 / +0.265, fp32
CoT-KD +0.258 / +0.280 / +0.288, RandHeads +0.170 (invalid 0.06–0.26). The students' D is mostly the loss of A after the flip rather than the
adoption of B (share of D from gaining B 0.15–0.31; the teacher 0.43; bf16 MISTILL follow-flipped 0.083–0.098, paired success 0.053). Two
control statistics, correctly named (closing review item 1): the agreement of the control condition's v with the ORIGINAL condition's v at the
same sample index (`agree_*`; matching wrong answers and matching zeros count) is 0.54–0.78, and the expected A-only rate under each control
(`expected_rate_*`) is 0.34–0.67 (teacher 0.644 / 0.674; MISTILL s0 0.508 / 0.485; CoT-KD s0 0.455 / 0.341); on the 32 cases without the one
control-word-shortfall case the agreement moves ≤ 0.015 and the expected rate ≤ 0.020, and D is untouched by construction. The
category-level secondary (3-character category; 31 cases) tells the same story as the exact-code primary.

**Reading against the pre-registration (memo A1 §1.5; PLAN §1.2).** The behavioural condition of outcome (A) — a higher D for MISTILL with
p < 0.05 and an effect of at least δ — is not met (approximate detectable δ 0.061). That is outcome **(C)** for the behavioural claim —
"evidence-use transfer was tested on this population and not detected" — unless the causal half (Stage 7) shows a selective pathway
effect in teacher and student, in which case the pair of results is **(B)**, two separate results. "Not found" never becomes "does
not transfer"; the recoverability / task dissociation stays the finding. The letter is assigned at the Stage 7 read. Nothing from this
section is in the paper; §6 carries the candidate sentences after the user's review.

**The causal half (Stage 7).** Under HF `generate` in the decode regime (the KeyMask fast path on, N = 4), each fixed checkpoint answered
every accepted case in the original and flipped conditions three ways: clean; with the authored evidence's key positions masked on the
nominated heads during generation after a clean prefill (target); with a token-matched sham mask on the same heads (control). **What this
intervenes on (closing review item 4):** the nominated heads' direct reading of the evidence keys at decode time — evidence already propagated
into other cached positions during the clean prefill remains accessible, so the test covers this direct reading route, not every use of the
evidence or of those heads. The staged development reference means enter only the necessity / random-set operators, which were not run in
confirmation under the amended scope; no random-head or component-necessity control exists for Stage 7, so the sham tests position
specificity on the same heads, not the unique importance of the ranked heads. Checkpoints: the teacher and the bf16 seed-0 students only
(no fp32, no three-seed causal replication). YaRN ×4 for the teacher under both execution paths and ×2 for the students; the eligibility
screen ran at ×2. The teacher's
nominated sets are the named pair L30H11 + L38H39 and its HD-002 top-40; each student's is its own HD-S top-40. The criterion is the loss of
directional sensitivity, ΔD = D_clean − D_intervened, target against sham.

| arm | set | HF clean D | sham ΔD | target ΔD | target − sham |
|---|---|---|---|---|---|
| teacher | named pair | +0.413 [+0.277, +0.538] | −0.064 [−0.140, +0.008] | −0.087 [−0.163, −0.011] | −0.023 [−0.091, +0.045] |
| teacher | own top-40 | +0.413 | −0.049 [−0.114, +0.015] | −0.019 [−0.102, +0.061] | +0.030 [−0.049, +0.106] |
| bf16 MISTILL s0 | own top-40 | +0.254 [+0.167, +0.341] | +0.095 [+0.019, +0.170] | +0.098 [+0.019, +0.182] | +0.004 [−0.068, +0.076] |
| bf16 CoT-KD s0 | own top-40 | +0.201 [+0.140, +0.261] | +0.011 [−0.045, +0.072] | +0.053 [−0.011, +0.114] | +0.042 [−0.011, +0.095] |

No arm loses directional sensitivity selectively when the evidence keys of its nominated heads are masked: every target − sham interval
includes 0. The pathway-to-benefit contrast L = G_sham − G_target (G = D_MISTILL − D_CoT-KD on the top-40 set) is −0.038 [−0.121, +0.045] over
the 33 cases, not supported (L is the difference of the two student contrasts and cannot by itself establish a null in either student or the
teacher; the per-arm table stays beside it); over the 29 cases without an empty original-condition mask or a sham deficit it is −0.034
[−0.129, +0.060] — the qualitative non-detection conclusion is unchanged while the estimates and intervals move (positions 21, 60 and 71 are
insertion-only edits whose original-side masks are empty, so those arms equal clean by construction on that side; position 40 has a
flipped-side target / sham mismatch of 21 vs 16 tokens, the one exception to "token-matched"; position 55's control-word shortfall is a
behavioural-control matter with its separate 32-case sensitivity). Validity holds under every intervention (invalid ≤ 0.05 teacher, ≤ 0.12
students). **Execution-path offset:** the teacher's D is 0.511 under the vLLM path and 0.413 under HF clean, a paired difference of +0.098
[+0.019, +0.174]; for the students no offset is detected (−0.011 [−0.102, +0.083]; +0.004 [−0.068, +0.080]) — not "HF reproduces vLLM". Every
causal contrast is HF against HF, so the vLLM level is not subtracted into ΔD or L; the causal non-detection is nevertheless specific to the HF
execution setup, and mixed hardware and sampling paths prevent attributing the offset to the software backend alone. Two things are observed,
not tested: on MISTILL's own top-40 either mask lowers D by about 0.10 — a non-specific sensitivity to both tested masks on those heads — and
on the teacher either mask slightly raises D. Precision, stated separately from the behavioural half: SD(L) 0.251 → detectable L 0.122 at n 33
(the lock planned on 0.154 at 30); target − sham detectable 0.077–0.115.

**Verdict (memo A1 §5; approved as a scoped non-detection by the closing review 2026-10-19): outcome (C).** Evidence-use transfer was
tested on this population and not detected — neither the behavioural primary (pooled ΔD +0.019 [−0.023, +0.061]; approximate detectable δ
0.061) nor a selective dependence on the nominated evidence-reading path, in the teacher or in the students: no selective effect DETECTED,
not "no selective effect". Neither sentence of (A) is licensed; "the tested pathway contributes to MISTILL's advantage" is unsupported (no
established behavioural advantage in this comparison). The scope is the tested checkpoints (teacher + bf16 seed 0 for the causal half), the
teacher-success-conditioned, author-approved EF-conf population (300 drawn → 232 proposals → 80 reviewed = 33 accepted + 47 excluded; 152
not reached; K 60 → 80 adaptive on authoring yield before any confirmatory output, dated amendments), and the decode-time direct reading
route; the precision is stated; "not found" never becomes "does not transfer"; the test supplies no positive evidence of semantic pathway
transfer. The paper's claim remains own-heads causal recovery; §6 below drafts the
limitation sentence and the appendix. Provenance: teacher shards 0–2 on Lambda H100 boxes, shard 3 and both students on AICR RTX Pro 6000,
one owner per shard, merged with coverage against the frozen ledger, two-sided on Explorer.

## 6. What the paper should say — draft for the user's review

Every sentence below is the closing reviews' approved wording (2026-10-19); it is staged on `rebuttal-revision-2` through
`paper_numbers_rebuttal.py` (new result ids; App. N rows) and enters the paper only after the user's review of that diff.

- **A1 (outcome (C)), §6 limitations:** "Whether the recovered mechanism is *used* is a separate question. On 33 patient-disjoint,
  teacher-success-conditioned, approved evidence-flip cases, MISTILL showed no detected improvement over CoT-KD in directional sensitivity
  (bf16, three seed-matched pairs: ΔD = +0.019 [−0.023, +0.061]). Decode-time masking of evidence keys through nominated teacher heads and
  the bf16 seed-0 students' own top-40 heads yielded no detected target-versus-sham effect; the training-benefit interaction was L = −0.038
  [−0.121, +0.045] (App. X). These tests do not establish improved evidence-dependent decisions through the tested routes; the causal test
  leaves evidence propagated during prefill accessible." **App. X (new):** design and dated amendments (K 60 → 80 adaptive; teacher-screen
  success conditioning; screen traces withheld during authoring; Excludes1 as a proposal aid); the exact accounting 300 / 232 / 80 = 33 + 47 /
  152; the behavioural table with switching rates, validity and both control statistics under their correct names; the per-arm causal table
  with the L / G values; the 29-case sensitivity (positions 21 / 60 / 71 / 40) and the separate 32-case control sensitivity (position 55); the
  execution-path offset; precision (behavioural 0.061 as a normal approximation; causal 0.122 and 0.077–0.115) and the intervention's limits.
  Distinct result ids for the behavioural, causal and cohort records; the claims table names the tested scope.

- **A3, §4.4 (fp32 operating point), replacing the one-seed sentence:** "At the selected fp32 setting (λ = 0.01), MISTILL increases
  own-heads normalized P2C recovery at k = 40 on average across three seed-matched comparisons with fp32 CoT-KD (mean Δ = +0.030 [+0.023,
  +0.037], note-clustered over 150 test notes). The seed-pair effects are +0.041, +0.047 and +0.002; the third pair's interval includes zero
  [−0.007, +0.011]. The corpus micro-F1 difference is −0.012 [−0.026, +0.003], so no task difference is detected. The gain is specific to the
  tested k = 40 setting; at k = 8 the pooled comparison reverses."
- **A3 tables:** the fp32 λ 0.01 rows of `tab:main` / `tab:mech` / `tab:app-mech-seeds` become three-seed cells under the established MEDIAN
  convention (0.892 / 0.897 / 0.892 → 0.894 ± 0.003 vs fp32 CoT-KD 0.840 / 0.848 / 0.891 → 0.859 ± 0.028; random floors kept; the paired mean
  +0.030 separately labelled; the λ 0.1 fp32 row NOT replaced; task / fidelity / M1 from all three evaluations, task mean 0.176, the one-seed
  marker removed; §4.3, §4.4, App. I.4 and the corpus-interval table synchronized); the own-trace table gains separate per-seed λ 0.01 rows
  (own 0.914 / 0.902 / 0.885 vs TF 0.885 / 0.888 / 0.876; 123 / 125 / 124 measurable notes) plus the labelled pooled MISTILL − fp32 CoT-KD
  line (+0.029 [+0.006, +0.051] over 137 distinct notes); the prefix-edit λ 0.01 pair (+0.053 [+0.042, +0.064]) identified as the separate
  prefix-edit experiment. **Appendix:** the k = 8 reversal (−0.258 [−0.270, −0.247]; pairs −0.384 / +0.079 / −0.469) and the M2 sentence
  (dimensionless shortlist-region lift −0.262 [−0.366, −0.170]; seed 1's interval through zero). **App. N:** R-D22 stays as the historical
  selection / one-seed record; the replication gets a new id. Wording rules: never "preserved" / "no task cost" / "equivalent"; never "two
  of three seeds replicate" as a downgrade; the near-zero pair stated as observed; Qwen3-4B only.
- **A2 (outcome (A)), §4.5 / App. M — the approved integration wording:** "Under matched validation selection, MISTILL at λ = 0.03 exceeds
  frozen RandHeads pool 0 at λ = 0.3 in own-heads normalized P2C recovery at k = 40 (mean paired Δ = +0.065 [+0.053, +0.077], three seed pairs
  averaged within each of 150 test notes) and corpus micro-F1 (+0.032 [+0.019, +0.044]). This comparison is conditional on the declared
  selection rule and the tested random pool; the validation frontier and tie-band sensitivity are reported in Appendix M." The matched
  comparison becomes primary; the historical single-λ comparison stays in the appendix / result record with its original scope. App. M gains
  a matched-selection table (`tab_matched.tex`: the validation cells per λ with both bands' picks, the six test cells under the median
  convention with random floors and explicit three-seed labels, the distinctly labelled paired-Δ lines, the task Δ) and the frontier figure
  (caption "same initial grid plus the same extension rule"; panel label "within 0.004 of best validation F1"), with the approved tie-band
  disclosure sentence beside it. M2 as one sentence: dimensionless shortlist-region lift on the own top-16 heads, −0.426 [−0.650, −0.261],
  RandHeads higher (no "nats"). M1 on 147 notes. App. N: BOTH the recovery and the task result registered (two ids).
- **A4 (descriptive), Table 49 / App. L.4 — approved:** the SmolLM3 seed-2 own-trace row with the approved prose ("SmolLM3 MISTILL seed 2
  has 41 completed traces out of 150, of which 40 support the P2C recovery measurement. On those 40 notes, mean own-trace k = 40 recovery is
  0.904 versus 0.724 under teacher forcing on the same notes (paired mean change +0.181). This descriptive within-arm comparison has no
  seed-matched CoT-KD counterpart and is conditional on completion and measurable events."); the SmolLM3 coverage range 40–75; the k = 8
  within-arm change +0.032 stated as such (no unqualified "no k = 8 gain"); the existing common-note comparisons at their supports (24 and 26
  notes); the λ 0.01 per-seed rows with the A3 ledger; the verified-rejection coverage table as staged at Stage 1.
- **Stage 8 status (2026-10-19 23:30 ET):** the four closing reviews received and applied to the memos (stamp 55bd037); the pipeline block
  `run4` added (code 4b15e25: A3 / A2 / A1 / A4 macros, `tab_matched.tex`, `tab_ef_behav.tex`, `tab_ef_causal.tex`, the three-seed λ 0.01 rows,
  the own-trace rows); the paper edits staged on `rebuttal-revision-2` for the user's diff review — nothing merged, no release refresh yet.

## 7. Reproducing

On AICR with `source slurm/site-aicr.sh` and `A=$MISTILL_DURABLE/artifacts` (CPU reads under `srun -p cpu`):
- primary: `python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes --markdown
  --pairs Qwen3-4B__mech_fp32_l0.01__s0:Qwen3-4B__vanilla__s0,Qwen3-4B__mech_fp32_l0.01__s1:Qwen3-4B__vanilla__s1,Qwen3-4B__mech_fp32_l0.01__s2:Qwen3-4B__vanilla__s2`
  (`--k 8`, `--kind P1`, `--m2` for the secondary rows);
- task: `python scripts/boot_corpus_f1.py --artifacts $A --out $A/REBUTTAL/W0.1/boot_corpus_f1.json`;
- own traces: `python scripts/rebuttal/w35_read.py --artifacts $A --arms <the six arms> --pairs mech_fp32_l0.01:vanilla`;
- edit pass: `python scripts/rebuttal/w32_seeded_transfer.py --root $A/REBUTTAL/W3.2 --student Qwen3-4B --pairs mech_fp32_l0.01:vanilla --base base`;
- launchers: `scripts/rebuttal/plan3/a3_launch.sh`, `slurm/dt001_s6_chain.sh`, `plan3/a3_owntrace.sh` (`EVAL_SUFFIX=_test` for a
  sweep-named seed 0), `slurm/rebuttal_stage6.sh`, the waiters `plan3/a3_s1_m2m3_waiter.sh` / `plan3/a3_sets_to_aicr.sh`; job
  records in the LOGBOOK (2026-10-15 run records).

**A2:** `python scripts/select_lambda.py --eval-dir $A/DT-001/eval --family mech --json REBUTTAL/A2/select_mech.json` and `--family
mech_randheads_pool0` (the validation frontiers and picks at the locked 0.004 band); the same with `--tie 0.005 --json
REBUTTAL/A2/select_<family>.tie005.json` (the disclosed sensitivity, 2026-10-19); the recovery read `python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 40 --min-range 1.0
--cluster-notes --pairs Qwen3-4B__mech_l0.03__s0:Qwen3-4B__mech_randheads_pool0_l0.3__s0,…s1:…s1,…s2:…s2`; task `boot_corpus_f1.py` →
`REBUTTAL/A2/boot_corpus_f1_a2.json`; the frontier figure `python scripts/rebuttal/plan3/a2_frontier_plot.py`; trainings via
`slurm/rebuttal_stage2.sh` (λ-named arms) on Explorer and `plan3/lambda_a2_box.sh` on Lambda.

**A1 (EF-conf), in order:** the lock `python scripts/rebuttal/ef_build_cohort.py lock --commit <stamp §1b sha>` → `LOCK.json`; the cohort
`bash scripts/rebuttal/plan3/efconf_pipeline.sh` (draw → RT-003e retriever → shortlist → TR-010e screen → proposals + authoring export);
the author's flips per `plan3/EFCONF_AUTHORING.md`; `bash scripts/rebuttal/plan3/ef_freeze_authored.sh`; `ef_build_cohort.py authored
--limit-cases 80` (the selection manifest `selection_first_80.json`); the author's ledger; `ef_build_cohort.py freeze` (identities verified);
the behavioural half `ef_arm.sbatch STAGE=gen` per arm (`plan3/ef_gen_aicr_watch_efconf.sh`); the causal half `ef_arm.sbatch STAGE=hf`
shards (`SHARD=I/N PROMPT_CACHE=fresh INTERVENTIONS=clean,sham,target MISTILL_KEYMASK_FAST=1 LEDGER=<frozen>`; `plan3/lambda_ef_box.sh` on
Lambda, `plan3/ef_hf_race_stop_efconf.sh` for the AICR shards) → `plan3/ef_merge_shards.py` per arm; reads `bash scripts/rebuttal/plan3/
ef_read.sh efconf ef_conf $A/REBUTTAL/A1/efconf/approval_ledger.frozen-20261018T2224.csv`, `python scripts/rebuttal/ef_pooled_pairs.py
--score $A/REBUTTAL/A1/efconf/score_behav.json --group primary_bf16=… --group secondary_fp32=… --exclude-cases efc_test_070_nodx__N18.3__N19`,
`python scripts/rebuttal/read_ef_extra.py … --hf …`, and the sensitivity read `read_ef.py … --ledger approval_ledger.sensitivity29.csv
--accepted-only` (`plan3/ef_hf_merge_watch_efconf.sh` runs all four); tests `tests/test_ef_intervene.py` (1–6), `tests/test_ef_freeze.py` (12).

**A4:** `python scripts/rebuttal/w35_read.py --artifacts $A --arms <SmolLM3 arms> --pairs mech:vanilla_bf16 mech:vanilla` (own-trace rows;
`REBUTTAL/A4/w35_read_smol_s2.json`; completed traces vs measurable notes from `REBUTTAL/W3.5/own/summary_<arm>.json`);
`python scripts/rebuttal/plan3/a05d_both_gates.py` (the both-gates intersection); `read_audit.py` (coverage); the SmolLM3 seed-2 row via
`ARMS=SmolLM3-3B__mech__s2 PART=rtx-batch bash scripts/rebuttal/plan3/a3_owntrace.sh`.

**The paper's numbers (Stage 8):** on AICR `bash scripts/paper_numbers.sh` (`scripts/paper_numbers.py` → `paper_numbers_rebuttal.py`, whose
`run4` block registers every DT-003 macro — `Rep.*` (A3), `Matched.*` (A2), `EF.*` (A1), the own-trace rows (A4) — and writes
`tab_matched.tex`, `tab_ef_behav.tex`, `tab_ef_causal.tex`; the note-clustered mirrors are checked against `REBUTTAL/A3/m4_paired_*.md` and
`REBUTTAL/A2/m4_paired_M6_*.md` at every run and the three-seed λ 0.01 task field is asserted); then the rsync in the script's header brings
`numbers.tex` / `tab_*.tex` / `fig_data.json` to the paper repo; the frontier figure: `a2_frontier_plot.py` on the pulled selector JSONs →
`stamp/figures/fig_a2_frontier.pdf`.
