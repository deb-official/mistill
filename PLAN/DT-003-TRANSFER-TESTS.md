<!-- Plan for DT-003, the transfer-tests campaign of the DISTILLATION half (plan 3, approved 2026-10-14 revision 4): the evidence-flip behavioural test with its causal dependency (A1), the matched ranked-vs-generic selection experiment (A2), the fp32 operating-point replication (A3), the cross-family rows (A4) and the reporting reconciliation in the paper repo (A0). Rewritten to current state after each stage; the status block is refreshed every 4 h. Siblings: WALKTHROUGH/DISTILLATION-TRANSFER-TESTS.md (the paper-facing account), LOGBOOK.md (run records, decisions), scripts/rebuttal/README.md (launchers and readers, plan-3 section). Pre-registered outcomes (§1) are fixed before the first job and never edited; results go into §7 against them. This file holds the scientific plan only. -->

# DT-003 — transfer tests: does the evidence use transfer, what does the ranking buy, and does the fp32 operating point replicate?

> **Status (2026-10-22 ≈ 00:35 ET): CAMPAIGN CLOSED — Stages 0–9 ✅.** The user's go (2026-10-22) executed: stamp `rebuttal-revision-2` fast-forwarded into `main` (88a6f32; tag `iclr2027-discussion-20261022`); the anonymized code release re-synced to the closed code repo (tag `iclr2027-revision` at the anonymized repository's head; README, RESULTS_INDEX, `results/`, scripts and tests current); presubmit on the released, merged state **25 PASS / 3 WARN / 0 FAIL** (main text ends p. 10; every script named in the index is released, tests/ included; the 3 WARNs are pre-existing: cited-author patterns in the references, Type 3 fonts, R-C13's App. D pointer); two-sided cluster audit of every DT-003 artifact directory (56 dirs incl. REBUTTAL/A1–A4, the new M6/M6own/HD-S cells, the A2/A3 runs and evals, RT-003e, TR-010e): 0 mismatches after the closing pushes (HD-S mech_l0.03 s0 pulled Explorer → AICR; efconf_prop, A2, W3.5/own, M6 mech_l0.03 s1/s2, RT-003e, TR-010e pushed AICR → Explorer; six regenerated reader files overwritten on Explorer by size; LOCK.json placed in the durable tree beside its repo-relative original); AICR scratch re-touched (purge clock now from 2026-10-22). Outcomes stand as read: A3 pooled POSITIVE +0.030 [+0.023, +0.037] (seed pairs +0.041 / +0.047 / +0.002; task −0.012 [−0.026, +0.003]); A2 (A) +0.065 [+0.053, +0.077] / task +0.032 [+0.019, +0.044]; A1 (C) tested, not detected (ΔD +0.019 [−0.023, +0.061]; L −0.038 [−0.121, +0.045]); A4 descriptive (41 / 40). Nothing billing; no job anywhere.
> **Stage 5b (closed 22:24 ET Oct 18) — the confirmation cohort EF-conf is frozen:** 300 notes drawn (one per patient, disjoint from tr006 / dt by note and subject) → RT-003e retrain → shortlist 300 → TR-010e screen 300 / 300 → 232 proposals under the locked rule → the first 80 reviewed by the author (K = 60, raised to 80 before any generation; both dated in memo §1b.1) → 33 edited flips / 47 unchanged → FROZEN.txt (sha ea37b14d…) → the authored build bound to `selection_first_80.json` → the author's ledger **33 accepted / 47 excluded** (rule3 40 · rule1 5 · rule2 2) → `freeze` 22:24:27 with identities verified: 80 = 33 + 47, 232 = 80 + 152 not reached (frozen ledger md5 a2331fc3…; `REBUTTAL/A1/efconf/cohort_row.json`; sets `ef_conf_*` × 33). Matching-deficit handling fixed before generation and confirmed by the user 23:37 (memo §1b.1): one causally relevant sham deficit (position 40, flipped, 5 tokens), one control-word shortfall (position 55, 33 / 34), three insertion-only flips (positions 21, 60, 71; empty original-condition masks) → stated limitations + a pre-specified sensitivity L over the other 29; no case leaves the cohort. No evaluation output existed before the Stage 6 / 7 launch.
> **Pass 2 (secondary interventions on the development cases; nothing from it is promoted):** all three Explorer copies COMPLETED (teacher 02:13, MISTILL s0 06:12, CoT-KD s0 06:06 Oct 19); `ef_hf_waiter.sh` pulled hf/ + ref_means/ to AICR (count + bytes) and ran `ef_read.sh pilot_dev30_au2` 06:20 (303 / 277 / 277 slots); development-only diagnostics, into memo A1 §2 at a later tick.
> **Closed-stage facts (the memos hold every table):** Stage 1 / A0 — the paper-reconciliation diff approved by the user 2026-10-18 (stamp 0176629; merge + release refresh at Stage 8). A3 (Stage 2) pooled own-heads +0.030 [+0.023, +0.037] POSITIVE, seeds "pooled positive; two pairs positive, one near zero", task UNCERTAIN — walkthrough §6 draft awaits the user. A2 (Stage 4) outcome (A), qualifier *improvement on both endpoints*: recovery +0.065 [+0.053, +0.077], task +0.032 [+0.019, +0.044] — memo §3–§6 await the user. A1 (Stages 3, 5, 5b, 6, 7) **outcome (C)**: the pilot (19 cases) fixed the lock; EF-conf 33 accepted of 80 reviewed of 232; behavioural pooled ΔD +0.019 [−0.023, +0.061] (detectable δ 0.061); causal target − sham ≈ 0 in teacher and students, L −0.038 [−0.121, +0.045] — memo §3–§6b, drafts await the user. A4 (Stages 1, 6): CPU parts with A0; SmolLM3 s2 own-trace row read (0.904 vs 0.724 on 40 / 150); the Qwen λ 0.01 rows come with the A3 ledger. Every GPU stage closed 2026-10-19 21:31 ET.
> **Resources:** Lambda nothing billing (the stock poller STOPPED 2026-10-20 ≈ 00:0x ET on the user's decision, with the 4-hourly board refresh — nothing runs live); Runpod nothing; AICR and Explorer queues empty (23:53 ET); `/work` 114 GB free (89 %). Nothing training; nothing pending. **Open with the user (Stage 8):** the staged diff `git diff e137ef6 cd4c275 -- sections RESULTS_INDEX.md`; the page-budget cut; the three flagged deviations (A2's pick rows in a new App. M table, the abstract's last sentence touched, the per-position ledger facts in App. N quoted from the frozen ledger / the user's ledger review).
> Scope (user, 2026-10-14 / 10-15): stage-based, Nov 4 hard stop (Stage 8 entry ≤ Oct 29); Explorer multigpu is a lane and
> Lambda stock is taken whenever a batch is staged; Runpod for smokes; nothing enters the paper until the
> user reviews the diff; the A1 pilot is the first scientific gate with its budget reserved ahead of A2's extension tier.

## Context

The revised paper (stamp `main` 8dad7e7) carries the characterization (replicated in a second reasoner and without the
narrowing instruction), the recovery result (event-local attention supervision raises the student's own-heads causal
recovery of the contrastive decision, on the teacher's traces and on its own) and the rebuttal campaign's controls. Three
questions remain open on the evidence as it stands, and DT-003 is the campaign that answers them under locked protocols:

1. **Behaviour.** No independently measured *decision* behaviour is tied to the recovery result, and no shared
   evidence-dependent causal pathway has been shown in teacher and student → **A1**, an evidence-flip test with a
   directional endpoint and a causal dependency read on a fresh, patient-disjoint cohort.
2. **The ranking.** The uniform control changes term composition, pool size and weight at once, so the ranking's value
   is not isolated → **A2**, one selection protocol applied to MISTILL and a frozen random pool, three seeds at the picks.
3. **The fp32 operating point** rests on one seed with a per-note interval only → **A3**, two more seeds at the selected
   λ 0.01 with a three-field verdict. **A4** completes the cross-family rows with their denominators; **A0** reconciles
   the paper's reporting to what the sources support (paper repo; no compute).

Out of scope (user, 2026-10-14): the second-teacher distillation campaign DT-002 (closed; not part of the paper) and the
audit-label question (handled separately).

## 0. What DT-001, the rebuttal campaign and the instrument hand over

- **Recipe (DT-001 tier 1):** Qwen3-4B, 493 training notes, 2 epochs, global batch 8, lr 1e-5, AdamW (0.9, 0.95),
  warmup 0.05, cosine; MISTILL `L = L_CoT + λ (L_attn + L_inter)` per phase, k = 40, τ = 1.0, window 8,
  `--terms attn,inter --write-norm znote --probe-mode answer`; bf16 parameters (no fp32 master copy) for the bf16 arms;
  fp32 master weights for the `mech_fp32_*` arms (peak 97.5 GiB → B200 only). Eval on the 150 `dtk` test notes with the
  teacher's decoding through vLLM (temperature 0.6, top-p 0.95, top-k 20, 16,384 cap, YaRN ×2), LAS, M1; own heads
  ranked on the 100 validation traces (`HD-S-<arm>`) and read by knock-in on the test notes (`M6-<arm>`: k = 8 / 40,
  random floors, 1-nat range gate), M2 / M3; own-trace knock-in (`M6own-<arm>`, W3.5); the prefix-edit pass (W3.2).
- **Selected fp32 setting (W1.2):** `Qwen3-4B__mech_fp32_l0.01__s0` (λ 0.01 both phases); its val eval is the
  unsuffixed `DT-001/eval/…__s0`, its test eval `…__s0_test`. References: fp32 CoT-KD `Qwen3-4B__vanilla__s{0,1,2}` (DT-000 runs, fp32
  master weights, under `artifacts/DT-000/runs/`), bf16 CoT-KD `vanilla_bf16__s{0,1,2}`, bf16 MISTILL `mech__s{0,1,2}`, RandHeads
  pool 0 `mech_randheads_pool0_t1__s{1,2}` (λ 0.1; no seed 0 at λ 0.1 — correction 2026-10-15) and A2's pick
  `mech_randheads_pool0_l0.3__s{0,1,2}`, the uniform attention-only arm `mech_uniform_t1__s0` (λ 0.135).
- **Instrument:** `src/mistill/intervene.py` (`HeadTap` modes mean / leaf / capture / patch), `src/mistill/keymask.py`
  (per-head key mask at every query step, incl. q_len = 1), `attribute_heads.py` (`Scorer.step`, `patched_margin`),
  `scripts/evidence_edit.py` (`choose_words`, `filler_edit`, `note_words`; the W3.2 evidence edit), `src/mistill/prompts.py`
  (`build_prompt`, `spans_from_prompt`), `src/mistill/events.py` (P2C margin = logit(A char) − logit(B char); 1-nat gate),
  `scripts/pilot_teacher_mimic.py` (`parse_answer`), `src/mistill/metrics.py` (note-clustered tests), the vLLM trace kit
  under `scripts/dt002/` (`vllm_generate.py` + `tr009_pack.py`; reused as code only).
- **Corpus tools:** `scripts/build_dt_corpus.py` (`--exclude`, `--n-train`, `--n-test`, `subjects.json`),
  `build_mimic_shortlist_set.py` (`--exclude-subjects`), `scripts/mimic_retriever.py`.
- **Cohorts that exist:** `tr006k` (the 100 characterization traces, TR-006 / TR-007; 94 patients), `dtk` (500 train /
  150 test, one note per patient, no diagnosis section; TR-008 traces). The W3.2 evidence-edit population (1,365 P2C
  events over 92 characterization notes; 428 events with ≥ 1 contrastive word in the note, in 75 notes / 73 patients)
  lives in `tr006k`, not in the test set.

## 1. Questions and pre-registered outcomes (fixed before any job; verbatim from the memos; never edited)

*Pointer (2026-10-19): the values §1.2 left to the Stage 5 lock (N, δ, eligibility, regime, operator, arm lists, the generic comparator = A2's RandHeads pool 0 λ 0.3 s0 in place of the uniform arm) are fixed in memo A1 §1b (stamp eb4573c, 2026-10-17 21:59 ET); later dated amendments (scoring-inventory correction, K = 60 → 80, the matching-deficit handling) are in §1b.1. Nothing below is restated or changed.*

### 1.1 A3 — the fp32 operating point (memo `A3-fp32-replication.md`, fixed 2026-10-14) — Stage 2

**Arms.** `Qwen3-4B__mech_fp32_l0.01__s1` and `__s2`: the W1.2 selected setting, identical to `__s0` except the training
seed. References: fp32 CoT-KD `Qwen3-4B__vanilla__s{0,1,2}` (seed-matched), with bf16 CoT-KD and bf16 MISTILL as
secondary references.

**Primary effect.** Pooled note-clustered own-heads P2C recovery at k = 40, selected-fp32 MISTILL (s0–s2) − fp32 CoT-KD
(s0–s2), seed-matched pairs: `m4_paired.py --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes` (per-note
mean of the three pair differences, sign test and Wilcoxon over the 150 test notes, bootstrap-over-notes interval).
Per-seed estimates reported beside it.

**Verdict = three separate fields (never one letter):**
- *Pooled effect:* **positive** (95% interval entirely above 0) / **uncertain** (interval includes 0, whatever the sign
  of the point estimate) / **negative** (interval entirely below 0). No minimum useful gain is pre-specified: the
  campaign never claims to have ruled out a useful positive gain; the upper bound is reported.
- *Seed pattern:* the actual signs and estimates of the three seed-matched pairs, described as observed (a positive
  pooled effect with mixed signs is "pooled positive; seeds mixed"); no automatic "one of three seeds" downgrade.
- *Task effect:* corpus-level micro-F1 difference, selected-fp32 MISTILL − fp32 CoT-KD, paired bootstrap over notes
  (`boot_corpus_f1.py`, 10,000 resamples, seed-averaged and per seed), beside the per-note interval: **improvement**
  (entirely above 0) / **uncertain** (includes 0; "no detected task difference", descriptive, never written as
  demonstrated preservation) / **loss** (entirely below 0). A significant task improvement is not a failure.

Incomplete chains → the affected field is recorded as inconclusive. Secondary reads (reported, never verdict-bearing):
own-heads k = 8 with the ORIGINAL ranking (the L35H26 probe stays a diagnostic), M2 P2C / P1 lifts, own-trace recovery
with coverage, the prefix-edit pass, per-note task intervals, valid-generation coverage. **Scope:** the fp32
operating-point claim is limited to Qwen3-4B in the text; a SmolLM3 fp32 selection is the last conditional item.

### 1.2 A1 — evidence-flip behavioural test with its causal dependency (memo `A1-evidence-flip.md`, fixed 2026-10-15) — Stages 3, 5, 5b, 6, 7

**Question.** Does a student trained with MISTILL change its *decision* in the direction of the clinical evidence that
separates two sibling codes, more reliably than CoT-KD and a generic comparator — and does a nominated evidence-reading
dependency (the teacher's named heads; the student's own ranked contrastive heads) causally carry part of that
directional sensitivity, in teacher and student separately? **Population:** a case requires that the teacher emitted
gold A with an earlier mention of sibling B (teacher-success-conditioned); every claim is about that population.

**Cohorts.** Development = the characterization notes (instrument validity, generator error rate, intervention regime,
reference means, sample size — never a claim). **Confirmation (primary) = EF-conf**, a fresh patient-disjoint cohort
drawn at Stage 5b, only after the Stage 5 lock (§3.2 manifest; exclusions extended to TR-006 and `dtk` notes and
subjects; 300 notes; eligibility-screen traces `TR-010e` kept apart from evaluation outputs; the author approves every
primary case; exclusions frozen before any evaluation output exists). Secondary = the existing 150 test notes, reported
as an additional evaluation that informed earlier revisions.

**Cases.** Four conditions — (1) original, (2) flipped (A's distinguishing description words replaced by B's
throughout the note), (3) irrelevant matched edit (the same number of other-chapter clinical words), (4) order control
(the frozen candidate list with A and B swapped); expected directions A / B / A / A fixed now. One candidate list per
case frozen before conditions are built (B absent → inserted immediately after A, last candidate dropped, identically
in every condition). **Four-part approval rule** (the credentialed author, every case in the primary analysis, before
any confirmatory output is inspected): (1) A and B mutually exclusive for the targeted condition; (2) the intended
evidence actually changes direction in the flipped text; (3) the remaining context coherent; (4) the control edits
preserve the A / B judgment. Acceptance / exclusion counts and reasons recorded; exclusions frozen before any outcome
is read; the primary analysis is the fully approved subset; the pilot's 30-case sample estimates the generator's error
rate (a single reviewer's pass rate, not inter-rater agreement).

**Reads.** The sole primary behavioural endpoint is the **directional sensitivity D**: per answer v = +1 (A present, B
absent), −1 (B present, A absent), 0 (both, neither, invalid); D(case) = [mean v(original) − mean v(flipped)] / 2.
Supporting: s (balanced accuracy), both / neither / invalid rates, paired original-and-flipped success, stability
(original vs irrelevant vs order control). The case is the unit. **Primary comparison:** bf16 MISTILL − bf16 CoT-KD on
the approved EF-conf cases, seed-matched (3 pairs), note-clustered; **secondary:** selected-fp32 MISTILL − fp32 CoT-KD
(3 vs 3 if A3 has landed, else s0 vs s0–s2, stated); descriptive: teacher, base, the generic comparator, the SmolLM3
pair with coverage. Sample size for a pre-specified δ in D (pilot; 80% power). Paired sampling key = (case, sample
index), shared across conditions, reported as pairing. The margin read at the first generated A / B event is secondary,
with event coverage.

**Causal dependency.** Criterion = loss of directional sensitivity ΔD = D_clean − D_intervened for the nominated set /
path versus controls, with the behavioural distribution, answer accuracy and validity alongside; teacher and student
separately. **Interaction** G_clean = D_MISTILL,clean − D_CoT-KD,clean, G_target, G_control analogously;
**L = (G_clean − G_target) − (G_clean − G_control)**; primary contrast = the evidence-key mask on each student's own
nominated heads vs the sham mask on the same heads; "L supported" = 95% note-clustered interval above 0. Two
interventions, both core: (i) targeted evidence read (`KeyMask` on the validated evidence-word key positions at every
query step; controls = sham masks and layer / count-matched random heads with the real positions); (ii) component
necessity (all-position mean-ablation of the nominated set, new `HeadTap` mode, vs layer / count-matched random sets,
3 draws). Nominated sets: teacher L30H11 + L38H39 and the HD-002 P2C top-40; students' own HD-S P2C top-40 (top-8
secondary). One operator: mean-ablation with reference means computed once on development prompts. Regime
(whole-generation vs emission-local) frozen on development. HF clean and sham baselines for every intervened arm; four
tests before use (single-position equality to the mean necessity patch; cached = non-cached; prefill invariance;
unselected-head invariance). Arms fixed now: teacher; bf16 MISTILL s0 vs bf16 CoT-KD s0; selected-fp32 MISTILL s0 vs
fp32 CoT-KD s0; the generic comparator s0 — causal support stated for these tested checkpoints.

**Pre-registered outcomes.** **(A)** D higher for MISTILL than CoT-KD on the approved EF-conf cases (primary pair,
note-clustered p < 0.05, effect ≥ δ) AND ΔD under the nominated intervention exceeds the controls selectively, in
teacher and in student, with validity intact → "MISTILL follows the evidence more reliably on this population" and
"the nominated path carries evidence sensitivity in the tested checkpoints"; "the tested pathway contributes to
MISTILL's advantage" is added **only if L is supported**. **(B)** a behavioural difference without a selective pathway
effect, or the reverse → two separate results. **(C)** not detected with a valid, adequately powered instrument →
"evidence-use transfer was tested on this population and not detected"; recoverability / task dissociation stays the
finding. **(D)** inconclusive (underpowered, instrument invalid, approval subset too small); "not found" never becomes
"does not transfer".

**Arm list and throughput:** behavioural core = teacher, the bf16 pair (3 + 3), the generic comparator (uniform
attention-only, λ 0.135; A2's pick only if locked in time), the selected-fp32 pair (λ 0.01 s0 + A3's seeds; fp32 CoT-KD
s0–s2) → up to 14 checkpoints × 4 conditions × n samples; base and SmolLM3 descriptive extras only if measured
throughput allows; throughput benchmarked at the pilot before any box is rented; earlier GPU-hour figures withdrawn.

### 1.3 A2 — what the ranking buys: a genuinely matched selection experiment (memo `A2-matched-selection.md`, fixed 2026-10-15) — Stages 4, 6

**One protocol for every compared configuration:** grid λ ∈ {0.03, 0.1, 0.3} (one step outward once if the pick sits
on an edge, disclosed); 493 training notes, 2 epochs, the tier-1 recipe; selection on seed 0 by `select_lambda.py`'s
rule (validation micro-F1 on the 100 validation notes, ties within 0.004 broken by M1 P2C; `--family <arm-prefix>`);
test evaluated once per locked pick; then three seeds at each pick (core). Existing cells reused only when they satisfy
this protocol (MISTILL's 493-note λ 0.1 cells do; RandHeads pool 0's λ 0.1 seeds 1–2 serve as extra seeds only if 0.1 is its pick; the paper's historical bf16 selection stays a separate reference).
Families: **MISTILL** (ranked 40, attn + inter; λ 0.03 and 0.3 new; the λ 0.1 seed-0 cell exists and gets a validation
eval `_val`), **RandHeads frozen pool 0** (3 new seed-0 cells, λ 0.03 / 0.1 / 0.3 — correction 2026-10-15: pool 0 had seeds 1
and 2 only; the claim is "versus a frozen random pool"; generality over pools = a second frozen pool, extension tier), **uniform
all-heads attn + inter** (extension tier; a configuration comparison, never an isolation). Readouts: task micro-F1
(per-note and corpus intervals), coverage, own-heads M4 k = 8 / 40, M1, M2, A1's D where the arm is in A1. Reporting:
the full validation frontier per family; the locked picks on test; no test sweep; no "comparable" / "equivalent" label
— "not distinguished" if not distinguished.

**Pre-registered outcomes.** Recovery (own-heads P2C k = 40 at the picks, note-clustered, 3 seed pairs): **(A)** MISTILL
higher (p < 0.05) → "higher recovery than the matched, tuned frozen random pool; the task effect is reported separately
with its interval"; **(B)** not distinguished or the pool higher → ranking-specific superiority leaves the claim;
event-local attention supervision is the finding and the instrument the contribution; **(D)** inconclusive (a pick on
an extended edge, or incomplete seeds). Task qualifier attached to whichever recovery outcome lands: *uncertain* (the
corpus-level interval includes 0 — never "no task cost"), *trade-off* (entirely below 0), or *improvement on both
endpoints* (entirely above 0 with (A)). No noninferiority margin is pre-specified.

### 1.4 A4 — cross-family evidence without a silent denominator (memo `A4-cross-family.md`, fixed 2026-10-15) — Stages 1, 6

Descriptive; no branch. Items: own-trace rows for the λ 0.01 arm(s) and `SmolLM3-3B__mech__s2` (Table 49 complete);
SmolLM3 paired common-note comparisons with full coverage and all-note task score; the both-gates intersection with raw
margins; the verified-rejection coverage table (no expansion). Rules: every own-trace number carries its coverage ("on
the completed traces", n per arm); invalid generations are scored v = 0 in A1 with their rate reported; missing or
incomplete outputs are never described as solved semantic validation; the fp32 claim stays Qwen3-4B-only.

### 1.5 A0 — reporting reconciliation (paper repo; memo `A0-reconciliation.md`) — Stage 1

Ten corrections of stated claims to what the sources support, the recentered contribution statement, a claim /
evidence / limitation table, and five analyses of stored outputs (CPU): (a) the corpus-level micro-F1 bootstrap for
the λ 0.01 arm (`boot_corpus_f1.py`, after its name filter accepts `_test` dirs); (b) note-clustered recompute of the
Table 41 pilot pairs; (c) SmolLM3 paired common-note comparisons; (d) the both-gates intersection with raw margins;
(e) the verified-rejection coverage table. No outcome; nothing selected after seeing a direction; every number carries
its cohort and estimand label; numbers reach the paper only through the numbers pipeline.

## 2. Design decisions (pre-registered; each with the alternative and why)

| id | decision | alternative not taken | why |
|---|---|---|---|
| E1 | A1's confirmation cohort is **fresh and patient-disjoint (EF-conf)**, drawn only after the Stage 5 lock; the 150 test notes are a secondary, disclosed evaluation | confirm on the existing 150 test notes | the test set has informed several revisions; the W3.2 population is in the characterization notes, so the quoted count cannot be extrapolated; the lock before the draw keeps confirmation-case characteristics out of the design |
| E2 | **Every primary A1 case is approved by the credentialed author** against the four-part rule; exclusions frozen before any outcome | a 30-case spot check as validation of all labels | global word substitution can alter negation, temporal status or other conditions; a sample estimates the generator's error rate, not the validity of every label; a smaller valid set is more informative |
| E3 | **D (directional sensitivity) is the sole primary behavioural endpoint**; s and the rates support | s (balanced accuracy) alone | an always-A policy scores 0.5 on s; differences in s can reflect completion or one-sided changes; D is 0 for any constant policy and 1 for a consistent correct switch |
| E4 | **Causal criterion = loss of D under the nominated intervention vs controls; L for the pathway-to-benefit sentence**; targeted key-mask + component necessity both core; one mean-ablation operator with development reference means; HF clean / sham baselines | "ablation hurts flipped cases more than originals"; whole-generation top-40 ablation only; vLLM clean vs HF intervened | asymmetry under editing neither requires nor identifies an evidence pathway; a broad necessity test alone cannot name the read; execution paths must match; L is what connects the dependency to the training benefit |
| E5 | **A2 applies one selection protocol to every compared configuration** (493 notes, the same grid, the same rule, three seeds at the picks); claims restricted to the tested pool | tune the generic arms, keep MISTILL's historical selection | otherwise the comparison is not a selection experiment; a single frozen pool isolates a contrast with that pool only |
| E6 | **A3's verdict is three fields** (pooled effect / seed pattern / task effect), intervals decide, no minimum useful gain pre-specified | one outcome letter; "every task interval must cross zero" | letters overlap when a positive pooled effect has mixed seed signs; requiring intervals to cross zero rewards imprecision and rejects a task improvement; an uncertain nonpositive estimate is uncertain, not negative |
| E7 | **Claims are decided by an evidence checklist** against the locked protocols (outcome letters A–D per claim) | a reading of the text as the go / no-go | a claim is licensed only by a locked protocol's outcome; readings of the text find unclear passages, they validate nothing |
| E8 | **Priority if GPU time runs short:** A0 → A3 → A1 pilot → A1 core on EF-conf (budget reserved) → A2 core → A4 → A2 extension → SmolLM3 fp32 (last) | A2's full matrix before A1 | one credible behaviour-plus-causal experiment is worth more than a broad underpowered matrix; the causal half must not be the first casualty |
| E9 | Sampling pairs share the key (case, sample index) across conditions; training seeds stay distinct; reported as pairing | condition in the RNG key | pairing reduces variance where contexts share a prefix; a common seed does not make trajectories identical after they diverge |
| E10 | Eligibility-screen traces `TR-010e` are a separate run id from every evaluation output | reuse the screen traces as the teacher's behavioural evaluation | the screen conditions on the teacher's success; the evaluation regenerates under the four conditions with the paired seeds |

## 3. Arms, cohorts and names

### 3.1 Arms

| workstream | arm (run name) | seeds | role | status |
|---|---|---|---|---|
| A3 | `Qwen3-4B__mech_fp32_l0.01__s1`, `__s2` | 1, 2 (s0 exists) | the selected fp32 setting, replicated | ✅ trained 2026-10-15 (AICR b200 04:54 / 06:35), test evals + chains + own-trace + edit pass complete, artifacts on both clusters; Stage 2 closed 16:13 Oct 15 (§7) |
| A3 refs | `Qwen3-4B__vanilla__s{0,1,2}` (fp32 CoT-KD) | exist | seed-matched reference | ✅ `artifacts/DT-000/runs/<arm>/final` on both clusters (fp32 master weights); the A1 launch scripts resolve them there |
| A2 | `Qwen3-4B__mech_l{0.03,0.3}__s0` (+ seeds at the pick) | 0 (+1, 2) | MISTILL sweep under the matched protocol | ✅ pick λ 0.03 (val 0.1403; boundary λ 0.01 0.1270); test micro-F1 / M1 P2C s0–s2 0.1690 / 0.789, 0.1524 / 0.790, 0.1443 / 0.790; chains + M6 cells on both clusters |
| A2 | `Qwen3-4B__mech_randheads_pool0_l{0.03,0.1,0.3}__s0` (+ seeds at the pick; `mech_randheads_pool0_t1__s{1,2}` are the λ 0.1 extra seeds — there is no pool-0 seed 0 at λ 0.1, correction 2026-10-15) | 0 (+1, 2) | frozen random pool, same protocol | ✅ pick λ 0.3 (val 0.1256; boundary λ 1 0.0781); test s0–s2 0.1258 / 0.750, 0.1238 / 0.752, 0.1210 / 0.752; chains + M6 cells on both clusters |
| A2 ext. | `Qwen3-4B__mech_uniform_inter_l{…}__s0` | 0 (+1, 2) | uniform all-heads attn + inter (configuration comparison) | ⛔ not scheduled: Stage 7's Lambda budget has priority (E8); revisited only if GPU time remains after Stages 6 / 7 |
| A1 | behavioural (the lock, memo §1b item 8): teacher Qwen3-14B; `mech__s{0,1,2}` vs `vanilla_bf16__s{0,1,2}`; `mech_fp32_l0.01__s{0,1,2}` vs `vanilla__s{0,1,2}` (DT-000); generic comparator `mech_randheads_pool0_l0.3__s0` (A2's pick, replacing the uniform arm); base / SmolLM3 only if throughput allows. Causal: teacher (own top-40 + the named pair), `mech__s0`, `vanilla_bf16__s0` | as listed | behavioural core = 14 checkpoints; causal half = the three fixed checkpoints | ✅ behavioural (Stage 6) and causal (Stage 7) complete 2026-10-19; outcome (C) |
| A4 | `M6own-Qwen3-4B__mech_fp32_l0.01__s{0,1,2}`, `M6own-SmolLM3-3B__mech__s2` | — | own-trace rows | ✅ **all four A4 items measured**: own-trace cells `M6own-Qwen3-4B__mech_fp32_l0.01__s{0,1,2}` (124 / 127 / 126 notes; from A3's chains, read 2026-10-15 16:01 with `M6own-Qwen3-4B__vanilla__s{0,1,2}`) and `M6own-SmolLM3-3B__mech__s2` (41 notes; 2026-10-19); the CPU items (A0.5c–e) 2026-10-15. Integration into Table 49 / App. L is Stage 8, after the user's review of the A3 and A4 drafts |

### 3.2 Cohort manifest (A1; filled when each cohort is built, never changed afterwards)

| cohort | role | source run / split | unique patients | candidate pairs | exclusions (by reason) | final cases | status |
|---|---|---|---|---|---|---|---|
| Development | instrument validity, generator error rate, regime, reference means, sample size — never a claim | **TR-007** traces on `tr006k` (the teacher on the shortlist prompts; 100 notes = 94 patients; correction 2026-10-15: TR-006 ran on the full-inventory prompts, beyond the students' window, and is only the W3.2 population's source) | 94 | 1,704 (A, B) pairs from 1,926 P2C events (W3.2's ≤ 20-per-note cap); 6,999 from 10,629 uncapped | capped: A_not_gold 1,583 · A_not_emitted 51 · no_A_evidence 31 · no_B_words 3 · B_emitted 2 | **34 cases / 25 notes / 23 patients** (capped); 97 / 36 / 34 uncapped (2026-10-15 dry run) | ✅ the development pilot `pilot_dev30_au2` (Stage 5): 30 Excludes1 proposals → the author's flips → 20 built, **19 accepted** / 1 excluded (ledger md5 00e597c2…, 2026-10-17); it fixed the regime, the reference means, SD(ΔD) 0.131 and the lock — never a claim; the cells to the left are the Stage 3 dry run under the sibling rule |
| EF-conf (primary) | the primary claim | drawn at Stage 5b: `build_dt_corpus.py` excluding TR-006 and `dtk` (train + test) notes and subjects, `--n-train 0 --n-test 300`; shortlist `--exclude-subjects`; diagnosis section stripped; screen traces `TR-010e` | 300 drawn (300 notes, one per patient, disjoint from tr006 / dt by note and by subject); 232 with an eligible proposal; **80 reviewed** (the first 80 in draw order; K = 60 → 80 by dated §1b.1 amendments); 33 accepted | 5,563 candidate P2C events → 406 candidate (A, B) pairs over the 300 notes; 232 proposals (one per patient; curated pairs 0) | proposal stage: 174 notes without an eligible case (no A evidence 118 · no Excludes1 partner 53 · no B words 3); authoring: 47 author exclusions of the 80 reviewed (rule3_coherence 40 · rule1_pair 5 · rule2_evidence 2); not reached 152 (proposals 81–232, never opened) | **33** accepted = 33 built (sets `ef_conf_{original, flipped, irrelevant, order}`) | ✅ frozen 2026-10-18 22:24:27 ET (`REBUTTAL/A1/efconf/cohort_row.json`; frozen ledger md5 a2331fc3…; authored FROZEN.txt sha256 ea37b14d…; selection sha d52c6317…; not-reached ids sha b45adce6…; LOCK eb4573c; code b326ad0) — no evaluation output exists |
| Secondary | additional evaluation on the existing test set, disclosed | TR-008 on the `dtk` test split (150 notes, one per patient) | 150 | — | — | — | ⛔ **not run** (2026-10-19): the flipped condition requires author-authored flips (memo A1 §1.1a item 6; the automatic substitution was rejected 0 / 30 on development), which exist for EF-conf only; stated in memo A1 §2 as not run, never as evidence |

Patient-level disjointness is asserted by `ef_build_cohort.py` before any confirmatory generation; repeated
characterization variants of one patient are one unit.

### 3.3 Names

- Artifacts under `$DURABLE/artifacts` on both clusters: `DT-001/runs|eval/<arm>` for every new training (test evals
  unsuffixed as the launcher names them; the one exception is the existing `…_l0.01__s0_test`, because `…__s0` holds
  that arm's validation eval — readers accept both), `HD-S-<arm>`, `M6-<arm>`, `M6own-<arm>`; `REBUTTAL/A1/`,
  `REBUTTAL/A2/`, `REBUTTAL/A4/`, `REBUTTAL/A0/` for readers' outputs; `TR-010e/` (screen traces);
  `data/mimic4/ef_conf_<cond>/<ex>/{prompt.txt, spans.json, note.txt}` + manifest (enclave only).
- Run names follow `RUN_RE` (`<student>__<arm>__s<seed>`); A2's λ enters the arm token so no cell collides with the
  paper's λ 0.1 cells.
- Race copies on a second host are renamed `_race_<host>.<dir>` the moment the winner is chosen.

## 4. Budget and compute routing

| item | GPU-h (estimate; A1's re-estimated at Stage 5 from the benchmark) | where |
|---|---|---|
| A3: 2 × (≈ 7 h train + 1.5 h eval + 7 h chain + 2.5 h own-trace + 1 h edit pass) | ≈ 38 (B200 for the trainings) | ✅ done 2026-10-15: trainings on AICR `b200-devel` (04:54 / 06:35); test evals + chains raced AICR vs Explorer `multigpu` (`a3_explorer_handoff.sh`; losers renamed `_race_<host>`); own-trace + edit pass read 16:01 |
| A2 core: 4 sweep trainings × ≈ 7 h + 4 val evals × 1–2 h; seeds at the picks × 8.5 h; chains × 5–7 h | ≈ 90–140 (bf16) | ✅ done 2026-10-17 03:49: Explorer `multigpu` H200 + AICR + Lambda A2 boxes (`lambda_a2_box.sh`); six test cells + chains + M6 cells on both clusters |
| EF-conf teacher screen traces (300 notes, vLLM) | ≈ 3 (measured) | ✅ AICR `rtx-devel`, one RTX Pro 6000, job 1400557, 2 h 42 min (2026-10-18 02:01) |
| A1 behavioural + causal halves (measured) | behavioural ≈ 38 GPU-h actual (14 arms × 528 generations; vLLM ≈ 390 gen tok/s per RTX Pro 6000 → 2.5–2.9 h per 4B arm, the teacher ≈ 3.5 h in three chunks; one arm 1.5 h on an H200); causal ≈ 130 GPU-h actual (HF decode with the fast path 12–21 steps/s: teacher 330 slots ≈ 51 h, each student 198 slots ≈ 38–41 h) | Stage 6 (Oct 19): AICR `rtx-batch`, one RTX per arm in resumable 4-h chunks within the 5-job backfill window (`bf_max_job_user_part=5`); Stage 7 (Oct 18–19): the teacher's shards 0–2 on three Lambda 1× H100 boxes (≈ 11–14 h each), shard 3 and all six student shards on AICR `rtx-batch` (24-h wall; nodes <node> / <node> / <node> excluded after uncorrectable-ECC starts). |
| A4 own-trace rows | ≈ 0.3 actual (SmolLM3 s2: knock-in 14 min on one RTX) + the λ 0.01 rows from A3's chains | ✅ 2026-10-19 AICR `rtx-batch` (`a3_owntrace.sh`) |

**Where the campaign actually ran (closed 2026-10-19).** Explorer `multigpu` H200s (QoS 4 running / 8 submitted) carried the A2 sweeps, the A3 chains and eval racers, the development pilot's behavioural arms, the pass-2 development copies and one EF-conf behavioural arm; AICR `rtx-batch` (17 nodes × 8 RTX Pro 6000, 32 GPUs per user, 24-h wall) carried the TR-010e screen, all 13 other EF-conf behavioural arms and seven of the ten causal shards — 1-GPU / 64 GB jobs started within minutes despite a 275-job queue, but backfill considers only our five highest-priority pending jobs per partition, so submissions were paced and the behavioural arms ran in resumable 4-h chunks; Lambda 1× H100 boxes carried the pilot's causal half and the teacher's three EF-conf causal shards (the four student shards it had started were handed to AICR on the user's "race on rtx-batch" decision); AICR's devel partitions carried the smoke, the fp32 trainings and every CPU step. Three AICR nodes (<node>, <node>, <node>) failed jobs in their first seconds with uncorrectable ECC errors and were excluded.

Rules in force (memory `gpu-routing-rule`, `lambda-gpu-workflow`, `mistill-campaign-playbook`, `runpod-smoke-workflow`,
`check-loss-trajectories`): Lambda first, rent only when a batch is READY, continuous probe-and-launch
loop (stock rotates); every rented box staged from AICR with the xfer route capped at MTU 1500, 3 lanes per GPU, on-box
waiters, verified pull-back by containment before teardown; smoke every first-time config on `rtx-devel` / a box; read
the loss trajectory of every training; `df -h /work` ≥ 100 GB before any fp32 launch (each keeps a 45 GB transient
checkpoint); AICR scratch weights and the `repo` link re-touched before ~Nov 7. Added this campaign (playbook rules 49–55): exclude every unreviewed cell when regenerating paper numbers; a stage is "done" by its outputs, never by reaching the end of a script or by the presence of a timing file; never parse an instance name back into an identity; validate every id against the live inventory before stopping or cancelling anything; remote scripts go to a file and `srun --input=none`.

## 5. Files

**A1 instrument and cohort (Stages 3, 5, 5b):** `scripts/rebuttal/ef_build_cohort.py` (lock-guarded stages `lock → draw → retriever → shortlist → screen → cases → authored → freeze`; `selection_manifest()`; `authored --limit-cases K` binds the build to the exact first-K proposals; `freeze` verifies identities against the proposals file — 12 synthetic checks in `tests/test_ef_freeze.py`), `ef_build_cases.py` (eligibility from the screen traces; Excludes1 partners + curated pairs; the frozen candidate list; `--flip-source authored` with the author's edit as the evidence spans, `--selection-file`, `--cohort`; a scoring inventory = source ∪ inserted codes; approval sheets and ledger), `ef_author_export.py` (per-case authoring dirs + `README_AUTHOR.md`), `ef_generate.py` (vLLM, the eval's decoding, paired seeds), `ef_score.py`, `ef_intervene_generate.py` (`KeyMask` evidence / sham / random-head masks, `HeadTap` mean-ablation with fixed reference means, HF `generate`, `--shard I/N`, `--prompt-cache fresh`, cuDNN SDPA off; `src/mistill/keymask.py` GQA-folded fast path `MISTILL_KEYMASK_FAST=1` with per-slot provenance; `tests/test_ef_intervene.py` tests 1–6), `read_ef.py` + `read_ef_extra.py` (transitions, D decomposition, category secondary, HF G's, backend contrast, precision) + `ef_pooled_pairs.py` (the locked pair groups pooled per case; bootstrap over cases; exact sign test; the control sensitivities), `ef_common.py`; `plan3/ef_merge_shards.py` compares shard provenance relative to the host's tree root and records per-shard model paths / fast-path flags; `slurm/ef_screen.sbatch` (TR-010e), `slurm/rt003_retriever.sbatch` (`EXCLUDE_SUBJECTS`), `scripts/build_dt_corpus.py` (`--exclude` repeatable), `scripts/pilot_compare.py clustered` (A0.5b).

**Launchers and waiters (`scripts/rebuttal/plan3/`):** `efconf_pipeline.sh` (laptop: draw → retriever → shortlist → screen → cases, outputs checked at each step), `ef_freeze_authored.sh` (FROZEN.txt + FROZEN.meta), `EFCONF_AUTHORING.md` (the author's runbook), `ef_arm.sbatch` (one arm per GPU, `STAGE=gen|hf`; fp32 CoT-KD refs resolved to DT-000), `lambda_ef_box.sh` + `box_ef_hf.sh` + `pull_ef_box.sh` + `ef_merge_shards.py` (the causal half, one shard per Lambda box; efconf mode = primary pass, teacher named pair, fast path on, fixed reference means staged), `lambda_ef_gen_box.sh` + `box_ef_gen.sh` + `pull_ef_gen_box.sh` (the behavioural half on a box, `ARMS` list), `ef_gen_aicr_watch_efconf.sh` (the behavioural half on rtx-batch: ≤ 5 pending, 4-h chunks, completion by file counts, resubmits, `ef_read.sh`), `ef_hf_race_stop_efconf.sh` (AICR shards raced against the Lambda orchestrators: one owner per shard, live-id validation, node exclusion, orphan guard from the live process table), `ef_hf_merge_watch_efconf.sh` (per-arm merge when every shard is present, the causal read, `read_ef_extra.py --hf`, the 29-case sensitivity read, the Explorer push), `ef_gen_waiter_efconf.sh` (the Explorer gen lane: submissions within the QoS limits, first verified copy per arm, resubmits), `ef_gen_race.sh` and `ef_hf_waiter.sh` / `ef_hf_pass1_stop.sh` / `ef_hf_merge_read.sh` (the pilot's racers and the pass-2 copies), `ef_read.sh`; A2: `lambda_a2_box.sh`, `box_a2_run.sh`, `pull_a2_box.sh`, `a2_frontier_plot.py`, `a2_picks.md`; A3: `a3_launch.sh`, `a3_explorer_handoff.sh`, `a3_owntrace.sh`, `a3_s1_m2m3_waiter.sh`, `a3_sets_to_aicr.sh`; `race_stop.sh`; A0: `a05d_both_gates.py`.

**Changed elsewhere:** `src/mistill/intervene.py` (+ all-position mean-ablation + the invariance tests), `scripts/evidence_edit.py` (+ substitution), `slurm/rebuttal_stage2.sh` (λ-named arm tokens), `scripts/select_lambda.py` (+ `--family`), `scripts/boot_corpus_f1.py` (accept `_test`), `scripts/rebuttal/lambda/run_w35.sh` + `slurm/rebuttal_stage6.sh` (arm lists), `scripts/paper_numbers_rebuttal.py` (+ A0.5b cluster macros, own-trace k = 8, `PN_W01_JSON`; A1–A4 blocks pending), `scripts/paper_numbers.py` (`PN_EXCLUDE_RUNS`; self-check regexes for m4_paired's interval column), `scripts/dt002/stage_box.sh` (reused for staging).

**Reused as is:** `slurm/dt_train.sbatch` + `dt_train_body.sh` → `scripts/train_student.py`; `slurm/dt_eval.sbatch` → `eval_student.py` + `vllm_generate.py` (+ `dt002/tr009_pack.py` for the screen); `slurm/dt001_s6_chain.sh` / `dt001_s6_arm.sbatch` / `lambda_dt001_chain.sh`; `knockin_bins.py`, `read_knockin.py`, `read_side.py`, `m4_paired.py`, `read_m4.py`, `own_trace_run.py`, `scripts/rebuttal/{w35_read,w32_seeded_transfer,w12_paired_test,w12_m4_paired_arm,w24_three_seed_mean}.py`, `scripts/rebuttal/lambda/{run_chain2,run_w35,run_w32_arm,start}.sh`, `scripts/prefix_edit.py`, `read_prefix_edit.py`, `check_anonymity.sh` (before any snapshot sync — PLAN/ is a released path).

## 6. Verification gates and stage exits (each logged here with its date)

| stage | exit criterion | state |
|---|---|---|
| 0 Kickoff | memos A0–A4 with §1; this plan + walkthrough §0–§4; the paper repo's plan-3 file + stage board; the status refresh re-created; queues / stock / Lambda poller running; the approval-sheet format and four-part rule agreed; LOGBOOK entry; nothing claimed | ✅ 2026-10-15 00:20 ET (docs 00:15, A3 00:17, poller 00:18) |
| 1 Reconcile (writing + CPU) | presubmit green on the branch; every retired phrase gone; A0.5's numbers in memo A0 with cohort and estimand labels; A4's CPU parts; the prose diff staged for the user | ✅ **closed 2026-10-18 00:22 ET** — opened 2026-10-15 00:20; staged 00:57 Oct 15; the user's prose review Oct 17 (items 3, 4, 5, 6, 7, 11, 14 changed, applied by 00:01 Oct 18, stamp 6cda5c7); re-review Oct 18 approved, plus the reviewer's local copy corrections (stamp 0176629); presubmit on the branch 21 PASS / 4 WARN / 1 FAIL (the deferred release check); every retired phrase gone; A0.5's numbers in memo A0 §3 with labels; A4's CPU parts = A0.5(c)–(e) (ran Oct 15; memo A4 §2–§5); the merge and release refresh at Stage 8 |
| 2 fp32 replication | both seeds trained, evaluated, chained; own-trace and edit pass read; the primary effect with its three fields in memo A3; artifacts on both clusters | ✅ **closed 2026-10-15 16:13 ET** — launched 00:17; trainings 04:54 / 06:35; test evals 06:54 / 08:36 (verified by content); task field 08:41 (uncertain); chains complete 15:41; primary read 15:58 (pooled own-heads POSITIVE +0.030 [+0.023, +0.037]; seed pattern recorded); own-trace + edit pass read 16:01; artifacts two-sided 16:10–16:13 (push script + the W0.1 sync); memo A3 §2–§6a complete; walkthrough §5–§6 rewritten |
| 3 Instrument (code; development cases only) | the six A1 scripts, the `HeadTap` mode and the four invariance tests built and passing; the 3-development-case smoke build → generate → score → intervene end to end; no confirmation cohort exists | ✅ **closed 2026-10-15 08:39 ET**: built + tests PASS (9a2a6e2…6d80092); smoke: vLLM half read 02:09, HF half (teacher 05:04, MISTILL 05:11, CoT-KD 08:37) read 08:39 by `ef_read.sh` → `REBUTTAL/A1/smoke_dev3/{score_behav.json, read_ef.json, read_ef.md}` (behavioural D / rates / power lines; causal ΔD per intervention for teacher and both students; L contrasts with clustered intervals; timing: vLLM 247–318 gen tok/s at 24 concurrent, HF ≈ 20–24 decode steps/s, median ≈ 7.7k generated tokens, ≈ 12.8k s wall per arm for 27–33 generations). No confirmation cohort exists. Smoke numbers are plumbing (3 cases, n = 2), nothing claimed |
| 4 Matched selection sweeps | every validation cell of the protocol for MISTILL and RandHeads pool 0 read by `select_lambda --family`; picks logged with the edge rule; the validation frontier plotted; test evals + chains + third seeds at the picks submitted | ✅ closed 2026-10-17 03:49 ET: frontiers read (`select_mech.json`, `select_mech_randheads_pool0.json`), picks final after one boundary cell each (MISTILL λ 0.03; RandHeads pool 0 λ 0.3), six test cells + chains complete on both clusters, readers run → recovery (A), qualifier *improvement on both endpoints* |
| 5 Pilot and lock (the first scientific gate) | the 30-development-case pilot scored for teacher, MISTILL s0, CoT-KD s0 (D, s, rates); the generator's error rate from the author's 30-case check; throughput benchmarked (vLLM and HF) and the arm list cut; n samples, δ, sample size, eligibility and sampling rules, regime, operator, reference means, primary / secondary split, the primary L contrast, multiplicity fixed; memo A1 §1b committed BEFORE any confirmation cohort is drawn | ✅ closed 2026-10-17 21:59 ET: development pilot complete and read (behavioural 04:51, HF primary pass 17:58; memo A1 §2), lock brief accepted by the user in full, **memo A1 §1b committed (stamp eb4573c) before any EF-conf draw**, `LOCK.json` written from it (dde9720) |
| 5b Confirmation cohort | EF-conf drawn under the locked rule with its manifest row and the disjointness assertion; `TR-010e` + events complete and labelled as screen outputs; every primary case approved or excluded with reasons; exclusions frozen; the frozen candidate lists and four condition sets built; no evaluation output exists | ✅ **closed 2026-10-18 22:24 ET** — opened 2026-10-17 22:01: draw 22:0x · RT-003e 22:41 · shortlist 23:11 · TR-010e screen 02:01 Oct 18 (300 / 300) · proposals 02:05 / 02:13 (232 under the locked rule) · K = 60 (18:3x) → 80 (21:37; dated §1b.1) · authored by the user (33 edited / 47 unchanged of 80) · FROZEN.txt 21:49:53 · authored build 21:50 (33 built; 80-row ledger = selection_first_80.json) · the user's ledger 22:18 (33 accept / 47 exclude with reasons) · `freeze` 22:24:27 (identities verified; 80 = 33 + 47; 232 = 80 + 152; §3.2 row filled); no evaluation output exists; the matching-deficit handling note (memo §1b.1) awaits the user's confirmation before Stages 6 / 7 |
| 6 Confirmatory passes | A1 behavioural cells for the core arms on the approved EF-conf cases (secondary cohort if throughput allows); A2 third seeds + test evals + chains; A4 own-trace rows; all on both clusters; readers run; memos A2 / A4 verdicts; A1's behavioural half against A–D | ✅ **closed 2026-10-19 13:13 ET** — opened 23:52 Oct 18: A1 behavioural cells for all 14 locked checkpoints on the 33 accepted EF-conf cases (AICR rtx-batch in 4-h chunks; one arm from Explorer; containment 14 × 4 × 132; two-sided); readers on the complete set 13:04–13:1x (`ef_read.sh`, `ef_pooled_pairs.py`, `read_ef_extra.py`); the behavioural half read against A–D: the primary not detected (pooled ΔD +0.019 [−0.023, +0.061]; detectable δ 0.061), letter assigned at the Stage 7 read; A2 third seeds + test cells + chains (Stage 4); A4 own-trace rows (SmolLM3 s2 read 12:0x; Qwen λ 0.01 from A3); memos A2 §3–§6 (await the user) and A4 filled; the secondary cohort not run (authored flips for EF-conf only — stated) |
| 7 Causal half | HF clean, sham, targeted-read and component-necessity generations on the approved cases for the fixed arms; ΔD against controls, L with its interval, validity and accuracy; teacher and student separately; scope stated; memo A1 verdict; walkthrough §5 rewritten | ✅ **closed 2026-10-19 21:31 ET** — opened 23:52 Oct 18: HF clean / sham / target on the 33 accepted cases for the fixed arms (teacher: named pair + own top-40, 330 slots, 3 Lambda H100 shards + 1 AICR shard; bf16 MISTILL s0 and bf16 CoT-KD s0: own top-40, 198 slots each, AICR), decode regime, fast path on, the fixed development reference means; merged with coverage (`ef_merge_shards.py`), two-sided; read 21:2x — ΔD against the controls per arm, L −0.038 [−0.121, +0.045] not supported, the 29-case sensitivity, validity and accuracy per intervention, teacher and students separately, scope stated; memo A1 verdict (C); walkthrough §5.5 rewritten. Component-necessity and random-set interventions: run on the development cases (pass 2, Explorer) only, not on EF-conf (budget; secondary per the lock) |
| 8 Integrate under review (entry ≤ Oct 29) | every closed item's ledger row at `landed` on the branch after the user's review; macros through the pipeline; App. N / RI ids; the evidence checklist filled; presubmit green; snapshot re-synced and tagged; pending list explicit | ✅ **closed 2026-10-22 ≈ 00:30 ET** — the user's closing reviews (Oct 19) and closing assessment (Oct 21, [6, 6, 4, 6]) applied; pipeline runs 1–5 (14,757 numbers, 0 pending, 32 mirror self-checks); edits merged to `main` 88a6f32 (tag `iclr2027-discussion-20261022`); App. O entries R-D30–R-D36 + RESULTS_INDEX rows; release re-synced (anon 6a74442, tag `iclr2027-revision`); presubmit 25 PASS / 3 WARN / 0 FAIL; pending list explicit (not run: A1 secondary cohort, A2 extension tier, SmolLM3 fp32 selection, base / SmolLM3 A1 arms; optional: Tables 54–55 split, SmolLM3 paired checks in the manuscript) |
| 9 Close | upload candidate built from merged `main`; two-sided cluster audit; this plan and the walkthrough at current state; LOGBOOK closed; scratch re-touch done; Lambda torn down after verified pulls | ✅ **closed 2026-10-22 ≈ 00:35 ET** — upload candidate built from merged `main` (presubmit green); two-sided audit of 56 DT-003 artifact dirs clean; this plan and the walkthrough at current state; LOGBOOK closed; scratch re-touched; Lambda: nothing billing; board cron and poller off |

Gates that apply to every stage: a smoke before any first-time config takes a cluster slot; `config.json` of every
compared pair diffed (precision parity); readers reproduce every memo number by containment; nothing pending counted as
evidence; a positive result that cannot distinguish the competing explanations is not a result.

## 7. Results against the pre-registration

| workstream | pre-registered reading | measured | outcome |
|---|---|---|---|
| A3 primary (pooled own-heads P2C k = 40, 3 seed pairs) | three fields (§1.1) | pooled note-clustered +0.030 [+0.023, +0.037] (median +0.032; 118 / 32 notes; sign p 8.8e-13; Wilcoxon 1.6e-12); per seed pair +0.041 [+0.032, +0.051], +0.047 [+0.037, +0.057], +0.002 [−0.007, +0.011]; task −0.012 [−0.026, +0.003] (read 2026-10-15 15:58 / 08:41 ET; `REBUTTAL/A3/`) | **pooled effect POSITIVE; seed pattern "pooled positive; two seed pairs positive, one near zero"; task effect UNCERTAIN** — secondary: own-trace +0.029 [+0.006, +0.051] (137 notes), prefix-edit transfer +0.053 [+0.042, +0.064], M2 lift −0.262 [−0.366, −0.170]; k = 8: the pooled comparison REVERSES (−0.258 [−0.270, −0.247]) → the gain is specific to k = 40 (a required qualification); M2 = dimensionless shortlist-region lift, seed 1 through zero; own-trace pooled over 137 DISTINCT notes (common 105 / 103 / 104). **Closing review 2026-10-19: approved** (replacement §4.4 wording; table cells under the median convention 0.894 ± 0.003 vs 0.859 ± 0.028; R-D22 kept, new id) |
| A2 — recovery (A) + task qualifier *improvement on both endpoints* (read 2026-10-17 03:49 ET) | own-heads P2C k 40, MISTILL λ 0.03 − RandHeads pool 0 λ 0.3, note-clustered over 150 test notes × 3 seed pairs: **+0.065 [+0.053, +0.077]**, 125 / 25 notes, sign p 3.4e-17 (per pair +0.062 / +0.070 / +0.063, all intervals > 0); task corpus micro-F1 **+0.032 [+0.019, +0.044]** (per pair +0.043 / +0.029 / +0.023); secondary: k 8 +0.114 [+0.104, +0.124], M2 read-side lift −0.426 [−0.650, −0.261] (RandHeads higher), P1 k 40 −0.011 [−0.014, −0.007]; tie-band margins 0.0040204002 / 0.0041750956 disclosed; **0.005-band sensitivity (read 2026-10-19): picks change to λ 0.1 / λ 0.03 (the latter an unextended lower-boundary choice)** — selection sensitivity over the evaluated cells, the primary conditional on the locked rule | `REBUTTAL/A2/m4_paired_M6_*.md`, `boot_corpus_f1_a2.json`; memo A2 §3–§6; outcome (A), qualifier *improvement on both endpoints*; **closing review 2026-10-19: approved (A)** with corrections — M4 = normalized margin recovery (never an event fraction), table cells under the median convention (0.880 ± 0.004 vs 0.821 ± 0.003), M2 dimensionless, the unit = 150 notes, scope = one frozen pool / configurations after tuning; both recovery and task ids registered |
| A1 primary (D, bf16 pair, EF-conf) + ΔD + L | A–D (§1.2); the lock's values in memo §1b; sensitivities per §1b.1 | **behavioural** pooled ΔD bf16 MISTILL − bf16 CoT-KD +0.019 [−0.023, +0.061] (33 cases; 15 / 13 / 5; p 0.85; detectable δ 0.061); fp32 −0.006 [−0.057, +0.042]; teacher D +0.511. **causal** (read 2026-10-19 21:2x) target − sham ΔD: teacher −0.023 [−0.091, +0.045] (named) / +0.030 [−0.049, +0.106] (top-40), MISTILL +0.004 [−0.068, +0.076], CoT-KD +0.042 [−0.011, +0.095]; L −0.038 [−0.121, +0.045] (29-case sensitivity −0.034); validity intact; `REBUTTAL/A1/efconf/` | **(C) — evidence-use transfer tested on this population and not detected**; neither sentence of (A) licensed; precision stated separately (behavioural δ 0.061 as a normal approximation; causal L 0.122, per arm 0.077–0.115); memo A1 §5. **Closing review 2026-10-19: approved as a scoped non-detection** with corrections (control statistic = agreement with the original v, expected A-only rates added; positive directional sensitivity with incomplete switching; the decode-time direct reading route; teacher execution-path offset +0.098 [+0.019, +0.174], no student offset detected; positions 21 / 60 / 71 / 40 / 55 disclosed; accounting 300 / 232 / 80 = 33 + 47 / 152) |
| A4 rows | descriptive (§1.4) | CPU parts (A0.5c–e, Oct 15; memo A4 §3): SmolLM3 paired common-note k = 40 +0.562 (24 notes) / +0.271 (26), k = 8 null / negative; both-gates intersection +0.324 on 3,128 events, raw margins beside; verified-rejection coverage 181 events. GPU own-trace rows: Qwen λ 0.01 s0–s2 own ki@40 0.914 / 0.902 / 0.885 (own − TF +0.028 / +0.014 / …; 123–127 notes; A3 read Oct 15); SmolLM3 s2 0.904 vs TF 0.724 on 40 / 150 (Oct 19) | **complete** (descriptive; no branch) — every row carries its denominator; **closing review 2026-10-19: approved** — SmolLM3 s2 = 41 traces complete / 40 measurable (the denominator), range 40–75, k = 8 within-arm +0.032 stated (no unqualified "no k = 8 gain"), supports 24 / 26 notes, no CoT-KD s2 counterpart; enters Table 49 / App. L.4 at Stage 8 |

## 8. Docs and closing rule

- This file is rewritten to current state after each stage (status block first; the 4-hourly refresh keeps the status
  block current); `WALKTHROUGH/DISTILLATION-TRANSFER-TESTS.md` is rewritten (never appended) as results land, its §6 a
  draft for the user's review; `LOGBOOK.md` gets one chronology entry per session, a run record per job and the decision
  rows; `scripts/rebuttal/README.md` lists every plan-3 script with its status.
- **Nothing enters the paper until the user has reviewed the diff** (user, 2026-10-14): every edit is staged on the
  paper repo's branch with its diff; every result is recorded (memo, ledger row, macros prepared) so integration is a
  review-and-merge step. Numbers reach the paper only through the numbers pipeline.
- Pre-registered outcomes (§1) are never edited after a run; corrections before a readout are recorded as such with a
  date; results are read against §1 as written.
- `check_anonymity.sh` before any snapshot sync (PLAN/ is a released path); no note or trace text anywhere in this
  repo's documents (aggregates and metadata only).
- Closing rule: the campaign closes when §7 is filled for every workstream that ran (pending items listed as pending,
  never as evidence), the walkthrough's §5–§6 are written with intervals, both clusters hold every artifact (two-sided
  audit), and the paper carries the merged, user-reviewed edits through the pipeline with a green presubmit. Hard stop
  Nov 4; Stage 8 opens no later than Oct 29 whatever is still running.
- Closing-rule status (2026-10-22 ≈ 00:35 ET): **MET — the campaign is closed.** §7 filled for every workstream that ran with the user's dispositions; walkthrough §5–§6 in the approved wording; both clusters hold every artifact (56-dir two-sided audit, 0 mismatches); the paper carries the merged, user-reviewed edits through the pipeline with a green presubmit (25 PASS / 3 WARN / 0 FAIL); the release is re-synced. Not run and stated: the A1 secondary cohort, the A2 extension tier, the SmolLM3 fp32 selection, the base / SmolLM3 descriptive A1 arms.
