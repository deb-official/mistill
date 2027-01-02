# ICML round 2, track P0-REC: zero-GPU reads (pre-registration, 2026-12-19)

Written and committed BEFORE any of the outputs below exist (author's go on the round-2 synthesis, 2026-12-19;
`stamp icml2027/round2_work/BRIEF_COMMON.md`). Departures are dated amendments at the end of this file.
Only aggregates leave AICR (no note, trace or generation text is read into the session: memory `no-mimic-text-in-session`).

Readers (committed with or after this note, before they run): `scripts/icml_r2/read_r2.py` (sections 1-7 and F) and
`scripts/icml_r2/param_audit.py` (section 5). Each writes its lock first (`artifacts/ICML-R2/<name>_LOCK.json`: git
commit, sha256 of the reader and of every input file list) and refuses to run from a dirty tree. Outputs:
`artifacts/ICML-R2/R2_RESULT.json`, `artifacts/ICML-R2/PARAM_AUDIT.json`. The numbers pipeline
(`scripts/paper_numbers_icml.py`) only loads these files; it computes nothing new from them.
All resampling: numpy default_rng(0); 10,000 draws unless stated.

Run sets. Teacher map: `HD-001` (Table 1, the 100 characterization notes); `HD-002` (shortlist run) as a secondary.
Headline student contrasts ("H"): SmolLM3-3B bf16 MISTILL (`mech`, λ 0.1) − bf16 CoT-KD (`vanilla_bf16`), seeds 0-2;
SmolLM3-3B fp32 MISTILL (`mech_fp32_l0.001`) − fp32 CoT-KD (`vanilla`), seeds 0-2; Qwen3-4B bf16 `mech` − `vanilla_bf16`,
seeds 0-2; Qwen3-4B fp32 `mech_fp32_l0.01` − `vanilla`, seeds 0-2 (seed i against seed i). λ of every arm is checked
from its dumped config.json before any number is computed (memory `bf16-fp32-check-lambda`); a mismatch stops the reader.

## 1. I and I_NULL of each kind's top-16 (R6 W1)

For P1, P2, P2C: the top-16 heads of `head_sets_contrast.json` (ranking by I_c = I_kind − I_NULL). Per head, over notes:
mean I_kind (raw, exact-merged as read_attribution.Note.importance), mean I_NULL, I_c, and the head's rank under raw I_kind.
Summaries per kind: n_neg = heads with mean I_NULL < 0; amp = Σ_top16 max(0, −I_NULL) / Σ_top16 I_c (share of the top-16's
I_c that comes from subtracting a negative NULL effect); top-16 overlap raw vs contrast.
**Reading (per kind):** "amplification supported" if n_neg ≥ 9 AND amp ≥ 0.50; "partly" if exactly one holds; "not
supported" if neither. Supported or partly → the paper softens "decision-specific" for that kind and says the knock-in
results (which do not use I_NULL) stand; not supported → the paper reports the values as the answer to R6 W1.

## 2. Necessity with a floor, ratio of sums, flips (R6 W3)

From the stored `patch2.jsonl` of HD-001 (and HD-002), configs global / random / bottom, k ∈ {3, 8, 16, 40, 100}, per kind:
(a) floored ratio: per event (clean − ablated) / max(|clean|, 1 nat) (the `mech.MARGIN_FLOOR`), mean per note, median over
notes; (b) ratio of sums: per note Σ(clean − ablated) / Σ|clean|, median over notes; (c) flip share: events with
clean > 0 and ablated < 0, over events with clean > 0 (pooled, and median over notes); and the global > random sign
test over notes under (a) and (b).
**Reading:** Table 1's necessity claim holds under the floor if, at k = 8 and k = 40 for every kind, global > random on
both (a) and (b) with sign-test p < 0.05. Otherwise the failing (kind, k) cells are named in the paper.

## 3. Donor kinds at P2 / P2C (R6 W5; `tasks/icd.py:21` lets P2 and P2C donate to each other)

Counts, over knock-in events above the range gate, of P2C events with a P2 donor and P2 events with a P2C donor (HD-001,
HD-002, and the M6 cells of run set H). P2C knock-in recovery at k = 40 (global and random) recomputed on events with a
P2C donor only (median over notes; HD-001 and run set H, with the H contrasts note-clustered as in section 4).
**Reading:** the mixed donor rule does not drive the P2C result if the same-kind-only global recovery is within 0.10 of
the stored value and global > random (sign test over notes p < 0.05) in HD-001, and every H contrast keeps its sign
and detection. Otherwise it is stated as a qualification. The text's "same kind" is corrected either way.

## 4. M4 on common events (R6 W6: the knock-in range gate is applied per arm)

For each H contrast, P2C at k = 40 and k = 8: per seed pair, keep events usable (range > 1 nat) in BOTH arms (same note,
same event index; a note whose events.jsonl differs between arms is excluded and counted); per-note mean recovery
difference; note-clustered mean over the seed pairs, note bootstrap.
**Reading:** "robust to the gate" if every contrast keeps its sign and its detection (95% interval excludes 0 or not) as
in the stored per-arm-gate read; otherwise the common-event value is the one the paper reports for that contrast.

## 5. Parameter-update audit, bf16 vs fp32 (R1 W1.1, R2; CPU)

`param_audit.py` on the seed-0 final checkpoints of: SmolLM3-3B bf16 CoT-KD, bf16 MISTILL, fp32 CoT-KD, fp32 MISTILL λ 0.001;
Qwen3-4B bf16 CoT-KD, bf16 MISTILL, fp32 CoT-KD, fp32 MISTILL λ 0.01; against the untrained model in bf16. Per module group
(attention q/k/v/o, MLP, norms, embeddings/LM head): fraction of elements whose bf16 value changed; relative Frobenius
norm ‖W − W0‖ / ‖W0‖. The fp32 runs are saved in bf16 (`train_student.py:849-850`), so their numbers are the bf16-rounded
result of fp32 training; this is stated beside them.
**Reading:** the rounding account ("small updates round away in bf16") is supported if, for both students and both arms,
the bf16 run's changed fraction of attention and MLP weights is below half of the fp32 run's; contradicted if it is at
least as large; otherwise mixed. Descriptive; it decides no claim about the method.

## 6. Off-shortlist predictions (the retriever "ceiling"; coding assistant)

Per arm and seed of Tables 2 and the H contrasts (test evaluations): predicted codes, predicted codes not in that note's
shortlist (`<set>/<note>/spans.json` code keys), and how many of those are gold. micro-F1 recomputed with off-shortlist
predictions dropped (the ceiling enforced), and every matched task contrast recomputed under it (mean-note F1, note bootstrap).
**Reading:** "wording fix only" if every arm's micro-F1 changes by < 0.005 and no non-inferiority verdict changes;
otherwise the enforced numbers are reported beside the stored ones.

## 7. Target-key collision count (DT-009 note 3; `targets.py:135-137`, `align`)

From every stored target directory a headline arm's config.json names: P2-phase rows, rows in groups of repeated keys,
groups, rows never used as a target (group size − 1 per group). Descriptive; disclosed in the appendix as found.

## 8. Statistics beside every training contrast (round-2 D)

For every MISTILL − CoT-KD matched contrast (the four H contrasts, the three 7-8B students, bf16 vs bf16) and the
Part T / MCD contrasts that have per-note M4 cells:
- own heads (P2C k = 40 and k = 8): note-clustered note bootstrap (as now); seed-level: t interval over the seed pairs'
  note-mean differences (df = pairs − 1); two-level: resample seed pairs, then notes within each drawn pair.
- task: mean-note F1 (read_dt's per-note F1, seed-averaged, note bootstrap: the number the paper has called "micro-F1"
  intervals until now) and corpus micro-F1 (pooled TP / predicted / gold, seed-averaged per replicate, note bootstrap,
  as `boot_corpus_f1.py`); each also seed-level (t over seed pairs' differences) and two-level.
- non-inferiority: the lower bound of every interval above against the margin −0.02 (fixed for MuSiQue before its run,
  applied post hoc here), a verdict per estimand and interval type, for all seven comparisons.
No reading changes a pre-registered verdict; the paper reports each comparison's lower bounds and says which estimand
and interval each sentence uses.

## F. Can Table 1 be cross-fit from stored data? (R6 W10c, synthesis §4)

The global sets are ranked and evaluated on the same 100 notes. The knock-in / necessity margins are stored only for
the global sets, so a cross-fit (rank on half A, evaluate on half B) is computable at zero GPU exactly where the half-A
top-k equals the global top-k. 200 random half-splits (rng 0); per kind and k ∈ {3, 8, 16, 40}: share of splits (both
halves) whose contrast top-k equals the global top-k, and mean set difference otherwise.
**Reading:** where every split agrees, the stored Table 1 value IS the 2-fold cross-fit value (each note evaluated with a
set ranked without it) and the paper says so; where not, the cell is "not cross-fit", with the GPU cost of a held-out
knock-in pass (from the HD-001 faithfulness pass: ≈ 12 GPU-h for 100 notes, all kinds and k) stated in the report.

## Amendment 1 (2026-12-19, before any section was read)

The first run (AICR 2274605) stopped at the λ check before computing anything: the 7–8B run directories on AICR are empty
(the scratch purge removed `config.json` with the weights). No result was produced or looked at. Change, procedure only:
- Qwen3-8B: the four cells' `config.json` (mech_l0.1 s0/s1, vanilla_bf16 s0/s1) are copied from Explorer
  (`${EXPLORER_DURABLE}/artifacts/DT-001/runs/`) to `artifacts/ICML-R2/configs_explorer/` (sha256 identical on both
  ends: 2fdf8975…, 6eca6fd5…, dfdf6148…, 769a5505…); all four read bf16, λ 0.1 / CoT-KD, seeds 0 / 1. The check runs on them.
- Llama-3.1-8B-Instruct and DeepSeek-R1-Distill-Llama-8B: no copy survives on either cluster. Their precision and λ are
  taken from the run name and the DT-006 record (PLAN/DT-006-EVIDENCE.md: λ 0.03 / 0.01 by select_lambda, bf16 recipe), and
  R2_RESULT.json marks them `config: purged`. The paper says so where it reports them. All 7–8B arms are bf16, so no
  bf16-vs-fp32 comparison rests on a name.
No reading, threshold, run set or statistic changes.

## Amendment 2 (2026-12-19, before any section was read)

The second run (AICR 2274710) stopped at the λ check, again before computing anything: Llama-3.1-8B-Instruct and
DeepSeek-R1-Distill-Llama-8B have a test evaluation at seed 0 only (their seed 1 was trained for the own-heads reads,
PLAN/DT-006-EVIDENCE.md Stage 1c; the paper's 7–8B task column is seed 0 for these two). Change: their §8 task contrast is the
single seed-0 pair, so only the note-bootstrap interval exists and the seed-level and two-level cells are reported as not
computable; the own-heads contrasts keep seeds 0 and 1. Nothing else changes.

## Amendment 3 (2026-12-19, procedure; nothing was written or looked at)

The third run (AICR 2274775) crashed in §7 (a seed-1 lookup for the Llama / DeepSeek task arms that amendment 2 removed)
before writing R2_RESULT.json, so no result exists. Fixes: §7 skips seeds without a test evaluation and maps any stored
`/artifacts/` target path (box or Explorer) onto the same tree under the artifacts root; an empty bootstrap input returns
NaN and logs its caller instead of a silent numpy warning. No reading changes.

## Amendment 4 (2026-12-19, §4 procedure; before any common-event value existed)

The fourth run (AICR 2274886) completed, but §4 excluded every note (450 of 450 note-pairs per contrast): the byte hashes
of the two arms' `events.jsonl` differ although their parsed records are identical (checked on one note-pair: the same 283
records, no field differs). The common-event values were therefore empty (NaN) and nothing about them was read. Change:
"a note whose events.jsonl differs" is tested on the parsed records, not on the bytes. §1–§3 and §5–§8 are unaffected; the
rerun recomputes them identically (fixed resampling seed) and the paper takes every section from the rerun.

## Amendment 5 (2026-12-19, §4 procedure; before any common-event value existed)

The fifth run (AICR 2274974) still excluded every note in §4: besides the event identity, each arm's `events.jsonl`
records per-arm measured fields (`margin`, `site`; checked on 40 notes of SmolLM3-3B seed 1, where these are the only
fields that differ). The comparison is therefore made on the event identity only: kind, code, mention index, character
index, position q and target id. The common-event values were again NaN, and nothing was read from them.

## Amendment 6 (2026-12-21, §8 statistic; a bug fix, applied before any re-read is interpreted)

Round-3 reviewers (R3c A4; checked in `icml2027/reviews/round3/verify/V_R3c.md` A4 and the synthesis, fix 2) found that the
seed × note ("two-level") bootstrap of §8 (`read_r2.py`, `two_level`) drew the notes independently inside each drawn seed pair,
although every pair is read on the same notes. That breaks the cross-seed covariance of the per-note differences and
understates the note variance, so the seed × note intervals were too narrow. It affects only the seed × note intervals (the
own-heads and task "two_level" fields: Tables 50–51 and the "resampling seeds and notes" count); the note bootstrap
(seed-averaged per note; corpus micro-F1 with one index set shared across pairs) and the seed-level t intervals are unaffected.
Fix: each replicate draws the seed pairs with replacement and ONE note index set over the notes, shared by every drawn pair;
the per-pair differences are aligned by note id (own heads: dicts keyed by note over the union of the pairs' notes, a pair
missing a drawn note averaging over the drawn notes it has; task: the arrays already share one note order, which `s8_task`
checks). Unit test: `tests/test_icml_r2_two_level.py`. Consequence for the stream: the corpus micro-F1 note bootstrap of §8
draws from the same generator after the mean-note two-level call, so its interval moves by resampling noise only; it is
re-reported from the re-read. The re-read is run once from the committed fix, writes to a new directory
(`artifacts/ICML-R2-A6/`; the original output stays), and the numbers pipeline takes §8 from it (`MISTILL_R2=ICML-R2-A6`).
No margin, threshold, run set, estimand or reading rule changes, and this fix is applied before any re-read value is looked at.
