# DT-018: focused fp32 SmolLM3 replication

Status: **Stage A approved, 2026-12-27; calibration, full-target preparation, and longest-note preflight are the remaining launch
gates.** All 18 training-step checks and all four one-note intervention checks pass. The author approved AICR plus two H100s under
the 480-GPU-hour total cap, with at most 250 Lambda GPU-hours / $947.50, and exact training-only event-loss calibration. The 24
cells start only after those three gates pass under their locks. Fresh-patient Stage B still requires a separate approval.

Privacy: training and reads use the established enclave. Only aggregate metrics, intervals, counts, and configuration hashes leave
AICR. No note, trace, generation, patient identifier, or per-note value is read into the session or written to a result file.

## 1. Why two stages are necessary

The existing fp32 SmolLM3 seed-0 cells give top-40 gains of +0.158 at λ 0.01 and +0.136 at λ 0.03, but their task intervals do
not establish non-inferiority, and both doses have already been read on the existing test notes. A larger seed-0 gain at λ 0.1 has a
task cost. The new work therefore has two distinct statuses:

- **Stage A — exploratory replication:** both doses, three seeds, matched simple controls on the existing cohort. No result from
  this stage is called confirmed or task-safe.
- **Stage B — fresh-patient confirmation:** at most one dose, frozen by the rule below, evaluated on new patient-disjoint notes.
  This is the only confirmatory stage.

All MISTILL-type cells use the corrected `nearmiss` target key, including newly trained seed-0 cells. Existing seed-0 cells with
the legacy key are motivation and reference only; they are not mixed into the new matched contrasts.

## 2. Stage A arms and fixed choices

Student: SmolLM3-3B with fp32 master weights, the established 493-note training recipe and seeds 0, 1, 2. Doses: λ 0.01 and 0.03,
both carried through every stage-A arm. CoT-KD uses the existing fp32 seeds 0–2 after configuration and checkpoint verification.
Every other arm is newly trained with identical data order, epochs, optimizer, precision, and evaluation settings.

1. **Full MISTILL:** the reference arm's actual terms and pools with the corrected target key.
2. **Attention-only:** the same corrected targets and ranked pools, `--terms attn`; this isolates the interaction contribution.
3. **A-attn, genuinely patch-free:** teacher and student heads selected by attention mass on the decision region at the same decision
   rows on the ranking notes, with no attribution, ablation, patching, margin, causal prose pool, or causal weight. Each pool uses a
   fixed normalized rank decay `w_j ∝ 1 / (j + 1)` for j = 0, …, 39 and `--terms attn`. Target rows and the corrected near-miss key
   otherwise match full MISTILL.
4. **Event-weighted CoT-KD:** no attention supervision. Token CE/KL weight increases at the teacher's decision events and P1 window
   positions, aligned to SmolLM3 tokens through the student's realized events and canonical shared-text spans. Repeated mappings
   take the maximum weight once. This requires a new cross-tokenizer implementation; the existing same-tokenizer Qwen implementation
   is not reused incorrectly.

For each dose, the event-weight multiplier is chosen once on seed-0 training batches, before any test evaluation. The original
fixed-candidate smoke established that the ratio is linear in `w - 1` and that candidate 8 still under-matches full MISTILL. Under
the author's 2026-12-27 amendment, the multiplier is derived directly as `1 + target_ratio / ratio_at_w2`, giving 18.707734 at
λ 0.01 and 54.122507 at λ 0.03. Two one-step training smokes must verify the derived ratios and all precision/alignment checks.
The verified multipliers are frozen for all three seeds; no recovery, test score, or fresh-patient outcome participates.

No arm selects a dose, head pool, or target by its Stage A test result. A-attn's simple rule is deliberate: if it ties full MISTILL,
it becomes the preferred method and the causal ranking is reserved for evaluation.

## 3. Stage A readout

Primary readouts are P2C own-heads normalized recovery at k = 40, raw `ki - corr` nats and ratio of sums on common events; k = 8,
P2, unique-query weighting, first/repeat strata, gate coverage, and valid-answer rate are secondary. Rank heads on the 100 validation
traces and read interventions on the 150 test notes using the DT-016 identity guards and patient-disjoint donor checks.

The two primary contrasts are full MISTILL minus A-attn at λ 0.01 and 0.03, note-clustered over three seed pairs. Use Holm's
correction across these two contrasts. For eligibility, a positive Holm-adjusted result means a positive point contrast and adjusted
p < 0.05. Each two-sided p-value comes from 10,000 note-cluster bootstrap draws of the three-seed-averaged per-note contrast, with the
+1 tail correction; Holm uses the sorted pair. The seed-level and seed × shared-note intervals are reported beside it, not replaced by
this gate. Secondary contrasts are full MISTILL minus attention-only and event-weighted CoT-KD, and every
arm minus CoT-KD. Report the note bootstrap, seed-level t interval, and corrected seed × shared-note interval for every primary and
secondary contrast. With three seeds, the seed-level uncertainty remains a central limitation.

Task endpoints are corpus micro-F1 and mean-note F1 against precision-matched CoT-KD, with valid-answer rate beside them. The
existing −0.02 margin remains post hoc for this clinical cohort and is not relabeled pre-registered. DT-016's raw-nats, range, ratio
of sums, and sign-transition columns accompany normalized recovery.

A dose is **eligible for Stage B** when, in Stage A:

- full MISTILL's mean top-40 gain over CoT-KD is at least the existing +0.10 meaningfulness reference;
- full MISTILL is above A-attn with a positive Holm-adjusted primary result;
- its corpus micro-F1 point difference from CoT-KD is no worse than −0.02, with no claim that three seeds establish non-inferiority.

If both doses are eligible, Stage B uses the one with the larger Stage A seed-mean full-MISTILL gain over A-attn, breaking a tie by
the smaller λ. If none is eligible, Stage B does not run and Stage A is reported as exploratory evidence against promoting the method.

## 4. Stage B fresh-patient confirmation

Construct a fresh patient-disjoint test cohort under the existing corpus builder, excluding every patient used by the 493 training
notes, 100 validation traces, and 150 current test notes. Target 150 notes, one per patient, with the same inclusion and trace-quality
checks; record the screen denominator and do not replace patients based on outcomes.

Freeze the selected dose, every trained checkpoint, A-attn's head-selection rule, the event-weight multiplier, all rankings, and the
readout before generating Stage B teacher traces. No retraining or further selection occurs. New teacher traces and student test
generations are required; the own-head rankings remain frozen from the validation traces.

The Stage B primary contrast is full MISTILL minus A-attn at the frozen dose, top-40 P2C own-heads recovery, note-clustered over the
three seed pairs with the same three interval reports and raw/common-event diagnostics. Task non-inferiority uses corpus micro-F1
with a lower bound above −0.02; valid-answer rate is a safety endpoint. Attention-only, event-weighted CoT-KD, and CoT-KD are the
matched controls. All Stage B outcomes, including failure to reproduce, are reported.

## 5. Implementation and verification

- Add synthetic tests for cross-tokenizer event-weight alignment, repeated-event maximum weighting, fixed rank-decay pools, absence
  of causal inputs to A-attn, corrected near-miss keys, initial-loss multiplier selection, and the Stage B selection rule.
- Extend DT-016's aggregate reader rather than introducing a new bootstrap or gate definition. Include sibling, competitor, and
  near-miss identities and the corrected shared-note draw.
- Run one training-step and one-note intervention smokes for every new arm before any full cell. Verify optimizer precision, saved
  dtype, loss activity, corrected target-key coverage, and checkpoint hashes.
- Before the full launch, report the number of new cells, measured smoke time and memory, and projected GPU hours for author approval.
- Locks cover the plan, trainers, target builders, readers, tests, and manifests. Negative, tied, reversed, and task-failing cells are
  all reported. Stage A and Stage B numbers carry separate exploratory and confirmatory labels in generated results and prose.

## 6. Frozen implementation details before the smoke

- `scripts/dt018/rank_attention.py` constructs teacher events with the teacher tokenizer and student events with SmolLM3's tokenizer
  on the same 100 validation traces. It retains the shared decisions realized under the corrected near-miss identity, builds each
  model's own query rows, and uses the same canonical decision-region buckets. Both sides rank every head by mean attention mass;
  ties are layer then head. No attribution file, ablation, patch, head-write target, or margin participates.
- `rank_attention.py pools` takes the first 40 heads per event kind and assigns normalized `1 / (j + 1)` weights in ranking order.
  The P1 pool also serves the locus window. `train_student.py --heads attn_mass` reads only this pool file, requires `--terms attn`
  and `--target-key nearmiss`, and rejects nonempty causal head-set or locus-set arguments. The target builder computes attention-only
  targets and checks every corrected row identity and layout against the stored decision records; stored target values are not reused.
- Cross-tokenizer event weighting uses `mistill.aattn`: teacher events are matched to SmolLM3's own events by their legacy identity
  and canonical near-miss character coverage. Weights are placed at the student's own corrected event rows and P1 window rows. A
  student position reached repeatedly receives the multiplier once, never a sum or product of repeated weights. The same-tokenizer
  path is tested for exact equality with the existing control. All weighted runs require `--target-key nearmiss`.
- The initial-loss comparison uses the full objective's CoT denominator, `CE + KL`, where SmolLM3's KL is ULD. The full-arm target is
  `lambda * (P1 + P2) / (CE + KL)`. A candidate's ratio is its `ev_extra / (CE + KL)`, with `ev_extra` the added weighted CE + ULD
  loss and the logged CE / KL kept unweighted. The six original candidates establish linearity to 1e-5 relative tolerance on the
  first optimizer step of eight seed-0 training notes. The approved amendment derives `w = 1 + target / ratio_at_w2`, then verifies that value in a new one-step
  smoke at each dose. Only training batches participate.
- Full MISTILL means the established `--terms attn,inter` reference, not the write term. Attention-only uses the same teacher targets
  and ranked student pools with `--terms attn`. All new training uses fp32 master weights with the established bf16 autocast recipe.
  The inference checkpoint remains bf16, matching the references. `precision.json` records master dtype, autocast, optimizer-state
  dtypes, saved dtype, and aggregate event-alignment coverage.
- The smoke comprises one-note teacher and student rankings, eight attention-only target notes, 18 one-step training cells (three
  mechanistic arms and six event multipliers at each dose), and one-note intervention checks for all four arms at lambda 0.01. Its
  attention rankings are structural smoke inputs and cannot be used for a full cell. The full rankings cover all 100 validation
  traces, and the full A-attn target set covers all 493 training notes.
- The proposed smoke rental is one `gpu_1x_h100_pcie` at the quoted $3.79/hour, with a six-hour hard termination cap: maximum
  $22.74. Setup and staging failures terminate immediately; a running smoke failure may be inspected until the same cap. Aggregate
  smoke JSON files are hash-verified before normal termination. No full cell, Stage B cohort, or task conclusion is authorized by the
  smoke. Full-launch GPU-hours and dollar cost will be reported from the measured smoke rather than the earlier rough range.

## 7. Preparation log

- 2026-12-26: Lambda CLI verified; no instances were running. Current single-H100 prices: PCIe $3.79/hour, SXM5 $4.89/hour. No
  instance was launched. AICR CPU allocation 2417847 checked configuration metadata only: the existing fp32 CoT seed 0 used 493
  notes, 124 steps, 5,560 seconds, fp32 master weights and a bf16 saved checkpoint. Seeds 1–2 remain a full-staging verification item.
- 2026-12-26: synthetic/local checks passed: 40 tests covering DT-018 and its existing loss/key/target dependencies, plus the 20
  DT-016/DT-017 result-index tests. Ruff and shell syntax checks passed. These are implementation checks, not GPU or result smokes.
- 2026-12-26, smoke attempt 1: the H100 PCIe environment passed, but AICR rsync was denied because the fresh instance lacked
  AICR's public key. No ranking, target, training, intervention, or task output ran. Instance f773509066c8429f830d9c7b3aaf988a
  was terminated after about 602 seconds (about $0.63 at the quoted hourly rate). The corrected launcher copies only AICR's
  `id_ed25519_lambda.pub` public key, whose fingerprint was verified as `SHA256:YoytJ7DMiNHJzDatF2vNfEnQLjjj+xlsTNLh/ZDG9jw`.
  Attempt 2 has a five-hour cap ($18.95), keeping the two-attempt total below the approved $22.74. The AICR staging tree verified
  493 target files and 6,252 input files before the failed transfer; its lock and 16 cluster-runtime tests passed.
- 2026-12-26, reference metadata: all three fp32 CoT checkpoints were found with 493 notes, two epochs, global batch 8, ULD,
  learning rate 1e-5, and no skipped examples. Seeds 0 and 1 took 5,560 and 5,556 seconds; seed 2 is in the earlier Box B pull
  tree. Existing fp32 MISTILL seed-0 cells took about 33,820–33,950 seconds. These are timing/configuration checks only.
- 2026-12-26, smoke attempt 2: AICR public-key authorization and staging succeeded; all 6,252 files passed SHA-256 verification.
  The smoke then failed before training. `tr006k` is already a 100-note validation manifest with no split labels, so `--split val`
  selected zero notes; the ranking now defaults to an empty split, refuses an empty selection or event kind, and the smoke passes
  `--split ""`. Independently, the new attention-only conditional skipped the model forward pass; the shared precompute path now
  always runs it, with a regression test that fails when the forward call is omitted. The empty rankings are excluded and will be
  moved aside before the retry. No target file, training cell, intervention, or task result completed.
  The failed launcher canceled its local watchdog on exit. A managed three-hour termination watchdog now guards the already staged
  instance while it is reused, avoiding another transfer and keeping total smoke rental below the original six-hour equivalent.
- 2026-12-26: the Stage A reader was added before any experiment result. It requires all 150 test notes per cell, checks donor
  patient disjointness internally, mirrors the raw M4 records, reuses DT-016's populations and intervals, and reproduces corpus
  micro-F1 from predictions without emitting note values or identifiers. Its synthetic donor, Holm, task, target-layout, forward-pass,
  and empty-ranking tests pass.
- 2026-12-26, resume-launcher correction: the first A3 resume invocation stopped before moving outputs or starting the smoke because
  it looked for the Python environment under `repo/envs`. The A4 launcher uses the verified absolute `~/mistill/envs/mistill` path.
  This invocation produced no experiment output and did not alter the staged inputs.
- 2026-12-27, A4 collector failure and A5 bounded recovery: the rankings, eight target files, two full-MISTILL training steps, and
  12 event-weight training steps completed. `cell.sh` then changed `ARM` to the internal `mech`/`vanilla` label before constructing
  the smoke run name. The four nominal attention-only/A-attn invocations therefore found the full-arm checkpoint already complete
  and returned before loading it; they were not independent cells. The collector stopped on the missing distinct run names, before
  writing the aggregate training result or starting any intervention. The launcher now freezes its public-arm run name before that
  internal mapping; a launcher-level regression test checks the three distinct names, terms, and A-attn target path. The A5 recovery
  verifies the two completed full runs' configuration metadata and renames them without retraining, runs only the four missing
  mechanistic cells, then runs the original aggregate check and four interventions. No task or experiment outcome has been read.
  The existing staged instance and its external termination watchdog remain in force; no new instance or full cell is authorized.
- 2026-12-27, A5 training completion and A6 collection: all four previously missing mechanistic cells completed. The collector
  then exposed the corresponding legacy `vanilla` names on the 12 event-weight checkpoints; their training had run separately at
  each candidate weight, but the collector expected the public `event_weight` arm label. A6 uses an idempotent, configuration-
  checked recovery for the two full and 12 event-weight directories. It repeats no completed training: the four A5 cells can only
  take the trainer's existing-checkpoint return. The collector and four one-note interventions then run under the new lock. A
  launcher test now covers the event-weight public name as well as all mechanistic names, and a recovery test covers both initial
  renaming and exact idempotent revalidation. No task result or intervention outcome has been read.
- 2026-12-27, A6 aggregate training result: **PASS for all 18 cells.** Every cell has one optimizer step on eight training notes,
  fp32 master weights and optimizer state, a bf16 inference checkpoint, corrected `nearmiss` keys, finite losses, and the expected
  arm-specific loss activity. Event-weight coverage and A-attn's absence of causal inputs pass. Peak memory is 57.342 GiB on this
  eight-note smoke. Full/attention-only/A-attn internal training seconds are 225.6/203.0/215.3 at λ 0.01 and 229.9/209.8/200.9 at
  λ 0.03; event-weight cells range from 109.2 to 119.2 seconds. These are first-step timings, not longest-note memory certification.
- 2026-12-27, event-calibration amendment approved by the author: both doses selected multiplier 8, the largest allowed
  candidate. The full-target initial ratios are 0.0348511 and 0.1045518 at λ 0.01 and 0.03; multiplier 8 gives 0.0137769 at both.
  Thus the original rule chooses 8 but does not match the full arm's initial loss scale. The author selected the training-only
  amendment deriving 18.707734 and 54.122507 from the same first-step ratios, followed by two one-step verification smokes, rather
  than preserving 8. No test result or fresh-patient outcome participates in that choice.
- 2026-12-27, launch safeguards implemented locally: A-attn ranking selection now follows the established HD-S protocol, selecting
  every manifest row with a trace rather than applying an additional answer-quality filter. `prepare_full.sh` requires both rankings
  to account for all 100 traces and all 493 A-attn targets. `preflight_longest.py` selects the longest eligible training note inside
  the protected environment, runs one A-attn step, and emits only aggregate memory, timing, token-count, and pass/fail metadata.
  All 49 DT-018/dependency tests pass locally and in AICR CPU job 2421030 using pytest installed in the isolated DT-018 scratch
  dependency directory; the shared Mistill environment was not modified. Full preparation and the longest-note preflight have not
  yet run.
- 2026-12-27, smoke completion: all four one-note intervention checks pass in addition to the 18 training checks. The local files
  `results/DT-018_TRAINING_SMOKE.json` and `results/DT-018_INTERVENTION_SMOKE.json` were SHA-256-verified against the box before
  termination. The instance was terminating at 00:35 EST and the external watchdog was stopped after termination was initiated.
  The two rental attempts span 602 and 7,434 seconds, an estimated $8.46 at the quoted hourly rate, below the approved $22.74 cap.

## 8. Smoke-verified Stage A cost gate for author decision

The projection covers **24 new training cells** (two doses × three seeds × four arms), their 24 task evaluations, 24 own-head
rankings, and 24 M4 intervention chains, plus the two attention-mass rankings and 493 A-attn targets. The three existing fp32 CoT
checkpoints and their verified references are reused. Stage B is not included and requires its own approval.

| Component | Projection (GPU-hours) | Basis |
|---|---:|---|
| 18 mechanistic training cells | 160.0 measured; 193.8 conservative upper | Six cells per arm; per-arm slowest smoke step × 124 for the measured projection, with 9.4 h/cell retained as the conservative mechanistic upper |
| 24 own-head rankings | 94.8–113.8 | Existing 100-trace ranking spans, 3.95–4.74 h per checkpoint |
| 24 M4 chains | 33.1–66.0 | Existing 150-note chains, 1.38–2.75 h per checkpoint |
| 24 task evaluations | 12.0–36.0 | 0.5–1.5 h per checkpoint |
| A-attn rankings and 493 targets | 3.5–6.0 | Eight-note target smoke scaled to the full target set, with ranking/setup allowance |
| **Total before contingency** | **303.4 measured lower; 415.6 conservative upper** | Lower uses measured training; upper combines conservative component timings |
| **Total with 15% contingency** | **348.9–477.9** | Includes the optional two multiplier-verification steps and ordinary resume overhead |

The requested hard compute cap is **480 GPU-hours**. Four effective GPUs give an estimated 3.6–5.0 days of occupied compute before
queueing and staging. At the quoted $3.79/H100-hour, an all-Lambda cap is $1,819.20. A two-AICR/two-H100 layout caps the Lambda share
at 250 GPU-hours and $947.50, with the remaining work on AICR; reaching that cap leaves any unfinished work to AICR. AICR-only has no
rental charge but a queue-dependent wall time. At the 00:30 EST capacity check, AICR had two unallocated batch GPUs, no unallocated
development GPUs, and approximately 1,034/521 pending batch/development jobs. The author approved the mixed AICR/two-H100 layout
and exact training-loss calibration on 2026-12-27. Lambda is capped at 250 GPU-hours / $947.50 and AICR completes any remainder.
