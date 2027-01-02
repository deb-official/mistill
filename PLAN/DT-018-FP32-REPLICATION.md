# DT-018: focused fp32 SmolLM3 replication

Status: **All three Stage A launch gates passed, 2026-12-28. Calibration verified multipliers 18.600793 at λ 0.01 and 53.804996
at λ 0.03; both rankings cover 100 validation traces, exactly 493 A-attn targets exist, and longest-note preflight passed. All three
fp32 CoT references also pass configuration/coverage checks. The 24 full cells remain blocked until the separate Stage A lock hashes
this plan, the complete execution code set, and the verified calibration/preparation outputs.** All 18 training-step checks and all four
one-note intervention checks pass. The author approved AICR plus two H100s under the 480-GPU-hour total cap, with at most 250 Lambda
GPU-hours / USD (withheld), and exact training-only event-loss calibration. The 24 cells start only after those three gates pass under their
locks. Fresh-patient Stage B still requires a separate approval.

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
fixed-candidate smoke established that the ratio is linear in `w - 1` and that candidate 8 still under-matches full MISTILL. After
the original derived values failed cross-worker verification, the author approved the same-worker protocol completed on 2026-12-28:
two full-arm references and two w=2 event references on one H100, followed by two verification cells. The final training-only values
are **18.600793** at λ 0.01 and **53.804996** at λ 0.03, verified at the unchanged 1e-5 relative/1e-8 absolute tolerance and frozen
for all three seeds. No recovery, test score, or fresh-patient outcome participates.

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
  first optimizer step of eight seed-0 training notes. The final same-worker protocol derives `w = 1 + target / ratio_at_w2` from
  full-arm and w=2 references on one H100, then verifies the derived value in a new one-step smoke at each dose on that worker. Only
  training batches participate.
- Full MISTILL means the established `--terms attn,inter` reference, not the write term. Attention-only uses the same teacher targets
  and ranked student pools with `--terms attn`. All new training uses fp32 master weights with the established bf16 autocast recipe.
  The inference checkpoint remains bf16, matching the references. `precision.json` records master dtype, autocast, optimizer-state
  dtypes, saved dtype, and aggregate event-alignment coverage.
- The smoke comprises one-note teacher and student rankings, eight attention-only target notes, 18 one-step training cells (three
  mechanistic arms and six event multipliers at each dose), and one-note intervention checks for all four arms at lambda 0.01. Its
  attention rankings are structural smoke inputs and cannot be used for a full cell. The full rankings cover all 100 validation
  traces, and the full A-attn target set covers all 493 training notes.
- The proposed smoke rental is one `gpu_1x_h100_pcie` at the quoted USD (withheld)/hour, with a six-hour hard termination cap: maximum
  USD (withheld). Setup and staging failures terminate immediately; a running smoke failure may be inspected until the same cap. Aggregate
  smoke JSON files are hash-verified before normal termination. No full cell, Stage B cohort, or task conclusion is authorized by the
  smoke. Full-launch GPU-hours and dollar cost will be reported from the measured smoke rather than the earlier rough range.

## 7. Preparation log

- 2026-12-26: Lambda CLI verified; no instances were running. Current single-H100 prices: PCIe USD (withheld)/hour, SXM5 USD (withheld)/hour. No
  instance was launched. AICR CPU allocation 2417847 checked configuration metadata only: the existing fp32 CoT seed 0 used 493
  notes, 124 steps, 5,560 seconds, fp32 master weights and a bf16 saved checkpoint. Seeds 1–2 remain a full-staging verification item.
- 2026-12-26: synthetic/local checks passed: 40 tests covering DT-018 and its existing loss/key/target dependencies, plus the 20
  DT-016/DT-017 result-index tests. Ruff and shell syntax checks passed. These are implementation checks, not GPU or result smokes.
- 2026-12-26, smoke attempt 1: the H100 PCIe environment passed, but AICR rsync was denied because the fresh instance lacked
  AICR's public key. No ranking, target, training, intervention, or task output ran. Instance f773509066c8429f830d9c7b3aaf988a
  was terminated after about 602 seconds (about USD (withheld) at the quoted hourly rate). The corrected launcher copies only AICR's
  `id_ed25519_lambda.pub` public key, whose fingerprint was verified as `SHA256:YoytJ7DMiNHJzDatF2vNfEnQLjjj+xlsTNLh/ZDG9jw`.
  Attempt 2 has a five-hour cap (USD (withheld)), keeping the two-attempt total below the approved USD (withheld). The AICR staging tree verified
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
  The two rental attempts span 602 and 7,434 seconds, an estimated USD (withheld) at the quoted hourly rate, below the approved USD (withheld) cap.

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
queueing and staging. At the quoted USD (withheld)/H100-hour, an all-Lambda cap is USD (withheld). A two-AICR/two-H100 layout caps the Lambda share
at 250 GPU-hours and USD (withheld), with the remaining work on AICR; reaching that cap leaves any unfinished work to AICR. AICR-only has no
rental charge but a queue-dependent wall time. At the 00:30 EST capacity check, AICR had two unallocated batch GPUs, no unallocated
development GPUs, and approximately 1,034/521 pending batch/development jobs. The author approved the mixed AICR/two-H100 layout
and exact training-loss calibration on 2026-12-27. Lambda is capped at 250 GPU-hours / USD (withheld) and AICR completes any remainder.

## 9. Calibration A1 result

- 2026-12-27, AICR job 2444748: both locked one-step event-weight cells completed on one `rtx_pro_6000`, using the exact approved
  multipliers 18.707734 and 54.122507. The job ran for 3 minutes 3 seconds. Every optimizer, precision, checkpoint, target-key,
  finite-loss, event-activity, and alignment check passed at both doses. The locked initial-ratio check failed at both doses, so the
  aggregate result is `PASS: false` and the calibration gate remains closed.
- At λ 0.01, the verified ratio was 0.03501205716259472 against target 0.0348510641716774; at λ 0.03 it was
  0.10503486310253413 against 0.10455182698582298. The relative discrepancies are +0.461946% and +0.462006%, above the locked
  1e-5 relative tolerance. The two runs imply essentially the same event-loss slope, 0.0019772184 and 0.0019772196, respectively;
  this is +0.462% above the original H100 smoke slope. Their shared unweighted CE/KL were 0.6747340708971024/0.25061979331076145,
  compared with 0.6749664321541786/0.2505117431282997 in the original H100 aggregate. This is consistent with a cross-hardware
  numerical shift; no existing AICR full-arm smoke reference is available to confirm that explanation without another cell.
- The aggregate `results/DT-018_EVENT_CALIBRATION_A1_AICR.json` was pulled without protected content and SHA-256-verified as
  `17baa562f62ef6a6baa1ac9912c9cde2e37eac29cb2e62a903b6fec77b7c1785`. The multipliers remain `pending_verification`; neither the
  tolerance nor the approved multiplier values was changed. No preparation lock, preparation output, longest-note preflight, Stage A
  lock, full Stage A cell, or Stage B work was launched. A1 used the originally approved two verification cells.
- 2026-12-27, calibration A2 authorization: the author approved exactly two additional one-step event-weight verification cells on
  one `gpu_1x_h100_pcie`, retaining multipliers 18.707734 and 54.122507 and the locked 1e-5 relative/1e-8 absolute tolerances. The
  repeat has a one-hour hard termination cap (USD (withheld) maximum at the quoted rate), retrieves only the aggregate verification JSON,
  and authorizes no other training, preparation, intervention, evaluation, or Stage B work.
- 2026-12-28, calibration A2 staging attempt: the H100 environment and AICR public-key authorization succeeded, but the AICR client
  connection dropped during protected-input staging. No calibration command, training cell, or verification aggregate ran or was
  written. The launcher terminated the instance after 1,022 seconds (0.284 GPU-hour, estimated USD (withheld)); AICR staging job 2445313 was
  explicitly cancelled after the disconnect. Calibration A3 is an infrastructure retry of the same authorized two cells with SSH
  keepalives and a fresh one-hour termination cap. It does not authorize additional completed cells or change any experimental gate.
- 2026-12-28, AICR CPU job 2445128: all 51 tests covering the locked DT-018/dependency code set and the calibration launcher passed
  in 23.61 seconds.
- 2026-12-28, calibration A3 H100 result: all 6,252 staged files passed SHA-256 verification, then exactly two one-step event-weight
  cells completed on the approved `gpu_1x_h100_pcie`. Both doses passed every optimizer, precision, checkpoint, target-key,
  finite-loss, event-activity, exact-multiplier, and alignment check, but failed the locked initial-ratio check. At λ 0.01 the
  verified ratio was 0.035064198410590976 against target 0.0348510641716774 (+0.611557%); at λ 0.03 it was
  0.10519127087822487 against 0.10455182698582298 (+0.611605%). The implied event-loss slopes were 0.0019801629 and
  0.0019801639. Peak memory was 57.341638 GiB and the two cells took 120.54/118.71 seconds. The aggregate is `PASS: false`.
- The H100 aggregate `results/DT-018_EVENT_CALIBRATION_A3_H100.json` was hash-verified as
  `7720f88fc8f2d92d821715a47ff575916165d592d386a08b669d995a89a9b349`. The attempt took 2,333 seconds (0.648 GPU-hour,
  estimated USD (withheld)); A2/A3 together used 0.932 Lambda GPU-hour and an estimated USD (withheld). The instance was sent termination. The
  multipliers remain `pending_verification`, and no tolerance or multiplier was changed. No preparation lock/output, longest-note
  preflight, Stage A lock/cell, or Stage B work was launched. Further calibration requires a new author decision.
- 2026-12-28, calibration A4 authorization: the author approved a node-pinned AICR recalibration after A1 and A3 both failed only
  the initial-ratio check with internally consistent event slopes. In one job on the original A1 node `a0001`, run two full-arm
  one-step reference cells at λ 0.01/0.03, derive each new multiplier as `1 + same_node_full_target / A1_event_slope`, then run two
  one-step event-weight cells at the derived values. These are four calibration cells, not full Stage A cells. The A1 slopes come only
  from the hash-verified aggregate ratios and exact multipliers; every structural source check except the previously failed cross-node
  target comparison must pass. Both new full-arm references must pass every existing structural check. The 1e-5 relative/1e-8 absolute
  verification tolerance is unchanged. New multipliers remain `pending_verification` until the final two cells pass and then freeze
  for Stage A. All prior aggregates remain immutable. No preparation, Stage A lock/cell, or Stage B work is authorized by A4.
- 2026-12-28, calibration A4 cancellation and A5 Lambda authorization: AICR job 2447191 remained pending on `a0001` with zero
  elapsed GPU time and was cancelled before allocation; neither A4 output exists. To avoid an indefinite queue, the author approved
  moving recalibration to Lambda. A fresh worker cannot use A1's AICR slope or A3's terminated-worker slope for the same-worker gate,
  so A5 runs six one-step cells on one `gpu_1x_h100_pcie`: two full-arm references, two event-weight w=2 slope references, then two
  event-weight verification cells at newly derived values. Each multiplier is `1 + same_worker_full_target / same_worker_ratio_at_w2`.
  The original 1e-5 relative/1e-8 absolute verification tolerance is unchanged, and every full/reference structural check must pass.
  The launcher retains a one-hour hard termination cap (USD (withheld) maximum), and A5 authorizes no preparation, full Stage A cell, or Stage B
  work.
- 2026-12-28, calibration A6 lock-only correction: prelaunch verification found that A5's locked A3 lineage aggregate was not in the
  Lambda launcher's aggregate staging list. No A5 instance or cell started. A6 adds that approved aggregate to staging and relocks the
  unchanged six-cell A5 protocol; no multiplier, tolerance, code path, or authorization changes.
- 2026-12-28, calibration A6 staging failure and A7 retry: the fresh H100's local SSH setup succeeded, but AICR refused the recycled
  Lambda IP because its stored host key differed from the new instance's ED25519 key. All three transfers of the first input path failed
  before any calibration command or cell; no result exists. The launcher terminated the instance after 329 seconds (0.0914 GPU-hour,
  estimated USD (withheld)). A7 is an infrastructure retry of the same six cells: the launcher copies the current instance's public ED25519 host
  key, already accepted by the successful local SSH connection, into a per-attempt AICR known-hosts file. Protected-input staging uses
  that file with `StrictHostKeyChecking=yes`; host-key checking is never disabled. No experimental gate or cell authorization changes.
- 2026-12-28, A7 same-worker calibration **PASS**: all 6,252 staged inputs passed SHA-256 verification and all six one-step cells
  completed on one H100. Both full-arm references and both w=2 event references passed every structural check. The derived multipliers
  are 18.600793 at λ 0.01 and 53.804996 at λ 0.03. Final verified/target ratios are 0.034852454807748456/0.03485217584817131 and
  0.10456253705032519/0.10456171136217995; both pass the unchanged 1e-5 relative/1e-8 absolute tolerance. Every final precision,
  checkpoint, target-key, finite-loss, event-activity, exact-multiplier, and alignment check passes. Final-cell peak memory was
  57.341638 GiB. The values are frozen for all Stage A seeds.
- The derived pre-verification record is `results/DT-018_EVENT_MULTIPLIERS_A5.json`, SHA-256
  `c567f32e76d43580eb1f0ffddcac3b60e033c46aef2795bd16acba7102325414`; its `pending_verification` status is preserved because the
  passing verification hashes that exact byte sequence. The passing aggregate is `results/DT-018_EVENT_CALIBRATION_A5_VERIFIED.json`,
  SHA-256 `edafe3f2c0b6e7067dd33820949d7f384c916125eb07216fa81ebbf2db092adb`. Both hashes match the launcher record. A7 took 2,864
  seconds (0.796 GPU-hour, estimated USD (withheld)); Lambda calibration attempts A2/A3/A6/A7 total 1.819 GPU-hours and an estimated USD (withheld),
  within the approved caps. Instance termination was initiated after verified retrieval. AICR CPU job 2462943 passed all 56 tests.

## 10. Full preparation and Stage A launch gate

- 2026-12-28, AICR job 2463736 completed in 2:36:07 with exit code 0:0. The SSH waiter disconnected while the job continued; direct
  scheduler verification confirmed completion and no duplicate job was submitted. `PREPARE_FULL.json` reports `PASS: true`, 100/100
  student and teacher validation traces, 493 A-attn targets matching 493 reference targets, and 9,267.53 preparation seconds. Student
  and teacher pool SHA-256 values are `334ac31c1a4957fd78bffe0b6324f144bf1a2aed1702f4ddbb661f1ed5a2d6d6` and
  `a4fd36d53f85fc677568b90f2b66bb16e80f44c31bc1d2fbd2873c90d91bf0b9`.
- `LONGEST_PREFLIGHT.json` reports `PASS: true` after screening all 493 training notes internally. The selected note had 42,573 tokens;
  one A-attn optimizer step took 68.70 seconds and peaked at 57.297562 GiB. Its one-note, one-step, corrected-target, patch-free
  A-attn, finite-loss, and fp32-master checks all pass. No example identifier or per-note value was emitted.
- The pulled aggregate `results/DT-018_PREPARE_FULL.json` is SHA-256
  `4dcc95c3f74e44e7dc48cce185dedbb316c84ed3967f9e9238f55db713e82c55`; `results/DT-018_LONGEST_PREFLIGHT.json` is SHA-256
  `e2a41007d4e4169a27b0aac9983daffbaa1a486fe223708fdb77321a30a0aed9`. Both match AICR.
- All three reused fp32 CoT references passed `setup_full_aicr.sh`: each has 493 training notes, 150 task-evaluation notes, 150
  intervention notes, 100 ranking notes, and fp32 master training configuration. These are existing references, not new Stage A cells.
- `PLAN/locks/DT-018-STAGE-A-A1.lock.json` uses this plan revision and locks the verified calibration and derived multipliers, both
  preparation aggregates, rankings/pools and protected manifests by hash, and the training, evaluation, ranking, intervention-chain,
  reference-setup, aggregate-reader, and test code. The 24 full cells may start only under that separate lock and the approved compute
  caps. Stage B remains unauthorized.

## 11. Stage A exploratory result (post-lock aggregate)

- 2027-01-01: all **24/24 cells** passed training, configuration, relative-link, 150-note test-evaluation, 100-ranking-trace,
  150-note M4, and both-readout checks. All 27 unique donor-audit records (24 new cells plus the three shared CoT-KD
  references) have 150 notes, 150 distinct patient-disjoint donors, and passing patient-disjointness checks. No active or
  pending Stage A jobs remain.
- The documented `scripts/dt018/read_stage_a.py` run passed the A1 lock check. Its SSH waiter disconnected, but AICR state
  showed that the reader had completed and written valid JSON; no second reader was launched. The only retrieved file is
  `results/DT-018_STAGE_A.json`, 1,664,943 bytes, SHA-256
  `cd01ee40e8f1d2fb46ff744273c7c45e6132c192839a77d7e28e4cad2e5868a0`. Its locked provenance hashes are reader
  `a64fbbab302b6b5f90522f6065b36f177d106f5a4cfdfa1ea6e4429e5aad2584`, audit reader
  `af4c69d4441c2b3283120c91eb90a8ca4bb06ec13dd8306e526d55c1962bef67`, pre-result plan
  `595c1eb6d4a5fa09915f71ceca2624d7699db6f0343a9d4a7bd6cbee47bec4ce`, and protected manifest
  `fe34f0dde2ef6f1486dafe7e6d6eef619104a20e6ee103e1621bdce7519c1945`. This section is a post-result revision; the A1
  lock file and the pre-result plan hash remain unchanged.
- **Status is exploratory.** Both doses meet every locked Stage B eligibility condition. The primary full-minus-A-attn
  contrasts are positive after Holm correction, full-minus-CoT-KD gains exceed +0.10, and the full-minus-CoT-KD corpus
  micro-F1 point differences are above -0.02. The larger full-minus-A-attn gain selects **λ=0.01** under the locked
  tie-break. This is selection only: fresh-patient Stage B has not run and still requires separate explicit approval.

| λ | full − CoT-KD, common P2C k=40 [note CI] | full − A-attn [note CI] | raw p | Holm p | full − CoT-KD corpus Δ micro-F1 | Eligible |
|---|---|---|---|---|---|---|
| 0.01 | +0.186197 [+0.167068, +0.205553] | +0.142644 [+0.123956, +0.161349] | 0.00019998 | 0.00039996 | +0.013936 | yes |
| 0.03 | +0.167707 [+0.146605, +0.189397] | +0.126184 [+0.107281, +0.145573] | 0.00019998 | 0.00039996 | +0.000099 | yes |

- Secondary full-minus-attention-only contrasts are +0.002345 [-0.002676, +0.007607] and +0.000161
  [-0.008726, +0.008986]: no difference is detected at either dose. Full-minus-event-weighted contrasts are +0.181439
  [+0.162711, +0.199611] and +0.159632 [+0.137323, +0.183066]. Attention-only-minus-CoT-KD gains are +0.184514 and
  +0.170297; A-attn-minus-CoT-KD gains are +0.047723 and +0.048289. Event-weighted-minus-CoT-KD normalized contrasts are
  +0.003202 and +0.009162, but their raw-margin contrasts are negative (-0.087767 and -0.195926). At λ=0.03 the
  event-weighted control's corpus task difference from CoT-KD is -0.024532 [−0.038031, −0.010421], so it does not meet the
  -0.02 task point. These outcomes are reported without changing the locked selection rule.
- The aggregate contains all seven contrasts at both doses, k=40 and k=8, raw-nats and ratio-of-sums reads, unique-query and
  mention strata, task and valid-answer rates, note-bootstrap, seed-level, and seed-by-shared-note intervals, 10,000 fixed-seed
  resampling draws, and the locked Holm/Stage B decision. It contains no note identifiers or per-note values.
- Both DT-018 Lambda workers were terminated after verified synchronization and are absent from the provider listing. The final
  conservative Lambda estimate is **147.588110 GPU-hours / USD (withheld)**, including the prior calibration, below the 250-GPU-hour
  and USD (withheld) caps. Independent audit over all 74 DT-018 AICR job IDs in this plan and the runtime ledger finds 52 GPU jobs,
  with 51 completed and one failed, totaling **113.496944 AICR GPU-hours** (408,589 seconds). The earlier final event's
  24.003889-GPU-hour adjustment is not present in the available scheduler history; the appended `stage_a_audit_reconciled`
  event supersedes it. Combined with Lambda and calibration, this is **261.085054 total GPU-hours**, below the 480-hour cap.
  The remaining aggregation was on AICR; no Stage B work was launched.
- Final AICR DT-018/dependency verification: **63 passed in 29.85 seconds**, with Python syntax warnings treated as errors.
- Manuscript integration uses generated `sections/generated/numbers_dt018.tex`, `tab_dt018_stage_a.tex`,
  `tab_dt018_diagnostics.tex`, and `tab_dt018_task_safety.tex`, main-text
  Section 5.3, Appendix `app:dt018`, and reproduction entry `R-D70`; `RESULTS_INDEX.md` includes the same aggregate.
  `main_icml_final.pdf` is 117 pages, 1,075,488 bytes, SHA-256
  `80ab16ab306ed54765e0c92335945f37808a3bbddcdcdaca262444a7ba7d5f99`. The normal `main_icml.pdf` build also passes.
  Both ICML builds pass the project's undefined-reference/citation checks; active-source placeholder checks pass, and the
  main-section pagination is unchanged from the previous final PDF. The three-page increase relative to the pre-DT-018 114-page PDF is the DT-018 appendix material.
  The generic `check_todos.sh` still reports 12 pre-existing ICLR/wiki entries; none are added by or active in this ICML
  result. The pre-existing empty `\resid{}` hyperref warning in `sections/appendix_dist.tex` is outside this change.

## 12. Stage B fresh-patient launch contract (pre-launch revision, 2027-01-02)

Fresh-patient Stage B is authorized at **λ=0.01 only**. Stage A's 24 cells, calibration, preparation, longest-note
preflight, aggregate, selection, and A1 lock remain frozen and are not rerun. Stage B uses no retraining, new dose or
model selection, new own-head ranking, or new A-attn target construction.

### 12.1 Cohort and quality screen

The corpus builder selects **180 deterministic candidates** from the original eligible pool, using seed 0, the same
800–2,500-word and 5–25-code inclusion rules, four label-count strata, greedy ICD-block diversity, and one note per
patient. It excludes the patients of the **493 actual training examples**, reconstructed with
`train_student.load_corpus`, all 100 validation traces, and all 150 current test notes. Exclusion is by patient, with
note identity also guarded. The raw-row and eligible-pool screen denominators and every exclusion count are recorded in
the approved cohort aggregate; no protected identifier enters that aggregate.

RT-003 builds the same `linear+dense`, K=1000, top-200-category-completed shortlist prompts on AICR CPU. The existing
pinned `simple_icd_10_cm` 1.5.0 wheel (SHA-256 `6d461d71dc26aedc530ae65f02cfb578a154e49507c32e8241e75f701d4b7e42`)
is installed without dependencies or network access into the Stage-B-only `stage_b_deps` directory. Before teacher
generation, the launch lock covers the 180-row candidate manifest, prompt/input hashes, retriever and generation
configuration, all 15 selected checkpoints (four λ=0.01 arms plus CoT-KD at each of three seeds), all 15 frozen
validation-derived own-head ranking files, A-attn's ranking/pool rule and pool hashes, multiplier **18.600793**, and the
Stage A readout configuration. The exact Stage A aggregate SHA-256 and selected dose are checked.

Teacher generation uses Qwen3-14B thinking, YaRN ×4, temperature 0.6, top-p 0.95, top-k 20, seed 0, and a 16,384-token
cap, matching TR-008. Every candidate receives a teacher trace before selection. The final cohort is the **first 150
candidates in locked manifest order** whose records pass the existing `answer_valid && think_closed && !degenerate`
check. This is trace-quality screening, never replacement by recovery, task score, prediction, or any other student
outcome. If fewer than 150 pass, Stage B stops and reports the screen counts without adding patients after seeing an
outcome. Student evaluations and interventions read only the resulting 150-row final manifest. Patient disjointness is
rechecked against all three prior partitions and donors are checked internally by the aggregate reader.

### 12.2 Frozen execution and analysis

The 15 evaluation/intervention cells are `full`, `aattn`, `attn_only`, `event_weight`, and `cot` × seeds 0, 1, 2. New
teacher traces are shared by every cell; every student receives a new test generation. Evaluations use SmolLM3-3B,
YaRN ×1, token events, the TR-008 decoding configuration, and the frozen checkpoints. M4 uses the existing
`knockin_bins.py --no-attr --bins 8,40` path and each checkpoint's frozen `head_sets_contrast.json`; **no HDS/attribute
job is submitted**. Outputs are isolated under `DT-018B/eval`, `DT-018B/M6-*`, and `TR-018B`, so no Stage A result or
manifest is overwritten. Evaluations and interventions remain on AICR.

The Stage B aggregate reuses DT-016's `pair_read`, `clustered`, `reading`, and raw-record mirror and DT-018's metric,
task, and note-bootstrap helpers. It contains the same seven contrasts at λ=0.01, k=40 and k=8, raw-nats and
ratio-of-sums diagnostics, unique-query and mention strata, 10,000 draws with seed 0, and all three uncertainty
reports. The primary is full MISTILL minus A-attn at top-40 P2C own-heads common-event normalized recovery, with the
two-sided note-cluster bootstrap p-value (the single Stage B dose needs no Holm family adjustment). Corpus micro-F1
non-inferiority requires the full-minus-CoT-KD seed-averaged lower interval bound to be strictly above −0.02.
Valid-answer rate is reported as a safety endpoint. Null, negative, reversed, and task-failing results are all
reported, with Stage B labelled confirmatory and Stage A retained as exploratory.

### 12.3 Bounded AICR-only compute plan and launch gates

The Stage A reconciled baseline is 261.085054 combined GPU-hours, including 147.588110 Lambda GPU-hours and USD
(withheld). The existing ceilings are 480 combined GPU-hours, 250 Lambda GPU-hours, and USD (withheld), leaving
218.914946 combined GPU-hours, 102.411890 Lambda GPU-hours, and the corresponding remaining cost capacity. Stage B
requests **no Lambda instance** and therefore adds no planned Lambda hours or cost.

| Component | Planned jobs and hard per-job limits | Allocation sum (GPU-hours) |
|---|---|---:|
| Teacher smoke + full teacher run | one 1-hour smoke and one 8-hour resumable run, 180 candidates | 9 |
| Evaluation + M4 smoke | one λ=0.01 full/seed-0 cell, one note per stage, 2-hour limit | 2 |
| Full evaluation + M4 cells | 15 cells × 6 hours, at most two active GPUs | 90 |
| Cohort/shortlist construction, finalization, tests, aggregation | AICR CPU | 0 |
| **Allocation sum before contingency** |  | **101** |
| **Planning bound with 15% resume contingency** |  | **116.15** |

The historical basis is approximately 2–3 minutes per teacher trace, Stage A's 0.95–1.18-hour evaluations, and Stage
A's approximately 3.2-hour combined HDS/M4 chains as a conservative bound for M4 alone. The 116.15-hour bound is
377.235054 combined GPU-hours including Stage A, below the 480-hour ceiling. Before the first GPU submission, live
AICR accounting and `lambda-cloud ls` are checked again. New submissions stop if actual Stage B usage plus the hard
allocation of queued/running work would cross the then-current remaining capacity; revised numerical ceilings are
required before relying on any larger authorization.

The launch gates are: local syntax/public-release checks and AICR implementation tests; shell syntax checks; protected
cohort and prompt hash verification; full frozen-checkpoint/ranking inventory verification; a separate original Stage B lock created with
`scripts/dt007/lock.py` and verified on AICR before any GPU job; a sanitized public lock derivative without protected
paths or content; and successful one-note teacher and evaluation/M4 smokes before the corresponding full submissions.
`results/DT-018_STAGE_B_RUNTIME.json` records job IDs, limits, usage, synchronization, monitors, and termination from
launch onward. Only approved aggregates and hashes may be retrieved locally, using incoming-directory rsync,
suppressed SHA-256 verification, and atomic publication.
