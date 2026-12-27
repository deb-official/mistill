# DT-016: M4 ranking, gate, raw-margin, and event-composition validation

Status: **Stages A and B1 complete, 2026-12-25 (A2 job 2372514; B1 cells and read job 2382325, Amendment 4).** The canceled first job and A1's invalid Smol rejection-label cells are excluded. A2 is the only paper-facing Stage-A read; invalid array 2374113 and the original smoke directories are quarantined and excluded. Stage-B1 outputs use the corrected test split and checkpoint roots, with all 12 new cells at 150/150 notes and the test-split smoke exact at 520 shared records. Sanitized Stage-A aggregates are in `results/DT-016_M4_AUDIT.json`, and fixed-ranking results in `results/DT-016_CROSS_B1.json`; generated summaries, tables, and macros accompany them. All four headline Stage-A contrasts keep their sign on common events, raw nats, and ratio of sums. B1 is positive under every fixed ranking and every seed, but only the MISTILL ranking exceeds +0.10: base +0.063 [+0.041, +0.084], CoT +0.060 [+0.037, +0.082], MISTILL +0.120 [+0.095, +0.146]. The large re-ranked effect is therefore partly head-selection dependent, with a smaller genuine fixed-ranking effect. Qwen fp32 retains its seed-level uncertainty, the Smol bf16 k = 8 gate verdict changes, and Qwen fp32 k = 8 reverses, all reported in the generated summary. Stage B2 has not run and requires separate approval.

This plan was binding before the new analyses below. Existing published results are reference inputs, not grounds for changing
these rules. Any procedural change after a first output is a dated amendment here.

Privacy: readers consume stored event identities and scalar margins inside AICR. Only aggregate counts and statistics leave the
cluster. No note, trace, generation, patient identifier, or audit-sheet text is read into the session or written to a result file.

## 1. Contrasts and common conventions

The four headline matched-precision contrasts, seed i against seed i for i = 0, 1, 2:

| Student | MISTILL arm (A) | CoT-KD arm (B) |
|---|---|---|
| SmolLM3-3B | `mech` (bf16, λ 0.1) | `vanilla_bf16` (bf16) |
| SmolLM3-3B | `mech_fp32_l0.001` (fp32, λ 0.001) | `vanilla` (fp32) |
| Qwen3-4B | `mech` (bf16, λ 0.1) | `vanilla_bf16` (bf16) |
| Qwen3-4B | `mech_fp32_l0.01` (fp32, λ 0.01) | `vanilla` (fp32) |

Cells are the stored `M6-<student>__<arm>__s<i>` directories. The event kind is P2C; k = 40 is primary and k = 8 secondary.
An event is usable when `all - corr > 1` nat. Normalized recovery is `(ki_global - corr) / (all - corr)`. Event alignment is by
index only after the two cells' parsed event identities agree on kind, code, sibling, mention index, character index, q, target id,
competitor ids, and near-miss positions.
A mismatch excludes that note-pair and increments a reported count. Every contrast is A − B, paired by note and seed.

Intervals use `numpy.random.default_rng(0)` and 10,000 draws: the note-clustered note bootstrap already used for M4, the t interval
over the three seed-pair means, and the two-level seed-then-note resampling interval. Two seeds are the minimum for the latter two;
one seed has neither. No interval is substituted after seeing which is favorable.

## 2. Stage A: zero-GPU audit of stored cells

Reader: `scripts/dt016/m4_audit.py`. It writes its own SHA-256 lock, the plan hash, the base commit, and run configuration before
computing results. Output: `artifacts/DT-016/M4_AUDIT.json`. It never overwrites a completed result.

### 2.1 Gate composition and raw margins (all four contrasts)

For every seed pair and k, report aligned events, events with the required knock-in value, usable in A only, B only, both, and
neither; notes excluded for identity mismatch; and per-note denominators (mean, median, p10, p90, minimum, maximum).

On events usable in **both** arms, compute per note and then contrast A − B:

1. mean normalized recovery (the common-event read);
2. mean raw knock-in gain `ki_global - corr` in nats;
3. ratio of sums `Σ(ki_global - corr) / Σ(all - corr)`;
4. mean levels of clean, corrupted, all-heads, top-k, and range margins in nats;
5. donor-negative, knock-in-positive, and all-heads-positive shares, plus the transition share `corr <= 0` to `ki_global > 0`.

The ratio-of-sums statistic is computed before taking A − B, not as a ratio of the two arms' contrast means. Empty-note statistics
are omitted and their counts reported. The stored per-arm-gate result is reproduced as a reference and checked against
`m4_paired.per_note` within 1e-12; it is not silently replaced by the common-event result.

**Reading:** gate-robust requires the stored and common-event normalized contrasts to have the same sign and the same zero-exclusion
verdict under the note-clustered interval. Raw-supported requires the common-event normalized, raw-nats, and ratio-of-sums contrasts
to have the same sign. A sign reversal or a changed zero-exclusion verdict is reported as such; no alternative gate is tried.

### 2.2 Event composition (k = 40)

On the same common events, report:

- **unique-query weighting:** within a note and q, each common event receives weight 1 / (number of common P2C events at that q),
  so a decision token with several near-miss contrasts counts once; normalized means, raw means, and ratio of sums use these weights;
- **first versus repeat:** strata `mention_index == 0` and `mention_index > 0`;
- **labeled rejection sample:** when the existing W3.1 audit key and labels are supplied, Qwen cells are additionally stratified into
  `rejected alternative` versus all other labels. This is explicitly a labeled-sample analysis, not a population estimate. No new
  labels are generated and no audit text is read by this reader.

Every stratum reports its event and note denominators. Small or empty strata remain empty; they are not pooled to obtain a desired
verdict. These are secondary diagnostics and do not redefine the headline endpoint.

## 3. Stage B: fixed-ranking by checkpoint crossing

Stage B starts only after the Stage A output is checked for completeness and the GPU estimate is reported to the author. B1 is the
primary SmolLM3 bf16 contrast. B2 (the other three contrasts) is secondary and runs only after B1 is complete.

For each seed pair, freeze three P2C rankings:

- **base:** `HD-S-<student>/head_sets_contrast.json` (the untrained student's ranking);
- **CoT:** `HD-S-<student>__<CoT arm>__s<i>/head_sets_contrast.json`;
- **MISTILL:** `HD-S-<student>__<MISTILL arm>__s<i>/head_sets_contrast.json`.

Measure each ranking on both checkpoints (MISTILL seed i and CoT-KD seed i), on the same 150 test notes, events, donors, and k.
The two diagonal own-ranking cells may be reused only after their code, model, event, donor, and measurement configurations are
verified equivalent. The four off-diagonal/base cells per seed are new. No ranking is selected by its test result.

To reduce redundant computation, new cells may restrict `knockin_bins.py` to global-set knock-in at k = 40 (clean, corr, all, and
ki_global records only), with necessity, random, bottom, local, and exact-attribution passes disabled. Default behavior of the shared
script must remain byte-for-byte compatible in configuration and output. This optimization requires synthetic tests and a one-note
smoke whose shared records match the corresponding full measurement within 1e-5 nat before a multi-note launch.

Primary fixed-ranking endpoint: the B1 base-ranking A − B normalized common-event recovery at k = 40, note-clustered over three
seed pairs. Call it **positive** if its note interval excludes zero and every seed-pair mean is positive; call it **large** if its
mean is at least the existing +0.10 meaningfulness bar. Then report the same endpoint under the CoT and MISTILL fixed rankings,
their raw-nats and ratio-of-sums contrasts, ranking-source ranges, and overlaps among the three top-40 sets. The re-ranked diagonal
is a reference row, not a candidate for choosing a preferred analysis.

**Reading:** the B1 gain is ranking-robust if it is positive under all three fixed rankings with no seed-pair sign reversal. If the
base-ranking result fails, or fixed rankings disagree in sign, the paper scopes the claim to re-ranked heads and reports the
sensitivity. A smaller positive gain is reported as smaller; the +0.10 bar is not moved.

## 4. Verification and reporting

- Synthetic tests cover duplicate-q weighting, first/repeat strata, both-gate membership, raw nats, ratio of sums, flips, event
  mismatches, empty strata, and labeled-rejection joins.
- The reader reproduces the stored per-arm-gate values before any new statistic is accepted.
- Stage B verifies checkpoint and head-set hashes, precision, λ, seed, note count, and one-to-one cell manifest before reading gains.
- Only after the corresponding stage is complete do its aggregates enter `RESULTS_INDEX.md`, generated paper numbers, or prose.
- Negative, null, and reversed results are reported with the positive ones. No further ranking, gate, stratum, or interval is chosen
  in response to the results.

## Amendment 1 (2026-12-25, before any DT-016 result existed or was read)

The first submitted AICR job, 2371968, was cancelled before it wrote a result (confirmed: no `M4_AUDIT.json`). Its reader's
seed-then-note bootstrap drew a fresh note vector independently inside each drawn seed pair, although the pairs share notes. This
is the same defect that Amendment 6 of `PLAN/ICML-R2-ZERO-GPU-READS.md` fixed in `mistill-nums-r3`. The note-clustered primary
interval was not affected, but the cancelled run is excluded in full.

The corrected reader aligns per-pair differences by note identifier and draws **one** note index vector shared by every drawn seed
pair. A pair missing a sampled note averages over the sampled notes it has; a replicate in which any drawn pair has no sampled notes
is omitted, with `n_valid` reported. Synthetic tests check that identical pairs reproduce the one-pair note-bootstrap width, that
note ordering cannot change the result, and that sparse strata return a valid count. A new lock covers the amended plan, reader,
and tests. The replacement output is `artifacts/DT-016/M4_AUDIT_A1.json`; no statistic is carried over from the cancelled job.

## Amendment 2 (2026-12-25, after the A1 aggregate read, before any manuscript or generated-number use)

The A1 aggregate output exposed two procedural scope errors. First, the W3.1 labels are keyed by Qwen event index but the reader
also applied them to SmolLM3's different event indexing; the Smol `audit_rejected` and `audit_other` cells in A1 are therefore
invalid and are excluded. Second, the alignment guard inherited the older R2 identity fields and omitted the sibling, competitor
ids, and near-miss positions. The guard now includes all of them. The main common-event, raw-margin, and bootstrap definitions do
not change, and no threshold or reading changes.

The reader now creates labeled-rejection strata only for Qwen cells, and synthetic tests cover that scope and the extended identity
fields. A new lock covers the amended plan, reader, and tests. The full read is rerun to `artifacts/DT-016/M4_AUDIT_A2.json`; all
paper-facing values come from A2, not from mixing A1 cells with the new read.

## Amendment 3 (2026-12-25, B1 smoke and full-run lock; before any full-cell output)

AICR job 2373869 completed the B1 one-note smoke: 524 shared clean/corrupted/all-heads/global-ki records matched the original
and restricted measurements exactly (maximum absolute difference 0, within the locked 1e-5 tolerance). The original pass took
71 seconds and the restricted pass 20 seconds, giving an estimated 10 GPU-hours for the 12 full cells. The author approved the
full B1 launch after this result.

`PLAN/locks/DT-016-CROSS-B1-MANIFEST.json` freezes the 12 cells: for each seed 0, 1, 2, base and CoT rankings on the MISTILL
checkpoint, and base and MISTILL rankings on the CoT-KD checkpoint. The two diagonal own-ranking cells per seed are reused from
the verified M6 artifacts. New outputs use `M6X-<checkpoint>__rank-<ranking>`. `run_cross_aicr.sh` executes one cell and requires
all 150 notes; `submit_cross_aicr.sh` maps Slurm array indices to the manifest. `cross_read.py` applies the A2 identity guard,
raw statistics, and corrected shared-note bootstrap, and reports the primary base-ranking result, all fixed rankings, raw nats,
ratio of sums, per-seed directions, and top-40 overlaps. The reading rules in §3 are unchanged.

## Amendment 4 (2026-12-25, after invalid array 2374113, before any corrected full-cell output)

The first B1 array had two independent launch defects. `run_cross_aicr.sh` omitted `--split test`, so eight cells processed all
650 manifest notes and then correctly failed the required 150-note check. The other four cells (CoT-KD seeds 1 and 2) stopped
because their checkpoints were not under the shared DT-001 path. No B1 result was produced or read, and none of the array's
per-note outputs enters any statistic or paper number. Those outputs and the original smoke directories are quarantined under
`wrong_split_2374113/`.

The launchers now require `--split test` (500 training / 150 test confirmed from the manifest). The manifest's `model_root`
selects `dt012_boxB` for CoT-KD seeds 1 and 2, whose complete 6,150,235,096-byte weight files survive in the DT-012 boxB backup;
all other checkpoints use the shared root. Synthetic checks cover both split scoping and this root mapping. The first smoke was
valid as a full-versus-restricted equivalence check but used the first training note, so a new smoke on the test split is required
before the corrected array. Its output must again meet the 1e-5 tolerance. A new lock covers the amended plan, manifest,
launchers, reader, and tests. The estimands, rankings, reading rules, and 10 GPU-hour upper estimate are unchanged.
