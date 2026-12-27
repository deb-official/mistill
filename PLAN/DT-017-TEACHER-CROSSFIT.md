# DT-017: patient-cross-fitted teacher map

Status: **PRIMARY COMPLETE, 2026-12-26 (AICR A9 read job 2414070).** Both folds have all 50 traces, all rankings and primary
donor cells, and the final A9 aggregate. Same-kind secondary passes were not run. Sanitized results are in
`results/DT-017_PRIMARY.json`, with the generated summary, table, and macros in `results/DT-017_PRIMARY.md`,
`results/tab_dt017_crossfit.tex`, and `results/numbers_dt017.tex`. All six kind-by-k cells replicate with effect size preserved
within the pre-registered 0.10 band. Earlier failed smoke and reader attempts produced no result used in the A9 aggregate.

Privacy: all fold construction, event processing, and measurements run inside AICR. Only aggregate rankings, counts, paired win
rates, and effect estimates leave the cluster. Fold manifests and donor maps remain enclave-internal. No note, trace, generation,
patient identifier, or per-note value is read into the session or written to a public result.

## 1. What this rebuild resolves

The current teacher table has four intertwined limitations: its sets are ranked and evaluated on the same 100 traces; the displayed
P1 top-letter-NULL set has layer/reference controls drawn for the older random-letter ranking; six cyclic donors are the target
note's other prompt variant; and the revised NULL ranking combines a new intact-hook NULL pass with stored event importances.
This is one rebuild, not another row of side sensitivities.

Primary dataset: HD-001's full-inventory 100 traces over 94 patients (94 `_nodx` traces and six `_full` variants). HD-002 is a
secondary replication and enters only after the primary design is validated. No new clinical cohort is needed.

## 2. Patient folds and donors

- Generate one permutation of the 94 patients with `numpy.random.default_rng(0)` and split it 47 / 47. Every prompt variant of a
  patient stays in the same fold. Record the assignment and its hash internally; do not inspect head effects before freezing it.
- Cross-fit in both directions: rank on fold A and intervene on fold B, then rank on B and intervene on A. Each reported value pools
  only target patients whose ranking was learned on the other fold.
- For each target note, the primary donor is the next note **within the target fold** that belongs to a different patient, cyclic in
  manifest order. Thus both endpoints are held out from the ranking, and no donor is the target's own `_full` / `_nodx` variant.
- The secondary same-kind donor is the next different-patient note in the same fold with a compatible event of exactly the target
  kind (P2C for P2C). The primary retains the existing compatible-kind rule (P2 and P2C may donate to each other) for continuity.
  Both maps are fixed before margins are measured; no donor is selected by its effect.

## 3. Attribution and rankings

Use the current graph-intact intervention hook for code and NULL events. A fold's source notes are its only ranking data.

1. Compute first-order importance for every head at the selected code events and at both NULL targets (random-letter and
   top-letter). Event selection uses the stored seeded subset; no target-fold measurements enter a ranking.
2. For each source fold, exact-ablate a fixed nominee set under the same hook for code and both NULLs: the top 64 first-order heads
   per event kind plus 16 seeded heads outside that set. The 16 are a coverage diagnostic, not candidates chosen after an effect is
   seen. The same nominees and event coverage apply to code and NULL measurements.
3. Report raw importance `I`, random-letter contrast `I - I_NULL(random)`, and top-letter contrast `I - I_NULL(top)`. The main
   display keeps the previously declared per-kind sets: top-letter contrast for P1 and random-letter contrast for P2 and P2C.
   Every other ranking is a fully reported sensitivity, including raw importance. No ranking receives controls from another ranking.
4. Freeze each fold's top-k and bottom-k at k = 3, 8, 40, 100 before the knock-in/necessity pass. Report top-8/top-40 overlap
   between folds and with the old in-sample sets, without using overlap as a substitute for held-out evaluation.

## 4. Fresh set interventions and controls

For every displayed ranking and every target fold, measure necessity and knock-in for:

- the fold's global top-k and bottom-k;
- two count-matched random sets per event, seeded from a hash of the full example identifier and fixed integers 0 and 1, shared
  across rankings and folds (never the identifier's last four bytes);
- two layer-matched sets, drawn independently for each displayed global set with the same two seeds, excluding that global set and
  repeated heads within a draw.

Necessity uses all three existing references: whole-prompt mean, trace-only mean, and donor-resample outputs. Report the 1-nat
floored ratio, ratio of sums, raw margin change, target-margin sign transitions, and evaluable denominators. Knock-in reports
normalized recovery, raw `set - corr` nats, the all-head range, ratio of sums, sign transitions, and gate coverage. k = 8 and 40
are the main operating points; k = 3 and 100 are secondary.

The primary and same-kind donor maps are separate, fully reported readouts. No post-hoc choice between them is presented as the
primary result.

## 5. Estimation and reading

The patient is the sampling unit. Average events within a note, variants within a patient, and directions within a patient when both
are present. Report per-fold and pooled values with 10,000 patient-bootstrap draws (`default_rng(0)`), paired sign tests for global
versus each control, and fold-specific values beside the pool.

For each event kind and k = 8, 40, the map **replicates** when:

- global normalized recovery is positive in each fold;
- global exceeds both layer-matched draws on paired patient win counts with two-sided sign-test p < 0.05 in the pooled read;
- no fold reverses the sign of global recovery or of the global-minus-layer-matched contrast.

Call the effect **preserved in size** when the pooled global median is within 0.10 of the corresponding stored in-sample value;
otherwise report the shrinkage without moving this reference band. Raw-nats and ratio-of-sums directions are shown beside every
normalized result. If the sets move but the set-level effect survives, the conclusion is about robust decision-relevant sets, not
identical head identities.

The CPU pre-read counts same-patient events in the stored table and recomputes the existing top-letter P1 controls where run-E
records permit. These are diagnostics of the old table only; they do not replace the cross-fit.

## 6. Verification and launch gates

- Unit tests cover patient grouping, fold assignment, donor exclusion, full-identifier random seeds, layer matching, fresh controls
  for each ranking, and patient-level aggregation.
- A one-target-note smoke per fold checks clean margins and shared configurations against stored measurements within the established
  same-hardware tolerance (median absolute difference at most 0.05 nat), then checks output schemas and resumption.
- Before the full launch, record actual smoke GPU time and memory, the number of new cells, and the projected GPU hours for author
  approval. No multi-note GPU job starts on the basis of this draft alone.
- The reader first reproduces all smoke and manifest checks, refuses incomplete folds or mixed-ranking controls, and writes only
  aggregates. Negative, shrunken, and reversed outcomes are reported with positive ones.

## Amendment 1 (2026-12-25, after failed smoke 2384296, before any corrected smoke output)

The first fold-local smoke stopped before producing a result: the fold data directories contained only per-example links and the
fold manifest, so the task could not load `inventory.json`. `folds.py` now links every top-level data file (including the
inventory) and is idempotent on rerun; synthetic tests cover the inventory link and a second build. The incomplete smoke output is
quarantined and no result is read from it. A new lock covers the amended builder, plan, and tests. The fold assignment, donor maps,
measurement definitions, and reading rules are unchanged.

## Amendment 2 (2026-12-25, primary cross-fit approval, before full attribution output)

The fold-local smoke passed with 65 exact clean-margin matches, a patient-disjoint donor, and every fresh control. Its 553-second
measurement puts the primary knock-in phase at about 15 GPU-hours. The author approved **primary cross-fit first**, estimated at
40–60 GPU-hours including fresh attribution, rankings, and primary donor evaluation. Same-kind secondary passes are not authorized.

The full sequence is `attribute_aicr.sh` (each source fold, exact top 64 plus the running global 16 and 16 seeded outside heads,
all code and NULL kinds), `attribute_aicr.sh STAGE=null` (the same exact coverage for top-letter NULL), `rank_aicr.sh`, then
`run_crossfit_aicr.sh` on each target fold with the opposite fold's rankings and the primary donor map. Every stage requires 50
completed notes. `rerank_null.py` is used only after both code and NULL attributions for that source fold exist, so the revised
ranking no longer mixes a new NULL pass with old event importances. A new lock covers the amended plan, attribution copies,
launchers, candidate helper, and tests. Same-kind and fp32 work remain separate decisions.

## Amendment 3 (2026-12-25, before any donor cross-fit output)

The pre-launch audit found two control requirements still missing from the donor measurement: random streams could repeat across
notes sharing a suffix, and the displayed top-letter ranking had no layer-matched control of its own. `controls.py` now derives
independent streams from a hash of the full example identifier and fixed salt values. Every displayed ranking receives two
count-matched random sets and two layer-matched sets, and the top-letter ranking receives its own separate controls at all three
ablation references. These are `random_0/1` and `lmrandom_0/1`, plus `random_tn_0/1` and `lmrandom_tn_0/1`. The smoke checker and
synthetic control tests were updated accordingly. This changes no estimand, ranking, donor assignment, or reading rule. A new lock
covers the control helper, measurement copy, checker, tests, and amended plan.

## Amendment 4 (2026-12-25, after failed attribution smoke 2387288, before any corrected attribution output)

The first A4 attribution smoke reached the copied attribution script but could not import `mistill`: moving `attribute_heads.py`
into `scripts/dt017` changed its relative source-root computation. `attribute_crossfit.py` now uses `parents[2] / "src"` (the
repository root), with a regression test for the layout. No measurement or result was produced. A new lock covers the corrected
copy and test. The A4 control and final-reader definitions are unchanged.

## Amendment 5 (2026-12-26, after both donor folds completed, before the first completed result)

The first call to `read_crossfit.py` failed while collapsing prompt variants: raw-necessity, raw-knock-in, and range fields had
been left as per-event lists rather than per-note means. `augment` now takes the mean of each field per note before patient
collapsing, and synthetic tests assert scalar values. No result was produced. A new lock covers the corrected reader and tests.
All donor measurements, rankings, controls, and reading rules are unchanged.

## Amendment 6 (2026-12-26, before the first completed result)

The corrected scalar reader exposed a second config-name issue: `global` / `global_tn` select necessity configurations, while
knock-in records are named `ki_global` / `ki_global_tn`. `cells` now selects `ki_` configs for knock-in, raw-knock-in, and range
statistics, and `reading` uses the same prefix. A direct test covers the `ki_global_tn` path and its layer control. No completed
result was produced. A new lock covers the corrected reader and test.

## Amendment 7 (2026-12-26, before the first completed result)

The `reading` lookup uses the table's `global` / `global_tn` keys, while `cells` correctly selects `ki_global` / `ki_global_tn`
measurement records. These namespaces are now distinct. Empty event strata return `replicates = false` rather than raising on a
missing median. Tests cover the `ki_global_tn` path and sparse cells. No completed result was produced. A new lock covers the
final reader and tests.

## Amendment 8 (2026-12-26, after the first completed aggregate, before its use in the paper)

The first aggregate replicated every kind/k cell and showed the expected positive recovery, but necessity cells were empty because
`nec_all_*` configs had not been selected. `cells` now maps necessity statistics to `nec_all_*` and knock-in statistics to
`ki_*`, with direct tests for both paths and sparse strata. No table or macro has been generated from the incomplete aggregate.
A new lock covers the corrected reader and tests.
