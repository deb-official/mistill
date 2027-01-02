# DT-015: the decision-token placebo (run C) and R6's measurement repairs (run E)

Status: STAGE 1 (plan, code, unit tests, smokes). No lock, no real run. The readings below are fixed before any C or E
output exists; a change after this commit is a dated amendment at the end, never an edit of §2.5 / §3.4.

Branch `dt015` (code repo, from icml-sim a968e64), pushed to `private` only. Code: `scripts/dt015/`; tests:
`tests/test_dt015.py`. No file under `src/` and no earlier script is edited (playbook rule 74: earlier locks hash
`scripts/knockin_bins.py`, `scripts/train_student.py`, `scripts/dt012/*`; every extension here is a new file).

## 1. Why

ICML round 2 (stamp `icml2027/round2_work/SYNTHESIS.md` §3, §4 "Measurement (R6)", §6 rows C and E):

* C. The paper's claim is that MISTILL's gain comes from supervising the student's attention *at the decision tokens*
  (the token before each code character; the 8 prose tokens before each chapter letter). No arm so far removes only
  "at the decision tokens" while keeping the heads, the number of supervised rows and the loss mass. Part T
  (DT-012-T) varies the target's content at the decision positions; it does not move the positions.
* E. R6 (`round2_work/R6_interp.md`, checked in `verify/V_R4_R6.md`) names four measurement choices in the HD-001 map
  (Table 1) that could make a head look necessary or special when it is not: the whole-prompt ablation mean
  (intervene.py:71-76), random head sets that ignore layer (knockin_bins.py:203), a NULL target that is a random letter
  the model does not predict (events.py:248-259), and necessity divided by a near-zero clean margin
  (read_knockin.py:97-100).

## 2. Run C: the decision-token placebo

### 2.1 Target set (scripts/dt015/placebo.py)

From the stored ranked set `$A/DT-001/targets_mech_dtk` (493 notes; the set MISTILL and the attention-only arm trained
on), per note and per stored event of kind P1, P2, P2C:

* the event's rows move to a placebo position q' (teacher trace token) whose GROUP -- q', its W = 8 window rows when
  P1, and q'+1 -- lies more than G tokens from every code-like token of the trace (CODE_RE, inventory or not);
* q' must be a decision boundary (mech.locate + mech.decides_at at the anchor after q') for the teacher AND for the
  SmolLM3-3B tokenizer, so the student realizes the row at the same character;
* placement: P1 events first, then increasing q; the nearest eligible q' whose group is disjoint from groups already
  placed (ties: earlier); when none is free, the nearest eligible (counted as reused) that holds no event with the
  same (kind, code, mention_index), so no two placebo rows share a target key (amendment 1, §7);
* the teacher (Qwen3-14B, YaRN as the ranked set) is run once per note with AttentionCapture at the placebo rows;
  `mistill.targets.phase_targets(..., terms=("attn",))` through the ranked set's own pools (rebuilt from the head sets
  and checked equal to `mech_config.json` pools; the pass stops otherwise). The source event's kind, code,
  mention_index, char_index and spans are carried, so the bucket axis per event is the source event's. `c` stored as
  zeros.

Matched by construction: the heads (same pools), the number of events per note and the rows per pool (one placebo
event per source event; `check` verifies rows per pool equal), λ (0.1/0.1), the loss term (attention only), the
trainer and every other config key. What differs: the positions (and therefore the teacher's attention rows there).
Loss mass is matched as far as the per-row weights are (each phase's KL is a mean over its rows with the stored
weights w); the attention-loss levels of both arms are reported beside (§2.5), not equalised.

**Gap rule (fixed now, from `placebo.py stats` before the teacher pass):** G = the largest of {16, 24, 32} with ≥ 98%
of events placed and reused ≤ 10% of placed; if none qualifies, G = 16. (G ≥ 9 already keeps every placebo group off
every MISTILL row, since each MISTILL row is at most 8 tokens from a code token.) The stats file and the chosen G are
recorded in the run log before the pass.

**Validity of the set (`placebo.py check`, must PASS before training):** 493/493 notes; rows per pool equal to the
ranked set's; no placebo row on a ranked row position; keys unique; c = 0; `mech_config.json` carries
`dt015_placebo` with terms_allowed ["attn"]. Reported: the KL between ranked and placebo rows (a placebo whose rows
equal the decision rows would test nothing; a median KL near 0 is flagged to the lead before training).

**Key collision (decision for the lead / author):** run A (another track) found that 21.6% of the stored P2-phase rows
share a target key and `align` keeps the last row. C uses the stored (collided) set for ATT and MISTILL, because
re-building them would un-match them from the three trained MISTILL seeds; the placebo's keys are unique by
construction (amendment 1), so PLA can train on MORE P2-phase rows than ATT (up to the 21.6% that
collide). That favours PLA (more supervision), i.e. it biases the primary toward NOT NEEDED: a DECISION TOKENS MATTER
reading is conservative, a NOT NEEDED reading must be read with it. The rows each arm actually trains on are read
from metrics.jsonl (`rows`) and reported beside. (Alternative for the author: collapse PLA's rows to ATT's surviving
key count per note; not done by default because it removes rows by a rule ATT's set never applied.)

### 2.2 Trainer (scripts/dt015/train_placebo.py)

`PlaceboMechArm(TS.MechArm)`: refuses unless the target set carries `dt015_placebo`, terms == ("attn",) and positions
== events; maps the student's own events by the SOURCE anchor (SmolLM3-3B's re-extracted events are keyed at the
decision characters) and keeps the placebo anchor, so the student's row is at the placebo position; marks
`config.json` (`dt015_placebo_wrapper`, `dt015_placebo_set`). `train_student.py` is not edited.

### 2.3 Arms

| arm | run | status |
|---|---|---|
| PLA | `SmolLM3-3B__mech_placebo_bf16_l0.1__s{0,1,2}` | new |
| ATT | `SmolLM3-3B__mech_attn__s{0,1,2}` | s0 exists (2026-09-21, 124 steps, no own-heads chain yet); s1, s2 new |
| MIS | `SmolLM3-3B__mech__s{0,1,2}` | exist |
| REF | `SmolLM3-3B__vanilla_bf16__s{0,1,2}` | exist (CoT-KD) |

All: bf16 params, λ_p1 = λ_p2 = 0.1, kl uld, write_norm znote, 2 epochs, 124 steps, lr 1e-5, batch 8, HD-S-SmolLM3-3B
student pools. ATT s0's dumped config equals MIS s1's in every key except seed and terms (checked 2026-12-19 on AICR).
`box_cell_c.sh` refuses to evaluate a new cell whose config differs from ATT s0's (paths compared by their last two
components). Caveat recorded now: ATT s0 and MIS s0-2 trained on the September code; PLA and ATT s1-2 train on dt015
(code drift; DT-010's positive controls reproduced across the same drift). Hardware is recorded per cell.

### 2.4 Chain per new cell

Training → test evaluation (150 notes) → own-heads chain (`STAGES "hds m4"`, LANES 3) → `M6-<run>/`. ATT s0 needs only
its chain (`hds m4`).

### 2.5 Readings (scripts/dt015/read_c.py; fixed now)

Statistic: Part T's (`scripts/dt012/read_t.py` imported): own-heads normalised P2C recovery at k = 40, per note
(m4_paired.per_note, cfg global, min-range 1.0), paired per note, note-clustered means, 10,000-draw bootstrap, sign test.

VALIDITY: every PLA / ATT / MIS config has λ 0.1/0.1, bf16, the same recipe keys; every PLA / ATT run 124 steps; PLA
has the wrapper marker. Fails → NOT READ.

PRECONDITIONS: MIS − REF interval above 0 (Part T found it met on SmolLM3-3B); ATT − REF interval above 0. If ATT − REF
is not above 0, the primary is NOT READ (the attention-only gain the placebo would locate is not there), and that is
itself reported as the finding about ATT.

PRIMARY: share_s = Δ(PLA_s − REF_s) / Δ(ATT_s − REF_s); pooled = clustered(PLA − REF) / clustered(ATT − REF);
"below every ATT seed" = all 9 PLA × ATT seed pairs below (sign p < 0.05).

| reading | rule | what it means for the paper |
|---|---|---|
| DECISION TOKENS MATTER | share ≤ 0.30 on all 3 seeds AND PLA below every ATT seed | supervising the same heads with the same budget at non-decision prose positions keeps at most 30% of the attention-only gain: the positions carry it. Supports "at the decision tokens". |
| NOT NEEDED | pooled share ≥ 0.80 AND PLA not below any ATT seed | the gain survives moving the rows off the decisions: it comes from supervising these heads at all, not from where. The paper's "at the decision tokens" claim is not supported on SmolLM3-3B and must be withdrawn or rescoped. |
| PARTIAL | otherwise | the positions matter in part; reported as such, no "decision tokens" claim beyond it. |

SECONDARY (Part T's rule against MISTILL, the same thresholds): PLA as a variant of MIS, and ATT as a variant of MIS
(ATT's share = what the interaction term adds; reported, deciding nothing about the positions).

BESIDE, deciding nothing: k = 8; P2 at k = 40; task F1 (PLA − ATT, PLA − MIS, PLA − REF, ATT − REF; paired bootstrap as
read_dt); valid-answer rate; last logged P1 / P2 attention-loss levels and rows per step.

Scope: one student (SmolLM3-3B), bf16, λ 0.1, three seeds; teacher Qwen3-14B. Nothing here speaks for Qwen3-4B.

## 3. Run E: R6's measurement repairs

All on HD-001 (Table 1: 100 notes, Qwen3-14B YaRN 4, `mimic4/tr006`, TR-006), the same selected events (the stored
seeded subset; max 50 P2, 40 P2C per note), donors (next note in manifest order) and random sets (the stored rng,
consumed for every stored bin so the draws reproduce) as the stored pass 2. HD-002 enters only through (iii).

### 3.1 Pass E (scripts/dt015/knockin_e.py) -- items (i), (ii), (iv), and (iii)'s set-level check

Per event: clean margin and argmax flag; necessity of global / random / lmrandom / bottom at k ∈ {3, 8, 40, 100},
each with reference all (the stored whole-prompt mean), trace (mean over the note's trace positions) and res (resample:
the donor's natural head outputs at its matched event); knock-in of the same four sets; with `--sets-tn`, necessity
(all) and knock-in of the re-ranked global and bottom sets. lmrandom = each head of the global top-k replaced by a
random head of its own layer (top-k excluded), from a second seeded stream (seed + 0x5EED15), so the stored random
draws are untouched. One context resident at a time (donor, own, donor), so it fits an 80 GB card.

### 3.2 NULL pass (scripts/dt015/null_top.py) and re-ranking (scripts/dt015/rerank_null.py) -- item (iii)

Same NULL positions; target = the spaced letter with the largest logit (competitors: the other spaced letters);
first-order attribution for every NULL event, exact on the first half (the stored rule; candidates top-40 |A| + 16
P1-global heads). rerank_null.py first REPRODUCES the stored `head_sets_contrast.json` ranking from `attr.npz`
(checked 2026-12-19 on AICR CPU: HD-001 and HD-002, every kind equal, top-40 overlap 40/40, max |ΔI| 0.0; exit 2 if
not), then re-ranks with I_c' = I_kind − I_NULL' and writes `head_sets_contrast_topnull.json` in the stored schema.
Context, from the stored NULL events (aggregates): the random-letter NULL margin median is −4.95 nats with 98.7% of
2,000 events below 0 on HD-001, −4.84 / 97.6% on HD-002 (the reproduction check's output; recorded in the run log).

### 3.3 Validity (before any E reading)

The pass-E replicate (necessity, reference all, of the stored global / random / bottom sets; clean margins) must match
the stored patch2.jsonl: median |Δ| ≤ 0.05 nats for both (STRICT; the stored pass's hardware). On other hardware,
amendment 2 (§7): CROSS-HARDWARE = clean Δ signed median within ±0.02 nats and |Δ| median ≤ 0.15, AND every per-kind
cell (P1 / P2 / P2C × k 8, 40 × global / random / bottom; floored necessity under reference all, and knock-in) within
0.05 of the stored pass's median over notes. Met = STRICT or CROSS-HARDWARE. Fails → every E reading NOT READ.

### 3.4 Readings (scripts/dt015/read_e.py; fixed now). Primary necessity statistic: floored, (clean − ablated) / max(|clean|, 1 nat)

Per note the mean over its events; per cell the median over notes; sign tests over notes.

**(i) The reference.** Could overturn: Table 1's bottom-k anomaly (large bottom sets "necessary") and the global top-k
necessity values.
* "reference artifact": N_all(bottom, 40) > N_all(lmrandom, 40) + 0.2 at P1 or P2 (the anomaly reproduces), AND under
  both trace and res N(bottom, 40) ≤ N(lmrandom, 40) + 0.1 → the anomaly is the whole-prompt mean; Table 1's bottom
  rows are reported with the trace / resample reference.
* "large-set ablation not selective": bottom > lmrandom + 0.2 under both trace and res → any 40 heads ablated hurt;
  the necessity column is not head-specific at k = 40 and is presented that way.
* Global necessity, per kind at k = 8: "stands" when under trace and under res it is ≥ 0.5 × its all-reference value
  AND global > lmrandom on ≥ 90% of notes (sign p < 0.05); else "reference-dependent" and Table 1's necessity column is
  reported under all three references.

**(ii) Layer-matched random.** Could overturn: "the selected heads are special" (Table 1's global ≫ random contrast)
in favour of "mid-layers matter".
* "special beyond their layers", per kind: knock-in K(global) > K(lmrandom) on ≥ 90% of notes (p < 0.05) AND median
  K(lmrandom) ≤ 0.25 × K(global), at k = 8 and 40.
* "depth concentration": at k = 8 or 40, K(lmrandom) ≥ 0.5 × K(global) → the claim is rewritten as layer
  concentration, and random rows in Table 1 are replaced by layer-matched ones.
* otherwise partial.

**(iii) The NULL.** Could overturn: the identity of the global head sets (and, through HD-002, the MISTILL training
pools).
* per kind on HD-001: "stable" if top-8 overlap ≥ 6/8 and top-40 ≥ 30/40; "changed" if top-8 ≤ 4/8 or top-40 ≤ 24/40;
  partial otherwise;
* set-level effect robust: K(global_tn, 8) ≥ K(global, 8) − 0.1 per kind (the re-ranked set does Table 1's job as
  well); if not, Table 1 is re-ranked and the change disclosed;
* HD-002 (the pools' source): top-40 overlap of the re-ranked set with each training pool ≥ 30/40 → "pools stand";
  else "pool caveat": the training pools were selected with a NULL that R6 shows to be miscalibrated, disclosed in
  the method; no retraining follows from E alone (that would be a new plan).
* R6's prediction checked beside: the number of stored top-16 heads with I_NULL < 0 (rerank.json).

**(iv) The floor.** Could overturn: the necessity values Table 1 prints (the stored statistic divides by |clean| with
no floor).
* robust: floored and raw global top-8 necessity differ by ≤ 0.1 per kind → the printed values stand with the floor
  stated; otherwise the floored values replace them.
* "top-40 flips": the claim that ablating the top-40 flips the decision stands iff the median per-note share of events
  whose target stops being the argmax (among target + competitors) is ≥ 0.5 at P1 and P2.
* ratio-of-sums reported beside.

Overlap with P0-REC (another track): P0-REC recomputes floored necessity and prints I / I_NULL from the STORED records
(no GPU). read_e.py reads only the new pass; where both report the same quantity on the same events (floored
necessity, reference all), the two must agree, and a disagreement is reported to the lead.

## 4. Smokes (Stage 1) -- one per first-time config, before any lock

1. placebo teacher pass, 2 notes (memory, timing, layout check, rows per pool);
2. placebo `check` on those 2 notes against the ranked set;
3. placebo training, SMOKE=1 (16 examples, 1 epoch = 2 steps): memory, loss finite, rows > 0, config check vs ATT s0;
4. ATT s1 training, SMOKE=1 (same);
5. null_top, 1 note of HD-001: memory, timing; the top-letter target is the argmax spaced letter (its margin is
   logit − logsumexp(other letters), so it can be negative; it must sit far above the random-letter NULL's);
6. knockin_e, 1 note of HD-001 (no --sets-tn): peak memory on a ~110k-token note, timing, and the replicate check
   against the stored patch2.jsonl for that note.

Results (box `dt015-smoke`, Lambda gpu_1x_h100_pcie, USD (withheld)/hr, us-west-3, source b553352 → 7dfde52):

| smoke | result | peak GPU (nvidia-smi) | time |
|---|---|---|---|
| 1 placebo pass, 8 notes, G 16 (pre-amendment 1) | 8/8 written, 0 refused | 42.1 GiB | 174 s (≈ 22 s/note) |
| 2 check (pre-amendment 1) | rows per pool equal (P1 344 / locus 2752 / P2 1303 / P2C 799), no row on a ranked position, c = 0; **duplicate keys on 5 of 8 notes** → amendment 1; KL(ranked ‖ placebo) median 4.55, p10 1.71 | – | 2 s |
| 3 placebo training (SMOKE, pre-amendment 1 set: 8 notes = 8 train items, 1 step) | loss 1.051, ce 0.675, kl 0.251, P1 0.727, P2 0.528, rows 545; config equal to ATT s0's | 30.2 GiB | 147 s/step |
| 4 ATT s1 training (SMOKE, 16 items, 2 steps) | step 1 loss 1.129 (P1 0.764, P2 1.040, rows 477); step 2 loss 1.001 (P1 0.748, P2 0.829, rows 682); config equal to ATT s0's | 41.8 GiB | ≈ 175–205 s/step |
| 5 null_top, 1 HD-001 note | 20 NULL events, 531 exact patches; top-letter margin median −0.98 (random-letter NULL on HD-001: −4.95) | 63.5 GiB | 119 s/note |
| 6 knockin_e, 1 HD-001 note (no --sets-tn) | 127 events, 8,128 patched steps, 0 without donor; donor and events = stored; replicate: see amendment 2 | 61.2 GiB (torch) / 63.5 GiB | 1013 s (stored pass 2: 623 s on AICR) |
| 1–3 after amendment 1 (7dfde52) | pass: 8/8, 0 refused; check: 0 bad notes, 0 duplicate keys (the ranked set has 2–174 per note on the same notes), rows per pool equal, no row on a ranked position, c = 0, 487 of 2,446 events reused, KL median 4.55 (verdict FAIL only for completeness, 8/493); training: 1 step, loss 1.051, P1 0.727, P2 0.528, rows 545, config equal to ATT s0's | 42.1 / 30.2 GiB | 173 s pass; 151 s/step |

The smoke printed one note's E statistics (to check the pipeline); no reading or threshold was changed after it.

## 5. Compute and placement

AICR (2026-12-19 ≈ 16:00 EST, `sbatch --test-only`): rtx-devel ≈ Dec 20 13:34, b200-devel Dec 21, rtx-batch Dec 23,
b200-batch Dec 29 (≈ 1,100 pending per batch partition) → over 45 min: Lambda. AICR maintenance 2027-01-19 05:00 –
01-20 05:00. Lambda (2026-12-19): 1× H100 SXM sold out at launch time; 1× H100 PCIe USD (withheld)/hr (us-west-3), 2× H100 SXM
USD (withheld)/hr, 8× A100-80GB USD (withheld)/hr. Explorer: multigpu H200 test-only start 2026-12-19 19:58 (the idle-GPU bot is a risk
for the CPU-bound E passes).

| item | GPU-h (H100 pace) | note |
|---|---|---|
| C placebo teacher pass (493 notes) | ≈ 3 | measured 22 s/note, 42 GiB (smoke 1) |
| C 5 trainings (PLA s0-2, ATT s1-2) | 5 × 6.5 ≈ 33 | measured ≈ 175–205 s/step on H100 PCIe × 124 (SXM: 167 s/step, DT-009) |
| C 5 evaluations | ≈ 5 | ≈ 1 h each (not smoked here: the box needs the vLLM env, as Part T's boxes) |
| C 6 chains (5 new + ATT s0) | 6 × 3.5 = 21 | hds + m4, LANES 3 |
| C total | ≈ 62 | |
| E null_top HD-001 + HD-002 | ≈ 7 | measured ≈ 2.2 min/note incl. load; 63.5 GiB → one process per 80 GB card |
| E knockin_e HD-001 | ≈ 22 | measured 1.63× the stored pass on the smoke note → 1.63 × 11.5 h ≈ 19 h, + ≈ 15% for --sets-tn; 63.5 GiB → one process per 80 GB card (two per H200) |
| E total | ≈ 29 | |

Placement proposal (the lead's call): C on Lambda, one cell per GPU (1× H100 PCIe at USD (withheld)/hr: ≈ 62 GPU-h ≈ USD (withheld);
5 cells in parallel on separate boxes, ≈ 12 h wall each incl. eval + chain), after the 3-GPU-h placebo pass and its
check. E: the knock-in pass is CPU-bound (one core at 100%) and needs 63.5 GiB, so one process per 80 GB card; on
AICR rtx (the stored hardware: the STRICT gate applies) if a slot opens in time, else Lambda H100 (≈ 29 GPU-h ≈ USD (withheld)
sharded 4-way for ≈ 6 h wall) under the CROSS-HARDWARE gate, or Explorer H200 (two processes per card; the idle-GPU
bot is a risk for a CPU-bound pass).

## 6. Run log

Moved to `PLAN/DT-015-RUNLOG.md` (not locked; appended as the runs go). The entries up to 2026-12-19 17:35 EST were
here when the Stage-1 report was made (commit bba2cb8).

## 7. Amendments (dated; before any lock or real run)

1. 2026-12-19 17:05 EST, from smoke 1-2 (8 notes, G 16): reuse put P2 events of the same code mention on the same
   placebo position, so their rows shared a target key (the check's "duplicate keys" on 5 of 8 notes; e.g. 62-85
   duplicates per note on the affected notes). The placement now refuses, when reusing, a position that already
   holds an event with the same (kind, code, mention_index); if every eligible position does, the event is not placed
   (counted `missing`). The gap rule and its inputs are unchanged; `placebo.py stats` is re-run with the amended rule
   and its numbers recorded below the first run's; G is re-derived by the same rule.
2. 2026-12-19 17:25 EST, from smoke 6 (knockin_e, 1 HD-001 note, H100 PCIe): the clean margins differ from the
   stored pass's by a median 0.089 nats (signed median 0.000; 127 events), the stored-set necessity margins by 0.100
   (p90 0.25); donor and selected events are identical. On AICR the stored pass 1 (attribute_heads, attr.npz) and
   pass 2 (knockin_bins, patch2.jsonl) clean margins agree exactly (median |Δ| 0.0, same 127 events), so the
   difference is the GPU's numerics at ≈ 110k tokens in bf16, not the code. The note-level statistics agree: max
   |Δ| 0.062 over the 36 cells P1 / P2 / P2C × k 8, 40 × global / random / bottom (necessity floored, all; knock-in),
   most below 0.02. The STRICT gate (0.05 nats on margins) can only be met on the stored pass's hardware (AICR RTX
   PRO 6000); the CROSS-HARDWARE gate (§3.3) is added for any other card. It is evaluated on all 100 notes; one note
   cannot decide it (on the smoke note the worst cell differs by 0.062).
3. 2026-12-19 18:05 EST, the lead's review of Stage 1 (decisions, recorded before any lock):
   1. **Gap.** G = 16 stands (the rule fixed before the stats). No retuning. The placebo position-reuse share (events)
      is reported beside the reading (`placebo_match.json` `reused_share`; read_c.py prints it).
   2. **Row matching (supersedes the unequal-rows design of §2.1).** PLA must differ from ATT in POSITION ONLY: the
      (student row, teacher row) pairs ATT actually trains on -- the legacy row key (kind, code, mention_index, anchor,
      w) and `targets.align`'s last-row rule, through the student's own event re-extraction -- are the pairs PLA trains
      on, each moved to its placebo position. Implementation: the placement unit is the ROW-KEY GROUP (the stored
      events sharing (kind, code, mention_index, anchor); `placebo.group_sources`), which moves as one to one placebo
      position, so the group's rows keep one key and the trainer's last-row rule picks the same event's row on both
      sides; amendment 1's rule (no two DIFFERENT groups with the same (kind, code, mention_index) on one position)
      holds on top. The teacher row of each pair is the same event's row at its placebo position (the teacher's
      pooled attention THERE, through the same pool and the same event's bucket axis), as §2's design. The new check
      `scripts/dt015/match_check.py` rebuilds both arms' student side on CPU with the trainer's own functions
      (SmolLM3-3B tokenizer; seeds 0, 1, 2) and asserts per note and phase: equal numbers of aligned row pairs per
      (teacher pool, student pool), equal aligned event pairs, and an equal MULTISET of pair identities (source key,
      w, pools, and the chosen teacher event's char_index / target id / bucket spans). Verdict PASS is required
      before any PLA training (box_cell_c.sh) and for the read (read_c.py VALIDITY). Unit test:
      `test_match_pairs_equal_under_group_move_and_unequal_when_split`. If the check FAILS on any note, no PLA cell
      trains and the lead is told; there is no fall-back to unequal rows. §2.1's sentence on PLA training on more rows
      than ATT no longer applies.
   3. **Code drift**, accepted and disclosed: ATT s0 (2026-09-21) and MIS s0-2 ran the September code; ATT s1-2 and
      PLA s0-2 run dt015. Drift evidence cited: DT-014's SmolLM3-3B legacy rerun, PC-T − original s0 = −0.0040
      [−0.0113, +0.0034]. Reported beside the primary: the same rule on seeds 1-2 only (PLA s1, s2 vs ATT s1, s2, the
      same code; 4 pairs; `beside_seeds_1_2_same_code`), deciding nothing.
   4. **Where E runs.** AICR RTX PRO 6000 first (rtx-devel / rtx-batch, `scripts/dt015/e_aicr.sbatch`), submitted at
      once. Note, from the LOGBOOK (2026-09-13): the stored pass 2 ran over 2 B200 and 2 RTX PRO 6000 devel lanes, so
      the STRICT gate's premise (same hardware) holds for the RTX lanes' notes only; the gate stays "STRICT or
      CROSS-HARDWARE" (amendment 2) and the run log records which was met. Fall-back to Lambda / Explorer under the
      CROSS-HARDWARE gate only if the E jobs have not started by 2026-12-22 12:00 EST; the run log records it.
   5. Amendments 1 and 2 stand.
   6. **C placement.** Single Lambda H100 PCIe boxes (USD (withheld)/hr): three PLA cells, two ATT cells (s1, s2), and one box
      that builds placebo shards and then runs ATT s0's chain (s0 staged with its `done`, not retrained, no new
      evaluation). The vLLM evaluation environment (`scripts/dt015/box_setup.sh`, envs/opd) is smoked on the first box
      before any training. Each finished cell is pulled back to AICR with sha256 verification, then the box is
      terminated; box ids and $/hr in the run log.
   Order of work: this amendment, the unit tests, LOCK_E (AICR) and the E submission; the boxes, the vLLM smoke,
   LOCK_C (written on the boxes before the placebo pass: the code that builds the set is locked; the set itself is
   guarded by `placebo.py check` and `match_check.py`, both PASS, and its sha256 manifest in the run log); the placebo
   pass, the checks, the trainings; read locks before each read.
