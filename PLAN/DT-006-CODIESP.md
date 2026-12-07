# DT-006 step 2 — the CodiEsp-D screen, with the split prediction locked first

**Status 2026-10-31 ≈ 22:15 (current; earlier states in the dated run log §5):** **§6 transfer READ** (task (C), mechanism positive) → **§6b robustness COMPLETE** (replicated on conf +0.069 [+0.050, +0.087]; top-heavy at k = 8 on both batches; fp32 pair null at k = 40, detected at k = 8; test250: the fp32 task lean not detected, +0.007 [−0.005, +0.019]) → **§6c OOD diversity COMPLETE** (English conf_en +0.071 [+0.044, +0.099]; SmolLM3 +0.253 / +0.245; MuSiQue +0.033 [+0.017, +0.049]; programming +0.008, at the rule's edge; no task benefit anywhere). **PILOT READ 20:15: not meaningful; the §1 prediction FAILS** (MISTILL − CoT-KD P2C@40 median −0.139, − RandHeads −0.182; acceptable on the task, −0.011) — by §1's own confound statement an OFF-DIAGONAL, informative outcome (clinical-side quantities, no MISTILL > RandHeads) unless the layer-matched random control (§7, pre-registered) attributed the RandHeads lead to the layer footprint — it did not: outcome (c), MISTILL − LM −0.073 (the footprint accounts for ≈ 0.11 of the −0.182, the ranking for ≈ 0.07). Readings: stamp `review simulation/dt006_{transfer,robustness,codiesp_pilot}_reading_2026-10-31.md`. **Since 2026-11-03 the zero-shot positive reads are in the paper** (stamp main def1484, tag `iclr2027-discussion-20261103`: §4.4 one sentence, App. Q with Tables 61–62, R-D47–R-D51; the author's decision: positives only, every other read stays in this repository); nothing else here is a paper claim. Public data (CodiEsp, Zenodo 3837305, CC BY 4.0; case text stays out of the session and out of the paper unreviewed).

## 1. The prediction, locked before any CodiEsp output exists (2026-10-29)

Step 1 (`DT-006-SPLIT.md` §4, §4.1) left one separator standing between the task where ranked supervision beat matched random
supervision (clinical) and the two where it did not (MuSiQue, programming): four task-level quantities measured on the **teacher**
and the **untrained student** at the screen, before any training. Values from `artifacts/DT-006/SPLIT.json` (clinical | MuSiQue,
programming) and the thresholds = the midpoint between clinical and the nearest other task, rounded toward the other task:

| quantity (P2C unless noted; screen inputs) | clinical | MuSiQue / programming | clinical side iff |
|---|---|---|---|
| teacher own-top-40 recovery (median over inputs) | 0.84 | 0.35 / 0.29 | ≥ 0.60 |
| median event range all − corrupt (nats) | 6.1 | 33 / 12 | ≤ 9 |
| teacher top-40 share of positive contrast importance | 0.60 | 0.43–0.52 | ≥ 0.56 |
| teacher n80 (heads carrying 80 % of positive importance) | 126 | 162–179 | ≤ 144 |

**Lock.** CodiEsp-D is on the *clinical side* if all four hold, on the *other side* if none holds, *between* otherwise (reported, no
prediction). **Prediction: a three-arm CodiEsp pilot shows MISTILL > matched RandHeads on own-heads P2C recovery at k = 40 (the
DT-005 pilot rule: median ≥ +0.015, both seed pairs positive) iff CodiEsp-D is on the clinical side.** The untrained student's own
top-40 recovery is recorded beside the teacher's (clinical 0.79 vs 0.23–0.33 elsewhere; threshold 0.55) as a fifth, secondary
quantity.

**Confound, stated now.** CodiEsp is clinical coding; "clinical side + MISTILL > RandHeads" is consistent with *concentration* and
with *same domain* alike and discriminates nothing. The informative outcomes are the off-diagonal ones: clinical-side quantities with
a null, or other-side quantities with a positive. A positive on the diagonal would be reported as a replication, not as support for
the account.

## 2. What CodiEsp is (from the release; verified on download, §5)

1,000 Spanish clinical case reports (500 train / 250 dev / 250 test), three tracks; **D** = diagnosis codes (CIE-10-ES 2018, the
Spanish ICD-10-CM; lowercase in the TSVs), **P** = procedures, **X** = explainability: evidence spans (character offsets) for every
code. Gold-standard, double-annotated. The X track is what a later evidence test would use (the student's evidence-follow rate on
CodiEsp-X spans — the direction memo's addition). **Verified on download (AICR `data/codiesp/raw`, `codiesp.zip` v1.4, 11.2 MB,
sha256 52b29023…):** `final_dataset_v4_to_publish/{train,dev,test}/{D,P,X}.tsv` + `text_files/` (Spanish) **and `text_files_en/`
(the organisers' English machine translation)** per split, plus a `background/` set of 2,751 unlabelled reports (both languages);
code assignments: train D 5,639 / dev 2,677 / test 2,842 lines (codes lowercase, e.g. `q62.11`, `s22.49xa`); X rows carry the
evidence term per code. **The zip does not ship the CIE-10-ES code inventory / descriptions** — those are the separate CodiEsp
"codes" release on Zenodo (to fetch; the D inventory with Spanish and English descriptions) — and nothing in it is MIMIC.

## 3. The screen (the DT-005 record's stages and thresholds, unchanged; `scripts/dt005/README.md`)

- **Stage A (CPU).** Data card; splits as released; a gold-free Spanish retriever over the CIE-10-ES descriptions + train-set
  kNN (TF-IDF, Spanish stop list, fitted on train only); the frozen K rule (smallest K ∈ {20, 50, 100, 150, 200, 300} with ret-val
  macro recall ≥ 0.975) on a held-out slice of train; the simple reference = top-n of the ranking with n tuned on that slice; the
  ten-document inspection (the author, if any text is inspected).
- **Stage B (one GPU; teacher Qwen3-14B, the eval's decoding, YaRN by prompt length).** 50 dev inputs rendered with the shortlist;
  teacher and untrained-student traces; `pack_screen` / `screen_events` / `screen_native`; the **competence gate**: teacher micro-F1
  ≥ 0.8 × the simple reference **and** teacher − untrained student ≥ +0.03 (both = adequate; one = conditional; none = stop, as
  EURLEX stopped). Event reliability: ≥ 45 / 50 scoreable, ≥ 20 / 50 with a P2C event, the 40-event extraction audit ≥ 36 / 40
  (the author labels; the AI draft separate).
- **Stage C (one GPU).** Trace-site ranking (`--event-mode char`), contrast sets, the calibration assay on fresh inputs at k = 8 / 40
  / 100 → the four CALIBRATED bands; `char_lock` for the task; gate-2 confirmation on fresh inputs. **Here the §1 quantities are read
  and the side is declared** — before any training.
- **Pilot (if calibrated and competent).** The DT-005 three-arm pilot (CoT-KD / MISTILL / matched RandHeads, two seeds, the clinical
  λ selection rule), the pilot thresholds of `PLAN/locks/DT-005-THRESHOLDS.json`, the §1 prediction read against it.
- **Evidence-follow rate up front (Stage B, descriptive).** On the 50 inputs: of the codes a model emits, the share whose CodiEsp-X
  span is quoted or paraphrased in its reasoning (a string-overlap rule frozen before reading) — teacher and untrained student — so
  that step 3 knows whether this task would sit on the same floor. **The rule, frozen 2026-10-30 ≈ 01:10 before any read.** Unit = an
  (input, gold D code) pair whose code the model emits in its final answer (case-insensitive, after the ICD parser). Its evidence = the
  `devX.tsv` rows of that document and code (DIAGNOSTICO rows only; a row may carry several offset spans, each span's text is one
  evidence string). Normalisation on both sides: case-fold, strip accents (NFKD, drop combining marks), collapse whitespace. The
  reasoning = the trace before `</think>` (the whole trace if unclosed). **Quoted** = at least one normalised evidence string of
  length ≥ 4 occurs verbatim in the normalised reasoning. **Paraphrased** = not quoted, and for at least one evidence string ≥ 0.6 of its
  content tokens (alphabetic tokens of ≥ 4 characters after removing the Spanish stop list of the Stage A retriever) occur in the
  reasoning's token set. Reported per model: quoted / (quoted + paraphrased) / neither over the emitted gold codes, with a 95 %
  input-clustered percentile bootstrap (10,000, seed 0); and two controls — the same rates over the gold codes the model did **not** emit
  (evidence-mention without emission), and over the emitted non-gold codes paired with a random other document's evidence of the same
  code where one exists (a chance level). No threshold is attached: the number is descriptive, read beside the clinical students'
  follow rates only by direction. Reader: `scripts/dt005/codiesp/evidence_follow.py` (to be written to this rule; CPU).

## 4. Adapter decisions (the author's call; the assistant's recommendation first)

1. **Events: the clinical ICD extractor** (`src/mistill/events.py`; `CODE_RE` after uppercasing; P2C = the first differing character
   against an earlier-named sibling of the same 3-character category; P2 ↔ P2C donors) — CIE-10-ES has the ICD-10-CM structure, so
   this is the closest replication and reuses the paper's event definition verbatim. Alternative: the label-set extractor (EURLEX's),
   which would make CodiEsp a fourth label-set task instead of a second clinical one.
2. **Adapter: a new `tasks/codiesp.py`** built on `tasks/icd.py` plus the hooks the DT-005 scripts call (`degenerate`, `aggregate`,
   `.cfg`, a dict-returning `score_example`), a new prompt (English instructions, the Spanish case text, a `CÓDIGOS` header that
   `buckets.py` can parse) — `prompts.py` and the clinical regression test untouched.
3. **Inventory and shortlist:** CIE-10-ES codes with the release's Spanish descriptions; per-document shortlist = retriever top-K
   plus category completion (siblings of the top-N), as the clinical shortlist did (K ≈ 1000 + siblings ≈ 30k tokens there; here
   sized by the K rule and the prompt budget, YaRN accordingly).
4. **Text: the Spanish originals** (the author's choice in the direction memo; the English translation is a *second* arm only if
   the Spanish teacher fails the gate — then the gate is re-run on `text_files_en` before giving up, and the language is reported as
   the reason).
5. **Teacher:** Qwen3-14B (the paper's teacher; its Spanish is the competence question the gate asks). If it fails the gate, no
   larger teacher is substituted silently — reported as EURLEX was.
6. **Hard-coded task lists to extend** (from the inventory): `render_screen.py` choices and reader, `screen_native.py` readers,
   `char_lock.py` TASKS, the `case` blocks in `gate1_teacher.sbatch` / `gate2_confirm.sbatch`, `event_audit_sheet_a1.py`'s branch.

## 5. Status log

- 2026-10-29 06:40: prediction locked (§1) from SPLIT.json before any CodiEsp output; data downloaded to AICR `data/codiesp/raw`
  (sha256 in the LOGBOOK); the DT-005 pipeline inventoried (stamp `review simulation/` note to follow); design choices §4 to the author.
- 2026-10-29 07:05–08:30: adapter + Stage A built (an implementation agent on branch `dt006-codiesp`, reviewed and fast-forwarded into
  main at a3e9a91; `src/mistill/tasks/codiesp.py`, `scripts/dt005/codiesp/`, `tests/test_task_codiesp.py` 9 tests, codiesp branches in
  `render_screen.py` / `screen_native.py` / `char_lock.py` / the two gate sbatch files; `dt005_stageb.sbatch` gained a `YARN` env,
  dc7334f). Stage A on AICR cpu (`envs/dt005_cpu` for the retriever): inventory 2,557 codes (train / dev / test 1,767 / 1,158 / 1,143
  unique; 790 never in train; 983 categories; 0 without a Spanish description); data card — 11.3 codes per doc (train), Spanish text
  p50 ≈ 600 Qwen3 tokens, max 2,155; every (doc, code) has an X evidence row; **17.8 % of dev gold rows are codes unseen in train**.
  Retriever (word + char TF-IDF, 400-doc fit, ret_val = 100 held-out train docs): macro recall @100 / 200 / 300 / 500 = 0.79 / 0.87 /
  0.92 / **0.95**; the unseen-in-train stratum 0.76 @300; **the EURLEX K rule (≥ 0.975) is met by no K ≤ 500** (`chosen_K: null`);
  simple reference = top-11, micro-F1 **0.348** on ret_val. **Amendment A (pre-registered here before any teacher output):** the
  shortlist is **K = 500 + category completion of the top-50** (≈ 560 codes, mean prompt ≈ 12.5k tokens; the clinical shortlist was
  ≈ 1,200 codes / 30k tokens), with the retrieval ceiling stated (≈ 0.95 macro on ret_val; 0.944 @500 on the dev pool) — a gold code
  outside the shortlist cannot be produced by any model, so the teacher's micro-F1 is read against the same-shortlist reference and the
  ceiling is reported beside it. YaRN 2.0 for teacher and student (12.5k prompt + 16k generation exceeds the 32k native window).
  Batches rendered from the dev pool: b0 = 50 (offset 0), b1 = 80 (offset 50), conf = 100 (offset 130); Stage B for b0 submitted on
  AICR rtx-devel (`CODIESP_INVENTORY` set so the locked `pack_screen.py` filters to the inventory). Outputs under `$A/DT-005/codiesp/`
  (the gates hard-code `$A/DT-005/$T`; Stage A files under `$A/DT-006/codiesp/`). The agent's open items: gate 2's `ds` guess and lock
  file name need two one-line edits before any gate-2 run (approved in principle, to be made then); the ten rendered prompts for
  inspection are at `$A/DT-006/codiesp/inspect10_prompts.txt` (the author's eyes only).
- 2026-10-29 17:02 (read 19:15): **Stage B b0 done (AICR rtx-devel 1583676, 16 min 52 s; teacher 50 / 50 valid, 0 cap hits, mean 2,537
  generated tokens; untrained student 50 / 50 valid, 0 cap hits). Competence gate = CONDITIONAL.** `screen_native` (`$A/DT-005/codiesp/
  NATIVE_b0.json`): teacher micro-F1 **0.267** [0.218, 0.317]; untrained Qwen3-4B **0.175** [0.139, 0.214]; teacher − student **+0.092**
  [+0.032, +0.152] → the gap floor (≥ +0.03) **met**; teacher − 0.8 × reference **−0.003** [−0.053, +0.049] → the reference floor **not met**
  (by 0.003, interval straddling 0). Reference = the retriever's top-11: 0.348 on ret_val (the frozen number) and **0.337 on the b0 docs
  themselves** (same shortlist; 0.8 × = 0.270 vs the teacher's 0.267 — the same reading either way); shortlist ceiling on b0 = 490 / 523
  gold codes (0.937). Events (`EVENTS_b0.json`, teacher traces): 50 / 50 scoreable, **47 / 50 with a P2C event**, 1,525 P2C (all
  siblings), 2,795 P2, 13 bad-tokenization items — the reliability floors (≥ 45, ≥ 20) met. **Reading, per the pre-registered rule
  (one floor = conditional): the screen continues to Stage C with the reference shortfall reported beside every CodiEsp number; the
  Spanish-text decision stands (the English-MT arm is the fallback only on a failed gate, and this is not a failed gate).** The one
  number that would make CodiEsp a *replication* of the clinical story — the teacher adding over the simple reference — is absent here
  (teacher 0.267 vs 0.337; on MIMIC the teacher cleared the reference by a wide margin), so any CodiEsp pilot outcome is read with that
  weaker teacher stated first. Still to do before Stage C: the 40-event extraction audit (`$A/DT-005/codiesp/audit_b0_trace/
  audit_sheet.{csv,md}`, built 19:3x — **the author labels; ≥ 36 / 40**), and the descriptive evidence-follow rate on CodiEsp-X spans
  (the string-overlap rule to be frozen in this file before it is read).
- 2026-10-29 21:55: **the 40-event extraction audit PASSES — 40 / 40 `y` by the author, 40 / 40 `y` by a second rater** (the author's
  own read — provenance confirmed by the author 2026-10-29 22:15, no tool draft involved — `audit_b0_trace/labels.author.csv` → merged `audit_sheet.author.csv` sha256 2b79342b…; the second rater's `labels.rater2.csv` →
  `audit_sheet.rater2.csv` 86b6513e…; the merge keeps every evidence column byte-identical and validates values; the assistant read
  counts and notes only, no case text). Flagged by the author before merging: row 30's relation printed `?` (both codes K62; K62.9 not
  checked against the inventory), row 16 samples a later mention of X (X first named just before Y), rows 26 / 34 clinically wrong codes
  with a correct extraction. Semantic status (reported, not gated), author | rater 2: verified_rejection 6 | 3, enumeration 15 | 11,
  different_purpose 5 | 5, unclear 14 | 21; agreement 31 / 40 (all 9 disagreements involve `unclear`; verified_rejection vs unclear 3,
  enumeration vs unclear 6). **A category outside the form:** in 8 rows (author's notes: 2, 6, 13, 17, 22, 27, 28, 38) the reasoning weighs
  the pair and settles on **Y**, the earlier-named code — labelled `unclear` by the form's definition, counted separately here: the P2C
  event is a correctly extracted *reversal* in those rows (the earlier candidate wins), so CodiEsp's P2C population mixes rejection and
  reversal at a rate the clinical audit did not report (to be checked against the clinical sheet's notes before any comparison). Event
  reliability is therefore met on all three floors (50 / 50, 47 / 50, 40 / 40); the gate stays **conditional** on the reference floor alone.
- 2026-10-30 ≈ 01:20: **Stage C submitted** — the teacher's traces on b1 (80 dev inputs, `ROLES=TR`, YaRN 2.0; AICR rtx-devel 1588595, queued
  behind the A1-FC arms) → gate 1 (`gate1_teacher.sbatch TASK=codiesp`: the trace-site ranking on b0 through `null_view.py`, the calibration on
  b1 at k = 8 / 40 against count-matched random and bottom heads with the all-heads ceiling, the read-back; AICR b200-devel 1588596,
  `afterok` on 1588595). Reads only through the locked readers (`char_lock.py --tasks codiesp`); the §1 quantities and the side are
  declared from gate 1's outputs before any pilot. The evidence-follow reader (§3's frozen rule) runs on the b0 traces on cpu meanwhile.
- 2026-10-30 ≈ 01:50: **evidence-follow rate read (descriptive; §3's frozen rule; `scripts/dt005/codiesp/evidence_follow.py` 3167189;
  `$A/DT-006/codiesp/EVFOLLOW_{TR,ST}-b0.json`).** Of the gold codes a model emits, the share whose CodiEsp-X evidence is quoted in its
  reasoning (quoted-or-paraphrased in brackets' second number): **teacher 0.612 [0.487, 0.726] (0.684)** over 98 pairs / 40 inputs;
  **untrained Qwen3-4B 0.475 [0.327, 0.623] (0.557)** over 61 pairs / 37 inputs. Controls — gold codes *not* emitted: teacher 0.334
  (0.365) over 425 pairs, student 0.299 (0.320) over 462; emitted non-gold codes against a random other document's evidence of the same
  code (chance): teacher 0.205 (0.397) over 73, student 0.214 (0.268) over 56. Reading: when the teacher produces a gold code its
  evidence term is in its reasoning about twice as often as when it does not (0.61 vs 0.33) and three times the chance level; the
  untrained student shows the same ordering at a lower level (0.48 vs 0.30 vs 0.21). The direction matches the clinical picture (the
  teacher uses the evidence more than the untrained student); the quantity is not the A1 follow-flip rate and is not compared to it
  numerically. Caveat stated now: the evidence strings are short clinical terms that a model may restate from the note without using
  them as evidence — the unemitted-gold control (0.30–0.33) is that base rate.
- 2026-10-30 ≈ 02:05: **Stage C, first half done** — the b1 teacher traces (1588595) completed in 12 min 18 s (80 examples, `EVENTS_b1.json`, `DT005_STAGEB_DONE codiesp b1`); gate 1 (1588596) pending on b200-devel by priority. Nothing read.
- 2026-10-30 ≈ 03:45: **gate 1 CALIBRATED; the §1 quantities read; CodiEsp-D is on the CLINICAL side — the prediction is declared before any pilot.** Gate 1 (AICR b200-devel 1588596, 1 h 14 min, commit 3b21e50; `DT005_GATE1_DONE codiesp`): the teacher's own P2C contrast heads ranked on b0 through `null_view.py` (raw-vs-NULL Spearman −0.045, top-40 overlap 4 / 40 — the NULL view changes the ranking as intended), the calibration on the disjoint b1 (80 inputs, 75 evaluable; 1,337 P2C events, 1,005 evaluable ≥ 1 nat; ceiling |all − clean| median 0.0, max 0.0): **ranked − random recovery at k = 40 +0.815 [+0.767, +0.866], 75 / 75 inputs, halves +0.799 / +0.831** (ranked +0.841 [+0.794, +0.888], random +0.025, bottom −0.193); k = 8: +0.734 [+0.683, +0.789], 75 / 75; necessity at k = 40 +1.052 [+0.859, +1.314]; the read-back: P2C-top mass on the earlier namings 0.0783 vs random 0.0275, top − random higher on 76 / 76 inputs. `char_lock.py --tasks codiesp` (cpu 1590569): **CALIBRATED** on all four bands → `$A/DT-005/CHAR_LOCK_codiesp.json` (sha256 ceadf3f8… at f4dc79b; re-issued after the approved gate-2 edits, see the next entry). **The four locked quantities** (`scripts/dt006/codiesp_split_quants.py` f4dc79b, split_read.py's readers on HD-assess-b1 / HD-rank-b0; `$A/DT-006/codiesp/SPLIT_QUANTS.json` sha256 566c7525…): teacher own-top-40 recovery median **0.849** (≥ 0.60 ✓); median event range **7.36 nats** (≤ 9 ✓; per-input means as in SPLIT.json — the per-event median is 4.81); top-40 share of positive contrast importance **0.601** (≥ 0.56 ✓); n80 **131** (≤ 144 ✓) → all four hold → **clinical side**. Beside the clinical values (0.84 / 6.1 / 0.60 / 126) CodiEsp-D is indistinguishable from the paper's task on every quantity. The fifth, secondary quantity (the untrained student's own top-40 recovery) needs a student knock-in that gate 1 does not produce; it is read when the pilot's pools are built. **Declared now, per §1: the prediction is MISTILL > matched RandHeads on own-heads P2C recovery at k = 40 (median ≥ +0.015, both seed pairs positive) in the three-arm pilot.** The confound stands as written: a positive here is a replication on the same domain and discriminates nothing between concentration and domain; the informative outcome would be a null. Next in the screen: gate 2 (the teacher on the 100 fresh `conf` inputs; `gate2_confirm.sbatch TASK=codiesp` after the two approved one-line edits), then the pilot — training cells, the author's go.
- 2026-10-30 ≈ 04:05: lock re-issued at c5a5dbd after the two approved gate-2 edits (85c7996: own lock file, DS passed to the check, YaRN 2.0 for the fresh traces; sha256 3e7560cc…, verdict unchanged); **gate 2 submitted** (AICR b200-devel 1590583, 4-h wall, 146 pending). Nothing read.
- 2026-10-30 ≈ 05:05: 1590583 ran EMPTY (a launcher bug in the YaRN pass-through: the Stage B traces never ran; the 0-input read-back files removed; LOGBOOK 05:05). Fix 3b29ef2; lock re-issued at it (8a77dbac…); **gate 2 resubmitted as 1590875** (b200-devel, 131 ahead). Nothing read.
- 2026-10-30 ≈ 05:50: 1590875 also empty — vLLM cannot start on the B200 without `ninja` on PATH (the known B200 limitation; vLLM generation belongs on rtx-devel, where the b1 traces ran). Empty outputs removed, no code change, lock unchanged; **gate 2 resubmitted on rtx-devel as 1591267** (154 ahead). Nothing read.
- 2026-10-30 ≈ 07:15: **gate 2 CONFIRMED** on the 100 fresh `conf` inputs (1591267, 1 h 44 min; `CONF_VERDICT.md`): ranked − random P2C recovery at k = 40 **+0.841 [+0.802, +0.883]**, 92 / 92 inputs, halves +0.813 / +0.869, ceiling 0.0, 76 % of events evaluable; k = 8 +0.726, k = 100 ranked 0.886; necessity +0.959; read-back specific on the earlier-namings line (above random / bottom-40 / P2-top on 92 / 92 each). **Native on conf (teacher only):** micro-F1 0.300 [0.267, 0.333] vs reference 0.355; teacher − 0.8 × ref +0.016 [−0.023, +0.056] → the reference floor is met on the fresh inputs (b0's shortfall of 0.003 does not recur); the Stage B gate stays CONDITIONAL as read on b0, with this beside it. Stage C is complete; the §1 side (clinical) and the prediction stand as declared at 03:45. **Next: the three-arm pilot — training cells, the author's go** (costed in the reading).
- 2026-10-30 ≈ 12:10: **the pilot code merged (§7) and the preparation queued** — AICR cpu 1592829 (held-out train lists + the train500 render), rtx-devel 1592830 (teacher traces, targets, no-event list, the student's own b0 ranking, pools; afterok on the cpu stage, afterany on the transfer gens 1592716 / 1592717). The §6 transfer gens are running (first arm 16 min, 100 / 100). Before any cell: a one-cell throughput smoke, the lock, the author's THRESHOLDS.json (proposal `PLAN/locks/DT-006-CODIESP-THRESHOLDS.proposed.json`).
- 2026-10-30 ≈ 13:00: **THRESHOLDS fixed by the author's approval** (`PLAN/locks/DT-006-CODIESP-THRESHOLDS.json` = `$A/DT-006/codiesp/pilot/THRESHOLDS.json`, sha256 80f2b9e6…; no pilot output existed). The train500 re-render verified at k 500 (0.938 gold-in-candidates). Next, in order: prep 1592837 → one-cell smoke → lock → six cells → evals → `codiesp_pilot_compare.py`.
- 2026-10-30 ≈ 17:40: **transfer gens 14 / 16 done** (RandHeads λ 0.3 s1 / s2 weights Explorer-only → pull 1599070 → 1599080); **mech half submitted** (1599076–1599079). **Prep 1592837 incomplete: the mech target pass failed (`KeyError: 'locus'`)** — amendment: `tasks/codiesp.py` `loss_phases=("P2",)` (7a5f51c; no locus sets exist for this teacher; the pilot's `--phases p2` unchanged; extraction / readers untouched, the gate outputs stand); prep resubmitted 1599075 (`targets pools summary`). Yield so far: 496 / 500 usable traces, first-mention P2C in 465 items (14,606 events).
- 2026-10-30 ≈ 22:15: **prep DONE** (496 / 500 usable; P2C in 465; no-event 0); transfer mech 9 / 10 done, guarded read 1602561 chained on the last arm; **pilot smoke 1602562 + lock 1602563 queued, the six cells (1602564 / 66 rtx-devel arrays; 1602568 / 71 / 73 / 75 rtx-batch chains) gated afterok on both, evals chained.** Nothing read.
- 2026-10-31 ≈ 02:40: **§6 TRANSFER READ — task (C): bf16 MISTILL − CoT-KD micro-F1 −0.006 [−0.024, +0.012]; vs RandHeads −0.002; fp32 pair +0.014 [−0.008, +0.035]; MECHANISM POSITIVE: own-heads P2C recovery on CodiEsp +0.063 [+0.037, +0.089] over CoT-KD (56 / 18), +0.048 [+0.014, +0.082] over RandHeads; not attributable by the rule (no task gain). All bf16 arms at the untrained 0.20 micro-F1, the fp32 arms 0.25–0.28.** Pilot: CoT-KD cells trained; the four attention cells OOM'd on one RTX → amendment (two-GPU split, 2,400-s segments; launcher 8a5773e; lock re-issued 1604794), resubmitted 1604795 / 97 (rtx-devel) and 1604799 / 801 (rtx-batch), evals chained. Reading `review simulation/dt006_transfer_reading_2026-10-31.md`.
- 2026-10-31 ≈ 03:15: transfer mirror verified; CoT-KD evals complete; **attention cells on two GPUs: mech s0 healthy at step 65 (rtx-devel); mech s1 OOM on device 1 at step ≈ 58, randheads s1 died at step 1 on an escaped `CaptureDone` in the checkpoint recompute path (rtx-batch) → reported to the author, not resubmitted (B200 single-GPU vs 4-GPU split vs debug).**
- 2026-10-31 ≈ 10:15: **MISTILL s0 trained (2 GPUs; CE 0.58 → 0.46, KL 0.33 → 0.19, P2 attn 0.29 → 0.25, no NaN)**, eval resubmitted; RandHeads s0 failed ×3 on the escaped `CaptureDone` (the random pool under the split, every seed) → the attention cells' layout awaits the author.
- 2026-10-31 ≈ 10:45: **the author: "B200, one GPU per cell, no split" → all six cells resubmitted on b200-devel (1607307 / 09 / 11 / 13 / 15 / 17), evals chained afterany (1607308 / 10 / 12 / 14 / 16 / 18); the RTX runs set aside as `.rtx` (descriptive only).**
- 2026-10-31 ≈ 11:50: **§6b submitted** — k = 8 read 1608759; test250 render 1608760; conf replication 1608761–1608763 (rtx-devel); fp32 mechanism half 1608764–1608766 (rtx-batch); test250 gens 1608767–1608769 (rtx-batch, after the render). Nothing read.
- 2026-10-31 ≈ 13:40: **§6c submitted** — language: 1609076 → 1609077 → 1609078–80 (+ gens 1609081–83); task family: musique 1609084–88, bigcodebench 1609089–92; family: smoke 1609093 → 1609094–96. Code merged f3fb202. Nothing read.
- 2026-10-31 ≈ 15:00: **the B200 failures diagnosed — the in-process leak (≈ 5.4 GiB / step for the random pool, ≈ 1.1 for MISTILL's), not per-step capacity.** MISTILL s0 / s1 trained (one OOM at ≈ step 107 each, exact resume from the step-100 checkpoint, final/ present); the RandHeads cells relaunched as 420-s segment chains on single B200s (1609456 → 1609457, 1609458 → 1609459). A detection-only watcher (`scripts/dt006/watch/`, AICR 1609460) now covers every job of this session (the author's request).
- 2026-10-31 ≈ 16:35: **§6c task-family resubmitted** — the first nine jobs (musique 1609084–88 failed in 1 s; bigcodebench 1609089–92 cancelled pending) checked for a PACK.json neither task writes; the pre-flight now counts the traces the steps read (00a92f8); inputs complete. musique 1610833–1610837, bigcodebench 1610838–1610841 (rtx-batch, 8-h wall). DT-004's six HD-S lock files match. Nothing read.
- 2026-10-31 ≈ 16:50: **read order fixed before any §6b output** — the transfer reader computes all three groups from whatever files exist, so the conf reads (`TRANSFER_RESULT_conf_k40` / `_conf_k8`) run only when BOTH the conf replication (10 arms) and the fp32 mechanism half (6 arms) are complete — never a partial fp32 seed set in a file; the fp32 b1 reads then go to new names (`TRANSFER_RESULT_b1_k40_fp32`, `_b1_k8_fp32`), the §6 file untouched. The reader stays as it is (the pilot's ARTIFACTS.lock hashes it): its markdown mechanism header says "on b1" for every knock-in batch; the JSON `causal_tag` is authoritative and the reading labels the batch. Pilot: the five finished cells' trajectories checked (no non-finite value; CE 0.53 → 0.46 in all; P2 MISTILL 0.66 → 0.25, RandHeads 1.24 → 0.53; MISTILL's replayed step 105 within 2e-4; probes held at steps 50 / 100).
- 2026-10-31 ≈ 16:55: test250 generations run ≈ 43 min per arm (250 docs; the teacher ≈ 47), so the six-arm jobs gtB / gtC will hit their 4-h wall after ≈ 5 arms and gtA is borderline → continuations queued `afterany` on each, same arms and steps (the generator skips finished examples; per-example seeds make the resumed sampling identical): 1610910 (after 1608767), 1610911 (after 1608768), 1610912 (after 1608769). The originals' TIMEOUTs are not acked (an ack would hide a real crash). The fp32 mech jobs fit (≈ 27 min rank per arm, done ≈ 19:00). The two capped rtx-devel heads (TR-conf_en 1609077, SmolLM3 smoke 1609093) may now start on rtx-devel or rtx-batch (same GPU model).
- 2026-10-31 ≈ 17:00: **SmolLM3 axis re-batched before it started** — STEPS "gen mech mechconf" costs ≈ 100 min per arm, so the 3- / 4-arm jobs 1609094 / 1609095 would have hit the 4-h default wall; cancelled while pending (acked) and resubmitted as 1610921 (mech s0, s1), 1610922 (mech s2, bf16 CoT-KD s0), 1610923 (fp32 CoT-KD s0, s1), 1610924 (RandHeads t1 s0), rtx-batch, 8-h wall, still `afterok` on the smoke 1609093; 1609096 (base mechconf) unchanged. The watcher gains a READY `smol_smoke` (the smoke's CAUSAL-b1 + 100 GEN-conf records) so the token-mode events are checked by content before the dependents reach their mech step (their gen step comes first). No arm, step or flag changed.
- 2026-10-31 ≈ 17:35: `TR-conf_en` done (rtx-devel, 15 min, 100 / 100 records + events) → the conf_en mechconf jobs 1609078–80 eligible; the pilot's RandHeads s1 chain running since 17:13 (<node>); evals 4 / 6 verified, the last two (1609457 / 1609459) opened to rtx-devel + rtx-batch. Watcher: never-eligible cancels are now looked up by id (e019d8f; restarted as 1609465). Nothing read.
- 2026-10-31 ≈ 18:00: **§6b conf replication inputs complete** (READY 17:58; mcC done). Coverage only, no recovery value opened: all 10 arms knocked in on 100 / 100 conf documents; P2C 1,894 events, 91–92 evaluable inputs per arm, 0 without a donor; P2 3,900 events, 100 evaluable. The read waits for the fp32 half (the 16:50 order). Started: conf_en mechconf 1609078–80, musique 1610833, the pilot's RandHeads s0 eval 1609457 (rtx-devel <node>).
- 2026-10-31 ≈ 18:15: **SmolLM3 smoke verified by content (counts only)** — 1609093 exit 0 in 53 min. Token-mode events on b0 (the teacher's traces) vs base-Qwen3-4B's char mode on the same 50 notes: P2C 1,593 vs 1,525 (equal in 37 / 50 notes, token ≥ char everywhere, max +13), P1 861 vs 848, NULL 1,000 vs 1,000, P2 1,669 vs 2,795 (P2 is the reference kind only); contrast calibration PASS (NULL halves 0 / 0); the ranking covers all 576 = 36 × 16 heads per kind; b1 knock-in 80 / 80, 76 evaluable (Qwen 75), 1,425 P2C events, none without a donor. Task side: answer-valid 0.44, 56 / 100 degenerate generations for the untrained base (descriptive by §6c item 1; the mech half is teacher-forced). The dependents proceed as queued (1609096 running; 1610921–24 pending).
- 2026-10-31 ≈ 18:25: **§6b reads 1–3 chained** — `scripts/dt006/reads_6b_conf_fp32.sh` (32f7b11 + coverage guard 9069380; tested on a fake tree: a missing file, a short summary and full coverage) submitted as cpu job 1611724 `afterok` on the three fp32 jobs 1608764–66. It refuses unless all 16 arms have CAUSAL-conf / CAUSAL-b1 with `inputs_run` = the batch (100 / 80) and 100 GEN-conf records, never overwrites, never writes the §6 file; outputs `TRANSFER_RESULT_{conf_k40, conf_k8, b1_k40_fp32, b1_k8_fp32}`. Watcher READY `6b_reads_out` wakes the session when all four exist. test250 (read 4) follows after its generations and the teacher's native read.
- 2026-10-31 ≈ 18:35: the conf_en generations are complete for all 16 arms (READY 18:18) → the task-half reads as one guarded script, `scripts/dt006/reads_task_batch.sh` (ed67906; the plan's two steps: the teacher's native read `screen_native.py` teacher only → `NATIVE_<tag>.json`, then the frozen transfer reader's task half `--gen-tag <tag>`, no `--mech` → `TRANSFER_RESULT_<tag>`; refuses `conf`, short teacher or arm records; never overwrites): conf_en cpu 1611807 (now, descriptive by §6c item 3); test250 cpu 1611808 `afterok` on the continuations 1610910–12 (§6b item 4). Watcher READY on both outputs.
- 2026-10-31 ≈ 18:40: **pilot training complete** (RandHeads s1 chain done 18:28, trajectory healthy: CE 0.53 → 0.47, P2 1.23 → 0.55, peak 71 %, no replay, probes held); evals 4 / 6 verified. **conf_en task half read (descriptive)**: `TRANSFER_RESULT_conf_en` — bf16 MISTILL − CoT-KD +0.011 [−0.010, +0.031], vs RandHeads −0.005 [−0.026, +0.016], fp32 +0.012 [−0.005, +0.030]; teacher 0.326, reference 0.355.
- 2026-10-31 ≈ 18:55: **§6c reads chained** — `scripts/dt006/reads_6c_xtask.sh` (c512594; synthetic test: a short arm refuses, full coverage reads, a rerun never overwrites), one cpu job per axis `afterok` on that axis's live jobs: musique 1611988, bigcodebench 1611989, conf_en 1611990, smol_b1 1611991, smol_conf 1611992 → `XTASK_<axis>{,_k8}`. Coverage guard: every arm the axis ran has `inputs_run` = the batch (102 / 80 / 100 / 80 / 100). The first MuSiQue jobs (1610833 / 34) finished at attr = 90 / 102, which is the inherent coverage: the 12 other `mq_rank` questions carry no teacher event ("no events, skipping"), the identical 90 as DT-004's own HD-S; programming b02 likewise 97 / 100 in DT-005 → the watcher's ALERT was a false alarm; its xtask check now uses those reference counts (3be1c37; restarted as 1611454).
- 2026-10-31 ≈ 19:00: **§6c item 2a READ — MuSiQue: DETECTED at k = 40** (`XTASK_musique` f23bbe9c…, cpu 1611988; 10 arms × 102 inputs, 66 evaluable): own-heads final-site P2 recovery, bf16 MISTILL − CoT-KD +0.033 [+0.017, +0.049], median +0.024, 51 / 15, sign p 1e-5; − RandHeads +0.039 [+0.014, +0.067], 48 / 18; arm medians MISTILL 0.36–0.37, CoT-KD 0.30–0.32, RandHeads 0.32–0.33, untrained 0.28. k = 8 (`_k8` 6b2e335d…): no difference (−0.005 [−0.014, +0.003]; every arm ≈ 0.04) — not top-heavy. The plan's prior was uncertain.
- 2026-10-31 ≈ 19:10: **§6b reads 1–3 READ** (cpu 1611724, coverage: all 16 arms ran the whole conf and b1 batches). (1) **Replicated on conf**: bf16 MISTILL − CoT-KD own-heads P2C recovery at k = 40 +0.069 [+0.050, +0.087], median +0.083, 76 / 15 of 91, sign p 5e-11 (`_conf_k40` 94cb0b1d…); − RandHeads +0.064 [+0.037, +0.093], 63 / 28. (2) **Top-heavy at k = 8 on both batches**: b1 +0.099 [+0.074, +0.123] (63 / 11; `_b1_k8` 9e268707… = `_b1_k8_fp32` e6290c26… on the bf16 / RandHeads rows), conf +0.117 [+0.096, +0.138] (82 / 9; `_conf_k8` 6348edf5…); − RandHeads +0.102 / +0.127. (3) **fp32 half: not detected at k = 40** — b1 +0.001 [−0.028, +0.027] (36 / 37; `_b1_k40_fp32` 2e8fe210…, its bf16 / RandHeads rows = the §6 file's), conf +0.011 [−0.009, +0.028] (59 / 32); **detected at k = 8** — b1 +0.082 [+0.062, +0.102] (65 / 8), conf +0.087 [+0.072, +0.103] (81 / 10). fp32 CoT-KD's own top-40 already recovers 0.84–0.90 (bf16 CoT-KD 0.80–0.85). Task half on conf identical to §6. §6 `TRANSFER_RESULT.json` unchanged (9ad7ee3a…). Pilot: RandHeads s0 eval verified (5 / 6).
- 2026-10-31 ≈ 20:15: **PILOT READ — not meaningful; the §1 prediction NOT met; acceptable on the task.** `codiesp_pilot_compare.py` from the export of the lock's code_commit 8a5773e (17 / 17 locked files; cpu 1612546; `PILOT_RESULT.json` ed5a16c6…). Own-heads P2C recovery on b1 (74 inputs, both seed pairs): MISTILL − CoT-KD median **−0.139** (min +0.03; bootstrap −0.126 [−0.151, −0.099]; 9 / 74 above; seeds −0.123 / −0.145); RandHeads − CoT-KD +0.043; MISTILL − RandHeads **−0.182** (min +0.015; 7 / 74). k = 8: −0.187 / +0.035 / −0.234. Raw knock-in gain MISTILL ≈ 1 nat below both. P2 (answer-line mentions, reference kind, 80 inputs): MISTILL − CoT-KD +0.042 at k = 40 (63 / 80), − RandHeads +0.060; at k = 8 −0.055 / −0.094. Task (conf, 100): micro-F1 CoT-KD 0.212 / 0.212, MISTILL 0.204 / 0.199, RandHeads 0.192 / 0.182 (untrained 0.199); MISTILL − CoT-KD −0.011 [−0.035, +0.014] ≥ −0.03 → acceptable. The 15:30 contingency is triggered (MISTILL − RandHeads ≤ 0): the layer-matched random control is pre-registered below before it runs.
- 2026-10-31 ≈ 20:25: **the layer-matched random control LAUNCHED** (pre-registered 9e13495; code 36bd396, synthetic tests pass locally and on AICR). Pool `pools_lm0/randheads_lm0.json` 08ec186d… (self-check PASS: P1 / P2 / P2C 40 heads on MISTILL's 15 / 14 / 14 layers, identical histograms and weight mass, overlap 0); `pilot/LM_LOCK.json` 7df33bb9… (22 code files, only `codiesp_transfer_read.py` differs from the pilot lock; the pilot lock by hash); the launcher's dry run passes both locks. Chains (b200-devel, one B200, SEG 420 s): s0 1612638 → eval 1612639, s1 1612640 → eval 1612641 (rtx-batch / rtx-devel, afterany); the read `codiesp_lm_compare.py` cpu 1612642 afterok on both evals → `pilot/LM_RESULT`. Watcher: both cells added (trajectory health), READY `lm_read_out`.
- 2026-10-31 ≈ 20:40: **§6c item 2b READ — programming: at the rule's edge** (`XTASK_bigcodebench` 6a62619f…, cpu 1611989; 10 arms × 80 b1 inputs, 40 evaluable): bf16 MISTILL − CoT-KD own-heads trace-site P2C recovery at k = 40 +0.008 [+0.0002, +0.016] — the interval clears 0 by 0.0002, so "detected" by the rule — but median +0.004, 22 / 18, sign p 0.64, Wilcoxon 0.13, per seed pair +0.018 / +0.002 / −0.005; MISTILL − RandHeads −0.023 [−0.037, −0.010] (10 / 30: RandHeads higher); medians all 0.30–0.34, the untrained 4B highest (0.340); k = 8 (`_k8` 37def4ab…): nothing (−0.001 [−0.005, +0.002]; every arm ≈ 0.09). Reported as negligible and not seed-consistent.
- 2026-10-31 ≈ 20:50: **§6c item 3 READ — language: DETECTED, the same as Spanish** (`XTASK_conf_en` 74796653…, cpu 1611990; 10 arms × 100 conf_en inputs, 92 evaluable): bf16 MISTILL − CoT-KD own-heads P2C recovery at k = 40 +0.071 [+0.044, +0.099], median +0.083, 68 / 24, sign p 5e-6, all three seed pairs positive (+0.084 / +0.073 / +0.068); − RandHeads +0.045 [+0.016, +0.075] (57 / 35; pairs +0.053 / +0.024 / +0.026); k = 8 (`_k8` 08fa07ef…) +0.100 [+0.074, +0.124] and − RandHeads +0.100 — top-heavy, as on conf (es: +0.069 at 40, +0.117 at 8). Medians at 40: MISTILL 0.89–0.91, CoT-KD 0.80–0.84, RandHeads 0.85–0.89, untrained 0.72. test250 continuations done (gtB 1610911, gtC 1610912: 6 arms ok each).
- 2026-10-31 ≈ 20:55: **§6b item 4 READ — test250: the fp32 primary NOT detected** (`TRANSFER_RESULT_test250` ffeb45e1…, `NATIVE_test250` a18262a3…; cpu 1611808; teacher + 16 arms × 250): fp32 MISTILL − fp32 CoT-KD micro-F1 +0.007 [−0.005, +0.019] (per pair +0.005 / +0.011 / +0.005) → the conf lean (+0.014) is bounded below ≈ 0.02, as the plan anticipated. Reported beside it: bf16 MISTILL − CoT-KD +0.014 [+0.002, +0.026] — interval above 0, below the meaningful +0.03, all three pairs positive (+0.005 / +0.015 / +0.021), per-input median 0, 118 / 102 (sign p 0.31); on conf it was −0.006 [−0.024, +0.012]; − RandHeads +0.013 [−0.001, +0.026] (not detected → not attributable). Arms: bf16 MISTILL 0.214–0.224, bf16 CoT-KD 0.199–0.209, RandHeads 0.200–0.218, fp32 MISTILL 0.243–0.249, fp32 CoT-KD 0.237–0.239, untrained 0.181; teacher 0.292, reference 0.367.
- 2026-10-31 ≈ 22:05: **§6c item 1 READ — SmolLM3 family: DETECTED at k = 40, large** (`XTASK_smol_b1` 5b558029…, `_smol_conf` 69874fea…; cpu 1611991 / 92; unpaired by design, 3 MISTILL seeds vs 1–2 comparison runs). b1: MISTILL − bf16 CoT-KD s0 +0.253 [+0.167, +0.341] (60 / 16), − fp32 CoT-KD +0.254 [+0.185, +0.321], − RandHeads t1 +0.293 [+0.195, +0.394]; conf: +0.245 [+0.162, +0.323] (73 / 18), +0.213, +0.147 [+0.061, +0.229]. Medians at k = 40: MISTILL 0.75–0.81, CoT-KD 0.51–0.60, RandHeads 0.52–0.55, untrained 0.44–0.49. k = 8 (`_k8` 6ad88ee5… / 38bf1391…): vs bf16 CoT-KD +0.202 / +0.242 (that run sits at the untrained level, 0.09–0.12), but vs fp32 CoT-KD −0.097 / −0.090 and vs RandHeads −0.051 / −0.119 — MISTILL s0 / s1 tie them (0.41–0.44 vs 0.39–0.44) and s2 is low (0.22–0.24). The layer-matched control's chains started 21:22 / 21:32 (<node>). §6c complete.
- 2026-10-31 ≈ 23:10: **the layer-matched control's two cells TRAINED, healthy** (1612638 / 1612640, 62 min each on <node>; 24 loss records, no replay, no non-finite value, CE 0.53 → 0.46, the pool's P2 term 1.66 → 0.34 / 0.35, peak 58 GiB, probes held; `pool_source` = the lm pool file, `pool_matches_draw` false as designed); their evals 1612639 / 1612641 running since 22:27 / 22:37 → the read 1612642. **Mirror** (cpu 1613378, `~/dt006_mirror.sbatch`): `DT-005/codiesp` 2,325 files and `DT-006/xtask` 15,660 files converged and equal on both sides, the spot hashes (`TRANSFER_RESULT_conf_k40`, `XTASK_smol_conf`, `PILOT_RESULT`) equal; `DT-006/codiesp` did not converge only because the lm evals were being written during it (every pending file under `pilot/eval/*lm0*`) → re-mirrored after the control's read.
- 2026-10-31 ≈ 23:45: **LAYER-MATCHED CONTROL READ — outcome (c): not the footprint** (`pilot/LM_RESULT.json` 7e686255…, cpu 1612642 under LM_LOCK; evals 1612639 / 1612641 complete, conf 100 / 100 each). Own-heads P2C recovery at k = 40 on b1 (74 inputs): MISTILL − LM median **−0.073** (bootstrap −0.068 [−0.101, −0.032]; 16 / 74; seeds −0.068 / −0.074); RandHeads(pool0) − LM **+0.111** (57 / 74); LM − CoT-KD −0.043 (22 / 74). So the pilot's RandHeads lead over MISTILL (−0.182) splits into the footprint (pool0 − LM ≈ 0.11) and the ranking (LM − MISTILL ≈ 0.07); both trained pools inside MISTILL's layers sit below CoT-KD (−0.139 / −0.043), the all-layer pool above it (+0.043). k = 8: MISTILL − LM −0.002, pool0 − LM +0.219, LM − CoT-KD −0.161. P2 at k = 40: MISTILL − LM −0.008, LM − CoT-KD +0.046. Task: LM 0.212 / 0.210 (CoT-KD 0.212). By the §1 confound statement the pilot's failed prediction is therefore an off-diagonal outcome not explained by the layer footprint.
- 2026-11-01 ≈ 00:50: **backups and mirrors VERIFIED.** Checkpoints (cpu 1614299, `~/dt006_pilot_backup.sbatch`): every scratch run with a final/ — the eight cells (CoT-KD, MISTILL, RandHeads, layer-matched × 2 seeds), the three RTX side runs and the smoke — pushed to Explorer `artifacts/DT-006/codiesp/pilot/runs_final/` and verified two-sided by a manifest hash of every file (12 / 12, 108 files, 96.7 GB). Artifacts (cpu 1614300): `DT-005/codiesp` 2,325 files, `DT-006/codiesp` 64,257 files / 3,435,114,601 bytes and `DT-006/xtask` 15,660 files equal on both sides, 0 pending; spot hashes `TRANSFER_RESULT_conf_k40`, `LM_RESULT`, `PILOT_RESULT` equal.
- 2026-11-03 ≈ 21:00 EST: **the zero-shot positives INTEGRATED into the paper** on the author's approval — stamp main def1484 (tag `iclr2027-discussion-20261103`): §4.4 one sentence, App. Q with Tables 61 (contrasts) and 62 (levels), R-D47–R-D51; numbers from `scripts/paper_numbers_dt006.py` (1604cb5: outcome-independent completeness checks beside the positive-only guard; values unchanged); anonymized release re-synced (75d36af, tag `iclr2027-revision`); presubmit 24 / 3 / 0. A review the author forwarded on 2026-11-02 was withdrawn by the author except for accuracy fixes that leave every claim as strong (stamp memo `reviews/results/DT-006-zero-shot-transfer.md`); its pre-registration amendment (3f5f734) was reverted (c11c77a) before any output.

## 6. Step 2b — the locked clinical checkpoints evaluated zero-shot on CodiEsp-D (pre-registered 2026-10-30 ≈ 10:30, before any output)

**The author's question (2026-10-30):** "do some independent task on MISTILL students and show they are better than CoT-KD students and
attribute that to the mechanism transfer". The cheapest honest form of it is already available: the 14 locked A1 checkpoints (the paper's
clinical students, trained on MIMIC-IV only) evaluated on CodiEsp-D **without any CodiEsp training** — a public Spanish clinical corpus
with the same code structure, a different language and a different prompt. Inference only; no training; nothing enters the paper unreviewed.

**Arms (fixed now).** bf16 MISTILL `Qwen3-4B__mech__s0–s2`; bf16 CoT-KD `Qwen3-4B__vanilla_bf16__s0–s2`; RandHeads pool 0 λ 0.3
`Qwen3-4B__mech_randheads_pool0_l0.3__s0–s2` (the A1 lock holds s0; s1 / s2 exist from DT-003 A2 and are added for a three-seed matched control);
fp32 MISTILL λ 0.01 `Qwen3-4B__mech_fp32_l0.01__s0–s2`; fp32 CoT-KD `Qwen3-4B__vanilla__s0–s2` (DT-000); the untrained `base-Qwen3-4B`
(descriptive); the teacher is the gate-2 `TR-conf` row (0.300 [0.267, 0.333]) and is not re-run. Inputs: the 100 fresh `conf` documents
(gate 2's batch; no student has seen them), the frozen Stage B decoding (temperature 0.6, top-p 0.95, top-k 20, thinking, 16,384-token cap,
YaRN 2.0 — the clinical students' convention), `vllm_generate.py` → `pack_screen.py` through the codiesp adapter, as the gate's own rows.

**Task primary (declared now).** bf16 MISTILL − bf16 CoT-KD pooled micro-F1 on `conf`, the three seed pairs averaged, with a 95 % input-
resampling percentile bootstrap (10,000, seed 0; inputs carry every arm); supporting: the per-input seed-averaged F1 difference's median,
the exact two-sided sign test, Wilcoxon. **Detected** = the interval above 0; **meaningful** = point ≥ +0.03 (the DT-005 pilot threshold).
**Secondary:** MISTILL − RandHeads (3 seed pairs; the matched-selection control) and fp32 MISTILL λ 0.01 − fp32 CoT-KD, same statistics;
every arm's micro-F1, validity, cap rate and mean predicted codes beside the teacher (0.300) and the reference top-11 (0.355) on the same
inputs; base-4B (its b0 value was 0.175) beside the trained arms = whether MIMIC training transfers to Spanish coding at all. **Validity
rule:** an arm with < 0.5 valid answers is excluded from every contrast (reported).

**Mechanism secondary (declared now; the attribution half).** Each student's OWN heads ranked on b0 (teacher-forced on the teacher's b0
traces, the NULL view, contrast at site trace — gate 1's protocol applied to the student) and the knock-in / necessity of that set at k = 8 / 40
on the disjoint b1 against count-matched random and bottom heads (`knockin_bins --no-attr`, `screen_causal_read`): own-heads P2C recovery at
k = 40, per input the mean over its evaluable events; bf16 MISTILL − bf16 CoT-KD on the common support of every seed pair, the input-bootstrap
mean, median, sign test; MISTILL − RandHeads likewise; base-4B as the reference (this is also the fifth, secondary split quantity of §1).
Arms for this half: the bf16 six, RandHeads s0–s2, base-4B (10 models; the fp32 arms only if the task primary is detected there).

**Attribution rule (declared now).** The task gain is attributed to the ranked-head transfer only if ALL of: the task primary is detected;
MISTILL − RandHeads is detected on the task; the mechanism primary (bf16 MISTILL − CoT-KD own-heads P2C recovery at k = 40) is detected.
Outcomes: **(A)** all three → "the mechanism transferred on MIMIC carries a task benefit to a public clinical corpus" — one reviewer
sentence drafted for the author, nothing entered; **(B)** task detected, attribution incomplete (RandHeads matches it or the mechanism
does not separate) → a transfer gain not attributable to ranking, reported as such; **(C)** task not detected → bounded; the mechanism half is
still read (whether the transferred mechanism engages on CodiEsp at all); **(D)** validity failure → inconclusive. **Prior, stated now:** on
MIMIC the same bf16 pair differed by +0.007 [−0.005, +0.019] in micro-F1 (not detected) and the fp32 pair by −0.013; zero-shot and
cross-lingual, the expected outcome is (C), and the informative read is the mechanism half. Reader: `scripts/dt006/codiesp_transfer_read.py`
(written with this section, before any output; tested on synthetic records); launcher `scripts/dt006/codiesp_transfer.sbatch` (STEPS gen |
mech). Outputs `$A/DT-006/codiesp/transfer/<arm>/`, the read `$A/DT-006/codiesp/TRANSFER_RESULT.{json,md}`. Cost ≈ 3 GPU-h (gen) + ≈ 10 GPU-h
(mech) on AICR rtx-devel. Order on rtx-devel: the gen jobs, the mech jobs, then the pilot's preparation (the pilot keeps the author's priority
on the training side; the 8B cells go to b200-devel).

## 7. Pilot implementation (written 2026-10-30 on branch `dt006-codiesp-pilot`, before any pilot output; synthetic tests only)

**Files (`scripts/dt006/`; every launcher follows the programming pilot's `scripts/dt005/pilot_*` with the codiesp task, YaRN 2.0 and char events;
rows in `scripts/dt005/README.md`).** `codiesp_pilot_rank_train.py` (the held-out lists, below) · `codiesp_pilot_prep.sbatch` (one rtx GPU: the
lists, the train batch render, the teacher's traces + pack + events, the logit / mech targets from gate 1's teacher sets, the no-event list, the
untrained 4B's own b0 ranking through the NULL view, the pools, a guarded `DT006_PILOT_PREP_DONE`) · `codiesp_pilot_train.sbatch` +
`codiesp_pilot_chain.sbatch` (one run / its exact-resume chain; the lock check at every segment) · `codiesp_pilot_eval.sbatch` (own heads on b0,
knock-in at k = 8 / 40 on b1, native generations on `conf`) · `codiesp_pilot_compare.py` (the frozen comparison; `pilot_compare.py`'s statistics
imported; `tests/test_codiesp_pilot_compare.py`) · `codiesp_pilot_lock.py` (`ARTIFACTS.lock.json` + `PILOT_LOCK.md`; `--reliability` optional).
Outputs under `$A/DT-006/codiesp/pilot/`; thresholds = `$A/DT-006/codiesp/pilot/THRESHOLDS.json` (the author's; the DT-005 keys with
`acceptable.microF1_change_min` −0.03 in place of `pass1_change_min`).

**The leakage fix.** The screen's retriever fits TF-IDF + kNN label voting on train documents; the dev batches were ranked by a fit on all 500
train documents, which is gold-free for a dev document but NOT for a train document (its nearest neighbour under the fit is itself, so its own
gold codes are voted into its shortlist). The 500 training prompts are therefore rendered from **held-out candidate lists**: five folds over the
frozen `split_dev_v1/order.json` train order — fold 0 = `ret_val` (order[:100]), whose frozen `ret_val_top500.jsonl` is reused verbatim; folds
1–4 = the next 100-document blocks, each ranked by a retriever fitted on the other 400 train documents with `retrieval_v1/config.json`'s
chosen parameters through `retriever.py`'s own functions → `retrieval_v1/train_heldout_top500.jsonl` (+ `fold`), the pool list, per-fold macro
recall @100 / 300 / 500 (descriptive: the retrieval ceiling of the training prompts, to be read beside the dev batches' 0.944 @500). The
render rule is the dev batches' (k 300 + category completion of the top-50, 3,000 document tokens, the per-example shuffle; split label
`train`) → `$D/data/codiesp/screen/train500`. Tested: no document is ranked by a fit that contains it; fold 0 equals ret_val verbatim.

**Checkpoint placement.** AICR `/work` is a 1 TB project quota (playbook rule 63): each run trains DIRECTLY into scratch,
`/scratch/$USER/mistill/codiesp_pilot/runs/<RUN>` (`RUNS_SCRATCH`; ≈ 45 GB optimizer state while training, the 16 GB `final/` after), and
`$A/DT-006/codiesp/pilot/runs/<RUN>` is a symlink to it, made by the train launcher on first use; every reader (eval, compare, lock) goes
through the artifacts path. Scratch is purged by mtime after 30 days: `final/` is backed up to Explorer once the evaluation has read it.

**Run names and recipe.** `Qwen3-4B__vanilla_ce__s{0,1}` (CoT-KD), `Qwen3-4B__mech_ce_l0.1__s{0,1}` (MISTILL), `Qwen3-4B__mech_ce_randheads_pool0_l0.1__s{0,1}`
(matched RandHeads; one pool, seed 0, frozen across seeds); ce = CodiEsp. λ = 0.1, the clinical recipe's selected bf16 value (§3 "the clinical λ
selection rule"), not re-tuned; lr 1e-5, global batch 8, warmup 0.05, 2 epochs, weight decay 0, bf16 params, thinking, `--yarn-factor 2.0
--event-mode char --terms attn,inter --write-norm znote --k 40 --phases p2`; the attention arms' student sets = `pilot/HD-S-Qwen3-4B-b0`
(the untrained 4B's own trace-site ranking on b0, the fifth §1 quantity's input). Evaluation per model (6 + base): own heads on b0, knock-in
k = 8 / 40 on b1, native on `conf` (100 fresh documents, where the teacher's 0.300 and the reference 0.355 exist — not b0). The comparison's
primary is MISTILL − CoT-KD own-heads P2C recovery at k = 40 (k = 8 the sensitivity in place of DT-005's 29); the §1 prediction is read from the
same table as `plan_s1_prediction_met` (MISTILL − RandHeads median ≥ +0.015, both seed pairs positive). Order on rtx-devel: the transfer jobs
(§6), then `codiesp_pilot_prep.sbatch`, the lock, the six chains (the author's go per cell), the seven evaluations, the comparison.

**Amendment 2026-10-30 17:40 (before any training output):** `src/mistill/tasks/codiesp.py` `loss_phases` changed from `("P1", "P2")` to `("P2",)` after the mech target pass of prep 1592837 raised `KeyError: 'locus'` — the adapter had copied the clinical spec, but this teacher has no locus sets, so the P1 phase cannot be targeted. The pilot's supervision (`--phases p2`: P2 + P2C events of site trace) is as pre-registered in §7; event extraction, the screen's readers and every gate output are unaffected.

**Amendment 2026-10-31 02:30 (before any attention-arm outcome; the CoT-KD cells already trained):** the attention arms OOM on one 96 GB RTX (≈ 87 GiB at step 40: ≈ 80 supervised events per document + the in-process growth). `codiesp_pilot_train.sbatch` passes `--student-devices $STUDENT_DEVICES`; the attention cells run with `STUDENT_DEVICES=2 --gres=gpu:2` and 2,400-s exact-resume segments. Same device type (RTX Pro 6000), precision and recipe in every arm; the CoT-KD cells (no capture) stay on one GPU. Lock re-issued (v1 kept).

**Amendment 2026-10-31 10:45 (the author's decision; before any attention-arm outcome):** the attention arms could not be trained on RTX Pro 6000s — one card OOMs at ≈ 87 GiB, the two-card split OOMs on the second card for MISTILL s1 and trips an escaped `CaptureDone` in the checkpoint recompute path for the random pool on every seed. All six cells therefore train on ONE device type, a single NVIDIA B200 each (`STUDENT_DEVICES` unset; launcher, recipe, lock unchanged). The RTX-trained CoT-KD s0 / s1 and the two-GPU MISTILL s0 are kept as `runs/<name>.rtx` + `eval/<name>.rtx` (descriptive device-sensitivity reads only; not in the comparison).

## 6b. Step 2b, robustness of the mechanism-transfer finding (pre-registered 2026-10-31 ≈ 11:30, before any new output; the author's go "yes lets do that")

§6's mechanism half was positive on one batch (b1, 74 evaluable inputs): bf16 MISTILL − CoT-KD own-heads P2C recovery at k = 40 +0.063
[+0.037, +0.089], − RandHeads +0.048 [+0.014, +0.082]. Four reads harden it, all fixed now, none touching the §6 outputs:

1. **Replication on a fresh batch.** The same own-heads sets (each arm's `HD-rank-b0`) knocked in on the 100 `conf` documents (the teacher's
   traces `TR-conf`; disjoint from b0 and b1), the 10 mech arms of §6 (`codiesp_transfer.sbatch` STEPS=mechconf → `CAUSAL-conf_P2C.json`).
   **Replicated** = bf16 MISTILL − CoT-KD at k = 40 on conf with the input-bootstrap interval above 0 (the §6 statistic, `--causal-tag conf`);
   MISTILL − RandHeads likewise; the two batches are reported side by side, not pooled (different populations).
2. **Specificity at k = 8** from the files already on disk (`--k 8` on `CAUSAL-b1` and, after 1, on conf). Declared: the gain is *top-heavy* if
   MISTILL − CoT-KD at k = 8 has its interval above 0; reported either way (on programming the k = 8 version failed, DT-006 step 1).
3. **The fp32 arms' mechanism half** (skipped by §6's rule): own heads on b0, knock-in on b1 and conf for `mech_fp32_l0.01` s0–s2 and `vanilla`
   s0–s2 (STEPS="mech mechconf"). Read: fp32 MISTILL − fp32 CoT-KD at k = 40, b1 and conf, interval above 0 = the transfer holds at the
   precision where the task lean appeared; the reader's fp32 group computes it.
4. **A larger task sample.** The official CodiEsp **test** split (250 documents, never touched by this campaign; the pilot stays on the dev
   batches) rendered with the dev batches' rule (`codiesp_rank_split.py --split test` from the 500-train-document fit — no test document in
   any fit — then `render_screen.py --source-split test --split-label test --k 500 --complete-top 50 --doc-tokens 3000`) → `screen/test250`;
   generations for the 12 trained arms, base-4B and the teacher with the frozen decoding; the teacher's native read (`screen_native.py`,
   teacher only → `NATIVE_test250.json`) gives the reference and the teacher rows. **Read (`--gen-tag test250`, `--data screen/test250`):**
   fp32 MISTILL − fp32 CoT-KD micro-F1 (3 seed pairs) **detected** = interval above 0; bf16 pair and MISTILL − RandHeads reported (expected
   null); conf and test250 side by side, not pooled. Prior: the conf lean (+0.014, 57 / 32) is small; at n = 250 the detectable difference
   is ≈ 0.015, so a true +0.014 is at the edge — a null here bounds the fp32 task lean below ≈ 0.02.
Outputs: `transfer/<arm>/{HD-assess-conf, CAUSAL-conf_*, GEN-test250}`, reads `DT-006/codiesp/TRANSFER_RESULT_{conf_k40, b1_k8, conf_k8,
test250}.{json,md}`; the §6 `TRANSFER_RESULT.*` is never rewritten. Cost ≈ 16 GPU-h on AICR rtx-devel / rtx-batch around the pilot's evals.
Nothing here is a paper claim; the reading goes to the author.

## 6c. Step 2b, out-of-distribution diversity of the mechanism-transfer finding (pre-registered 2026-10-31 ≈ 12:30, before any output; the author's go "lets go for all the axes")

The §6 mechanism half (replicated or not by §6b) is one shift: corpus + language + prompt, Qwen3-4B clinical students. The claim the author
wants to be able to make — *the installed mechanism is a property of the student that survives changes of corpus, language, prompt, student
family and task family, with no task cost* — needs each axis tested with the same statistic. The paper's non-clinical lines (MuSiQue-trained,
programming-trained students) carry no on-distribution gain and are NOT used; every axis below evaluates the CLINICAL students. Statistic
everywhere: own-heads recovery at k = 40 (the task's estimand kind), per input the mean over evaluable events, the contrast's input-resampling
bootstrap (10,000, seed 0), median, exact sign test; **detected = interval above 0**; k = 8 reported beside it. Reader `scripts/dt006/xtask_read.py`
with group files `scripts/dt006/groups/{qwen_bf16,smol}.json` (paired by seed where seeds match; otherwise per-input set means).

1. **Student family — SmolLM3-3B clinical students on CodiEsp** (the family where the on-distribution effect is largest: recovery 0.40 → 0.78).
   Arms: `SmolLM3-3B__mech__s0–s2` (MISTILL), `SmolLM3-3B__vanilla_bf16__s0` (bf16 CoT-KD, the paper's row), `SmolLM3-3B__vanilla__s0` (DT-000) +
   `__s1` (fp32 CoT-KD), `SmolLM3-3B__mech_randheads_t1__s0`, `base-SmolLM3-3B`; restored from Explorer (sha256 two-sided) first. Pipeline =
   §6's with the SmolLM3 convention (`--yarn-factor 1.0`, token-mode events: the cross-tokenizer path of the clinical HD-S). Primary: MISTILL
   (mean over the 3 seeds per input) − bf16 CoT-KD s0 on b1 at k = 40, interval above 0; secondaries vs fp32 CoT-KD (s0 + s1 mean) and vs
   RandHeads s0; base-SmolLM3 as the reference; conf replication if §6b's conf read is in by then. Task half descriptive (SmolLM3's clinical
   micro-F1 was 0.05; on CodiEsp it is expected near 0 and is reported, not contrasted).
2. **Task family — the clinical Qwen students on the paper's other tasks' decision events.** The 10 §6 mech arms (bf16 six, RandHeads λ 0.3
   s0–s2, base-4B) ranked and knocked in on (a) MuSiQue `mq_rank` (102 questions, teacher traces TR-011-rank, final-site contrast, the DT-004
   estimand = own-heads P2 recovery at k = 40) and (b) programming (`screen/b02` ranking, `b1` assessment, TR-b02 / TR-b1, trace-site, the
   DT-005 estimand = own-heads P2C recovery at k = 40), `scripts/dt006/xtask_mech.sbatch`. Primary per task: bf16 MISTILL − bf16 CoT-KD,
   interval above 0; MISTILL − RandHeads beside it. Prior stated now: uncertain — a null here would say the installed concentration is
   clinical-decision-specific; a positive would say it is a general property of the student's decision heads.
3. **Language — the English translation of the same conf documents.** `screen/conf_en` rendered from the organisers' `text_files_en` with the
   SAME shortlists as `conf` (the Spanish ranking's lists; identical candidate blocks, only the case text changes), the teacher's traces
   `TR-conf_en` (the frozen decoding, YaRN 2.0), then the 10 mech arms' own b0 sets knocked in on conf_en (`MECH_BATCHES=conf_en`); task
   half: generations on conf_en for the 12 trained arms + base (descriptive, the teacher's native on conf_en beside). Primary: bf16 MISTILL
   − CoT-KD at k = 40 on conf_en, interval above 0; compared by direction with conf (es), not pooled.
Outputs `DT-006/codiesp/transfer/<arm>/{CAUSAL-conf_en_*, GEN-conf_en}` (SmolLM3 arms under the same tree), `DT-006/xtask/<task>/<arm>/`,
reads `DT-006/codiesp/XTASK_{smol_b1, musique, bigcodebench, conf_en}.{json,md}`. Cost ≈ 8 + 20 + 3 GPU-h on AICR rtx-devel / rtx-batch, around
the pilot. Nothing here is a paper claim; one reading for the author covers §6b + §6c together.

**Amendment 2026-10-31 15:00 (before any attention-arm outcome; within the author's single-B200 decision):** the two RandHeads cells train as exact-resume chains of 420-s segments (`codiesp_pilot_chain.sbatch` SEG=420; launcher and lock unchanged): their measured leak of ≈ 5.4 GiB / step OOMs a 178 GiB card at ≈ step 24, so each segment stops at ≈ 15 steps (≈ 121 GiB) and the next starts a fresh process from the atomic checkpoint. The MISTILL cells crossed one OOM at ≈ step 107 and resumed from the step-100 checkpoint inside their 2-element arrays; the CoT-KD cells ran in one segment. Under the trainer's exact resume (RNG states, cursor and epoch order restored; the DT-005 H200 verdict) the segmentation does not change the trained model; it is recorded per cell.

**Contingency fixed 2026-10-31 ≈ 15:30, before any pilot outcome (the author agreed: "sounds good"):** the matched RandHeads control equalises head count, weights, λ, events and data order but not the layer footprint — the pilot's random pool spans 35 of the student's 36 layers (22–25 per kind), MISTILL's 17 (14–15 per kind, layers 17–35); no arm freezes any student parameter. If the pilot's seed-averaged MISTILL − RandHeads median at k = 40 is ≤ 0 (a tie or a RandHeads lead), a **layer-matched random control** follows: 40 random heads per kind drawn only from MISTILL's layers, the MISTILL weight profile, frozen pool, two seeds, the same recipe and segmentation, pre-registered before it runs. If MISTILL leads, it is not run: a broader footprint would favour RandHeads, so it cannot explain a MISTILL lead.

**Procedural note 2026-10-31 ≈ 20:10, before any pilot outcome (no amendment; the lock unchanged):** the first comparison run (cpu 1612529) refused — `scripts/dt006/codiesp_transfer_read.py` no longer matched `pilot/ARTIFACTS.lock.json`. The §6b extension of that reader (5eaf605, 2026-10-31 ≈ 11:30: optional `tag` arguments of `arm_task` / `arm_mech` with the old defaults, the `--gen-tag` / `--causal-tag` flags, the header) changed a locked file without an amendment — a slip; it was made before any pilot outcome existed, and the functions the comparison imports compute the same values under the defaults it uses. Nothing was computed by the refused run. The comparison runs with exactly the locked code instead: a `git archive` export of the lock's own `code_commit` 8a5773e (all 17 locked files match there), its `codiesp_pilot_compare.py` invoked as documented with `--repo` = the export, so the lock check passes on the locked bytes. The reader at HEAD stays as it is for §6b / §6c.

**The layer-matched random control — PRE-REGISTERED 2026-10-31 ≈ 20:30, after the pilot read triggered the 15:30 contingency (MISTILL − RandHeads median −0.182 ≤ 0) and before any control code or output exists.** Question (the author's, 15:20): does the matched random pool beat MISTILL because its pool spans 35 of 36 layers against MISTILL's 17? *Pool* `pools_lm0/randheads_lm0.json`, drawn once, frozen across seeds: for each kind (P1, P2, P2C) and each head of `pools/mistill_hd.json` in descending weight (ties by name), one head drawn uniformly from the SAME layer's 32, excluding that kind's MISTILL heads and heads already drawn (`random.Random(0 · 104729 + {P1: 1, P2: 2, P2C: 3})`, resample_pool's seeding), carrying that MISTILL head's weight — the identical layer histogram and per-layer weight mass, zero overlap (MISTILL has at most 8 heads in any layer, so every draw has ≥ 24 candidates); built and self-checked by `scripts/dt006/codiesp_lm_pool.py`. *Cells* `Qwen3-4B__mech_ce_randheads_lm0_l0.1__s{0,1}`: the pilot's recipe and flags unchanged (λ 0.1, `--phases p2`, the same targets, data order and seeds), `--heads random --pool-seed 0 --pool-file` the lm pool (the trainer uses the file; its fresh-draw mismatch is logged and recorded), one B200 each as exact-resume 420-s chains (the RandHeads segmentation); separate launchers `codiesp_lm_{train,chain}.sbatch` (copies with only the arm added, so the pilot's lock is untouched) under their own `pilot/LM_LOCK.json` (the lm pool, the new scripts, the trainer, and the pilot's locked inputs). *Evaluation* the pilot's `codiesp_pilot_eval.sbatch` unchanged. *Read* `scripts/dt006/codiesp_lm_compare.py`: the pilot's statistics imported from `codiesp_pilot_compare.py` (seed-averaged median over the common support of both seed pairs, sign test primary, Wilcoxon, bootstrap mean), PRIMARY = MISTILL − LM own-heads P2C recovery at k = 40 on b1, with RandHeads(pool0) − LM, LM − CoT-KD, k = 8, P2 and raw nats beside, the native micro-F1 descriptive. *Rule* (the author's vs-random minimum 0.015 as the unit): (a) MISTILL − LM median ≥ +0.015 with both seed pairs positive → the RandHeads lead was the layer footprint, and in the same layers the ranked heads beat random ones; (b) neither direction reaches ±0.015 with both seed pairs agreeing → the footprint explains the RandHeads lead, and the ranked heads are no better than random heads in MISTILL's layers; (c) LM − MISTILL median ≥ +0.015 with both seed pairs positive → not the footprint: training the ranked heads lowers the code-choice concentration relative to random heads even in the same layers. The pilot's verdict (not meaningful) stands whatever the control shows. *Cost* ≈ 2 × 1.2 B200-h + 2 × 1.1 RTX-h ≈ 4.5 GPU-h on AICR, no rented hardware.
