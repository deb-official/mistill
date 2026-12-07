<!-- Plan for DT-002, the second-teacher distillation campaign of the DISTILLATION half (QwQ-32B → Qwen3-4B, the DT-001 tier-1 pair re-run with the second teacher's traces, events and head pool), rewritten to current state after each stage. Siblings: WALKTHROUGH/DISTILLATION-QWQ.md (the paper-facing account), LOGBOOK.md (run records, decisions D1–D9), scripts/dt002/README.md (launchers and readers). Pre-registered readings are fixed before the first job and never edited; results go into §7 against them. -->

# DT-002 — the second teacher: does the transfer recur when QwQ-32B supplies the events and the head pool?

> **Status (2026-10-14 23:38 ET, EXPERIMENTS CLOSED at seed 0 → BRANCH B; add-on D1′ CLOSED at its gate, not trained; no job running or queued anywhere):**
> every D1 artefact (traces, targets, simulator, pools, runs, evals, `M6q-` cells for base / MISTILL / vanilla) complete
> and on both clusters. Primary readout: own-heads P2C ki@40 MISTILL − vanilla bf16 **−0.011** (56 / 94 notes, sign p
> 0.0024; DT-001 +0.029), task −0.015 [−0.038, +0.008], M1 level, M2 attention lift recurs (+0.344 / +0.229), floor 0.834
> (both arms above it at k = 40, below at k = 8) → **branch B, single seed** (§7; walkthrough §5.3–§5.6). **D1′ (§6.3)
> closed at the pre-registered gate, 04:53 ET:** QwQ-32B's pool ranked on the shortlist validation traces (`HD-QWQ-short`,
> 100 / 100; top-40 overlap with the full-inventory ranking 35 / 32 / 36) and the targets recomputed with it
> (`targets_mech_dtk_short`, 377 / 377; Explorer 11067938–9) give a P2 region mass of **0.142** (gate ≥ 0.2; D1 0.097;
> DT-001 0.358) and a margin contribution \|c\| of **0.090** (gate ≥ 0.5; D1 0.086; DT-001 1.35), L63H28 still the top
> head at P2 / P2C → **FAIL → no `mech_qwqS` training** (`DT-002/D1PRIME_GATE.txt`, on both clusters). The diffuse,
> zero-margin target is QwQ's own mechanism as the objective reads it, not the pool choice (reading (ii) of §6.3);
> branch B stands with that table as its explanation. Seeds 1–2 are not owed on branch B (§1); a second seed of the D1
> pair would be a robustness check only (the user's call, not launched). **Next:** the user's review of the paper-wording
> draft (walkthrough §6, written 05:05 ET; nothing in the paper moves before the review, §8), then Stage 5 (two-sided
> audit, numbers pipeline) once approved. Tick 23:38 ET (host clocks): no job finished, running or queued on AICR or Explorer since the 05:07 tick; every marker
> complete (TR-009 650 / TR-009v 100 examples; 489 logit + 377 + 377 mech targets; 3 runs / 3 evals; 3 `M6q-` cells × 905
> files; gate files); Lambda: nothing billing; `/work` 216 GB free; scratch weights + repo link mtime Oct 12 (27 days to the purge at the 19:38 check; no re-touch needed); slurmlogs synced
> additively to `_scratch_keep/slurmlogs/` (1,461 on scratch, 1,532 kept).**
> Scope (user, 2026-10-12): the core bf16 pair on Qwen3-4B only (MISTILL vs vanilla CoT-KD at DT-001 tier-1 settings),
> seed 0 first, seeds 1–2 only on branch A or C; results read well before Nov 5 (hard stop Nov 4 for the paper); the
> teacher traces sampled with vLLM. Tracked here + LOGBOOK; integrated into the paper afterwards (§8).

## Context

The revised paper (stamp `main` e5c12d0, 2026-10-12) shows the characterization recurs in a second reasoner, QwQ-32B
(App. H, result R-C15: top-40 knock-in 0.90 / 0.70 / 0.72, locus for 34.8% of mentions, disjoint prose-time set), but
every distillation result comes from one teacher, Qwen3-14B. A reviewer who grants "the structure recurs" can still ask
whether the *transfer* does: MISTILL's gain in the student's own heads (R-D22, R-D27, R-D29) was measured only with
Qwen3-14B's decision events and head pool. DT-002 re-runs the paper's decisive pair with QwQ-32B's traces, events and
head pool and reads it with the paper's instruments, so the answer lands as one sentence in the abstract / §4.4 and a
short App. H.x subsection, whichever branch it takes.

## 0. What DT-001 and S2-C hand over

- **The recipe (DT-001 §5, tier 1):** Qwen3-4B, 493 training notes (500 minus the teacher's invalid traces), 2 epochs,
  global batch 8, lr 1e-5, AdamW (0.9, 0.95), warmup 0.05, cosine; bf16 parameters without an fp32 master copy for both
  arms; MISTILL `L = L_CoT + 0.1 (L_attn + L_inter)` per phase, k = 40, τ = 1.0, window 8, `--terms attn,inter
  --write-norm znote --probe-mode answer`; vanilla = `L_CoT` only (top-32 KL + CE on the teacher's trace). Eval on the
  150 test notes with the teacher's decoding through vLLM (16,384 cap, YaRN ×2), LAS, M1 at the teacher's events; own
  heads ranked on the 100 validation traces (HD-S) and read by knock-in on the 150 test notes (M6: k = 8 / 40, random
  floors, 1-nat range gate), M2 / M3.
- **The pipeline, keyed to Qwen3-14B:** traces TR-007 (`tr006k`, 100 validation notes) and TR-008 (`dtk`, 650 notes),
  `DT-000/targets_dtk` (logit targets), `DT-001/targets_mech_dtk` (mech targets from HD-002's shortlist ranking),
  `HD-S-Qwen3-4B` (base pool ranked on TR-007), `DT-000/las_sim` (Qwen3-1.7B trained on TR-008). Every one of these is
  teacher-specific and is regenerated here under new names (§5).
- **From S2-C (REBUTTAL/S2-C):** `TR-QWQ` (100 full-inventory traces on `tr006`), `HD-QWQ/{head_sets_contrast,
  head_sets_locus}.json` (the full-inventory rankings: P1 / P2 / P2C top-40 in layers 43–63, top P2C head L63H32;
  `P1_locus`), `faithfulness2.json`, locus files; `gqa_attn` for 64-layer passes; the S2-C memo (stamp
  `reviews/results/S2-C-second-teacher.md`). The QwQ weights: `$DURABLE/models/QwQ-32B` → `/scratch/.../models/QwQ-32B`
  (65.5 GB, 14 shards; mtime 2026-10-12 after the day-0 touch).
- **Facts checked on AICR, 2026-10-12:** QwQ-32B has 64 layers × 40 heads, 8 KV heads, native window 40,960 (YaRN ×4 as
  for the paper's teacher); its tokenizer carries the same 26 added tokens as Qwen3 (ids 151643–151668, `<think>`
  151667, `</think>` 151668), so `len(tok)` = 151,669 = Qwen3-4B's (embedding widths differ: 152,064 vs 151,936); its
  chat template puts `<think>\n` inside the generation prompt, so its saved traces start with the reasoning text and
  carry only `</think>` (TR-QWQ verified), where Qwen3-14B's start with `<think>\n`.

## 1. The question and the pre-registered reading (fixed 2026-10-12, before any job)

**Question.** With a second teacher's events and head pool, does supervising the student's pooled attention at the
teacher's decision events still raise the causal recovery of the contrastive decision in the student's own top heads,
at no detected task cost at matched precision?

**Primary readout.** Own-heads P2C knock-in recovery at k = 40 on the 150 test notes, MISTILL − vanilla (bf16), with
the note as the unit (per-note mean of the seed-matched differences; sign and Wilcoxon tests; `m4_paired.py
--prefix M6q- --cluster-notes`), and the per-note task difference (micro-F1) with its 95% bootstrap interval.

- **Branch A (the transfer recurs):** own-heads gain > 0 with sign-test p < 0.05 AND the task interval includes 0 →
  one sentence in the abstract and §4.4 ("the transfer recurs with a second teacher"), rows in Table 3 and App. L, an
  App. H.x subsection with the pair's table.
- **Branch B (teacher-specific):** the gain's interval includes 0 or is negative → the paper's gain is stated as
  specific to the Qwen3-14B teacher's events and heads, in §4.4 and §6; App. H.x carries the table.
- **Branch C (gain with a cost):** gain > 0 but a detected task cost → both reported; "no detected cost at matched
  precision" is scoped to the Qwen3-14B teacher.
- **Secondary, descriptive, never branch-deciding:** M1 P2C (teacher-forced on QwQ's test traces), the k = 8 cell, M2
  read-side lift, the base student's own-heads level on QwQ traces against its 0.788 on Qwen3-14B traces, the cap-hit
  share and `n_train`, the coverage table.
- **Seed rule:** seed 0 decides provisionally; seeds 1–2 run only on A or C, and the paper reports the three-seed mean
  of the per-note recovery with its bootstrap-over-notes interval (as R-D27); on B the campaign stops at one seed and
  the result is reported as single-seed (marked as such in the tables).

## 2. Design decisions (pre-registered; each with the alternative and why)

| id | decision | alternative not taken | why |
|---|---|---|---|
| D1 | Teacher head pool = `REBUTTAL/S2-C/HD-QWQ` full-inventory contrast rankings (P1 / P2 / P2C top-40) + `P1_locus` | a QwQ shortlist characterization (`HD-QWQ-short`) as DT-001 used HD-002 | ≈ 70 B200-h (100 traces + attribution 15–22 min/note + knock-in 18 min/note); App. G shows the shortlist ranking preserves the full one for Qwen3-14B; disclosed; first add-on if budget remains |
| D2 | λ_P1 = λ_P2 = 0.1, transferred from DT-001 (bf16-selected) | re-select on val under QwQ | same precision as selected at; re-selection costs five arms. Gate: step-0 mechanism terms within 2× of DT-001's (`DT-001/runs/Qwen3-4B__mech__s0/metrics.jsonl`, first record); else stop and select on {0.03, 0.1, 0.3} |
| D3 | Same caps and filters as DT-001: 16,384 generated tokens; `answer_valid & think_closed & not degenerate`. **Resolved 2026-10-13 (user): keep the cap; n_train 377 of 500 (161 / 650 traces capped), retained-token share 0.68, both reported** | a longer cap for QwQ (32,768) | protocol parity with DT-001 and the student's eval cap. QwQ reasons ≈ 2.4× longer and Qwen3-14B reasoned 1.7× longer on the shortlist than on the full inventory, so cap hits are the main unknown. Gate on the first 50 corpus notes: > 20% cap hits → pause; keep the cap and report `n_train` and the retained-token share; escalate to the user only if `n_train` < 400 |
| D4 | Events = QwQ's, aligned by character offset, `--event-mode char` passed explicitly | `--event-mode auto` | `auto` could pick token mode on a fingerprint mismatch; the coverage table (as App. I) is the check, ≈ 100% expected for Qwen3-4B |
| D5 | Readouts = the paper's (§0), the base student re-read on QwQ traces as the floor (`DT-002/eval/Qwen3-4B__base__s0`, chain cell `M6q-Qwen3-4B__base`) | reuse the base's Qwen3-14B-trace cells | the floor must be on the same traces and events as the arms |
| D6 | LAS simulator retrained on QwQ's traces (`DT-002/las_sim`, Qwen3-1.7B, the `dt_las_train.sbatch` recipe); its 20k-char rationale truncation kept | reuse `DT-000/las_sim` | LAS scores agreement with the teacher's own final answers; QwQ's differ. The truncation is shared by all arms and disclosed (QwQ rationales run 40–60k chars) |
| D7 | KL path `topk` as DT-001, decided by the smoke | `uld` (cross-tokenizer) from the start | the tokenizer read says the fingerprint and the `</think>` id match; the smoke asserts the trainer's trace-id check passes and every top-32 target id < 151,669. Pre-registered fallback: `KL_MODE=uld` for BOTH arms, disclosed as the one objective difference |
| D8 | Think tag moved from the prompt to the trace with identical token ids: TR-009 traces normalized to `"<think>\n" + text` (`tr009_normalize.py`, raw kept as `trace.raw.txt`); teacher-side passes load QwQ through `$DURABLE/models/QwQ-32B-dt002/` (symlinks + a `tokenizer_config.json` whose template omits the trailing `<think>\n`); `las_simulator.rationale_of` hardened (text before `</think>` when `<think>` is absent) | leave QwQ's traces as generated | without the opener `rationale_of` falls back to the whole text (the teacher's answer leaks into the simulator's rows and into scoring) and the student would learn to drop `<think>`. Gate: `tok(trimmed_prompt + "<think>\n" + gen) == tok(orig_prompt + gen)` on the smoke notes |
| D9 | Trace sampler = vLLM (`scripts/vllm_generate.py` + `--tensor-parallel`), the paper's decoding (T 0.6 / top-p 0.95 / top-k 20 / 16,384 cap / YaRN ×4 / per-example seed) | the HF runner (`pilot_teacher_mimic.py`) | user's call for time: ≈ 8–15 GPU-h against 75–125 with HF. Disclosed in the walkthrough and App. N; every readout is teacher-forced on the traces, so the sampler enters no measurement. HF stays the slow path |

## 3. Arms

| tier | arm (run name) | seeds | what it tests | status |
|---|---|---|---|---|
| 0 | `Qwen3-4B__base__s0` (eval + chain only; `M6q-Qwen3-4B__base`) | — | the floor on QwQ's traces and events | ⬜ |
| 1 | `Qwen3-4B__vanilla_bf16_qwq__s0` | 0 (1, 2 on A / C) | CoT-KD at matched precision on QwQ's traces | ⬜ |
| 1 | `Qwen3-4B__mech_qwq__s0` | 0 (1, 2 on A / C) | MISTILL with QwQ's events and the D1 pool | ⬜ |
| teacher | `QwQ-32B__teacher__test` (M1 anchor, optional) | — | the teacher's M1 at its own events | ⬜ |
| add-on D1′ | `Qwen3-4B__mech_qwqS__s0` (MISTILL with the pool ranked on the shortlist validation traces, `HD-QWQ-short`; same recipe, same vanilla reference) | 0 | whether the D1 negative is the pool's (§6.3) | ⛔ not trained: the gate failed 2026-10-14 04:53 ET (§6.3) |

Not in scope (user, 2026-10-12): fp32 pairs, SmolLM3-3B, RandHeads, λ re-selection, `HD-QWQ-short`, a QwQ read side on
TR-QWQ (the teacher's M2 row stays blank unless a reviewer needs it; ≈ 2 B200-h).

## 4. Budget and compute routing (seed 0; re-estimated after the smoke, §6.1 item 7)

| item | GPU-h | where |
|---|---|---|
| TR-009 + TR-009v: 750 notes, vLLM (≈ 9.3M generated tokens measured: p50 12.7k per corpus note) | **measured ≈ 25 GPU-h**: 6.1 h × 2 H100 (box, 125 notes, ≈ 85 tok/s) + ≈ 13 H200-lane-hours (≈ 150 tok/s each) | AICR `rtx-devel` ×2 RTX Pro 6000 (4-h cap, resume-safe shards; the env `envs/opd` has vLLM 0.29.0); if contended, a Lambda `gpu_4x_h100_sxm5` with the opd env from the lock, TP = 4. Not B200 (the vLLM build falls back to HF there) |
| logit targets (750) + mech targets (≈ 500) | 3 + 5–8 | `b200-devel` / Explorer H200: the fp32 log-softmax over 152k × 16k positions and the worst mech notes exceed 95 GiB; `--row-chunk` in `precompute_targets.py` makes the mech pass fit an RTX (verified identical on one note first) |
| LAS simulator (Qwen3-1.7B) | ≈ 4 | `rtx-batch` |
| HD-S base student on TR-009v | ≈ 2 | RTX / H100 |
| training: mech ≈ 6–9 h, vanilla_bf16 ≈ 5 h (bf16 peaks 45–60 GiB; CPU-bound step, rows ≈ 2× DT-001's) | ≈ 14 | `rtx-devel` (`--array=1-4%1`, `STOP_AFTER=13500`) / H100 / H200; hosts by `lscpu` |
| eval + LAS + M1, 3 arms incl. base | ≈ 6 | `rtx-devel` (vLLM) |
| HD-S + M6q chains, 3 arms (≈ 8 h each; 3 lanes per GPU) | ≈ 24 | Lambda H100 (x86, not GH200) or `rtx-batch` |
| add-on D1′ (§6.3): attribution 4 × single H200 (4.1–5.1 h each) + 2 target jobs (1.5–1.7 h); gate 2 CPU-min | **measured ≈ 22 H200-h** | Explorer `multigpu`; gate on AICR `cpu` |
| **seed 0** | **≈ 65–75** | |
| seeds 1–2 | ≈ +70 | |

Rules in force (memory `gpu-routing-rule`, `runpod-smoke-workflow`, `mistill-campaign-playbook`): Lambda first, rent only when a batch is ready, Runpod only for smokes; smoke before the first cluster slot; the 4-h cap
on `*-devel` → shard; pull every artefact off a box before teardown and verify by containment; re-audit both clusters
two-sided; `df -h /work` before any download (241 GB free on 2026-10-12); the scratch weights' purge is ≈ Nov 11 after
the day-0 touch (re-touch if the campaign runs past Nov 1).

Timeline (ASAP; hard stop Nov 4): day 0 open + smoke; days 1–2 TR-009; day 2–3 targets, simulator, base pool; days
3–5 seed-0 pair + evals; days 5–7 chains; day 7 read + seed decision; days 7–12 seeds 1–2; days 12–16 close + paper
(§8). The Wikipedia second-domain campaign's CPU/author-lane preparation may start once TR-009 is running.

## 5. Files and names

Artifacts (`$DURABLE/artifacts`, both clusters, two-sided audit at close):
- `TR-009/` (650 `dtk` notes) and `TR-009v/` (100 `tr006k` notes): `examples/<ex>/{trace.txt, trace.raw.txt,
  record.json}`, `gen_meta.jsonl`, `NORMALIZED.json`, `READOUT.json`.
- `DT-002/targets_dtk/` (logit targets), `DT-002/targets_mech_dtk/` (`mech_config.json` names `QwQ-32B-dt002` and
  `REBUTTAL/S2-C/HD-QWQ`), `DT-002/coverage_qwen3-4b.json`, `DT-002/las_sim/`, `DT-002/runs/<run>/`, `DT-002/eval/<run>/`,
  `DT-002/smoke/`.
- `HD-S-Qwen3-4B-qwq/` (base pool on TR-009v); `HD-S-<run>/` for the trained arms (run names already carry `_qwq`); `M6q-<run>/` and
  `M6q-Qwen3-4B__base/` knock-in cells.
- `$DURABLE/models/QwQ-32B-dt002/` (symlink farm + trimmed template; not in git; built 2026-10-12 by
  `scripts/dt002/make_model_dir.sh` on AICR from the scratch copy and on Explorer from `models/QwQ-32B.w` — Explorer's
  `models/QwQ-32B` is a dangling link to an AICR scratch path; pass `QwQ-32B.w` as the source there).
- **D1′ names (never mixed with D1's):** `HD-QWQ-short/` (QwQ's ranking on TR-009v), `DT-002/targets_mech_dtk_short/`
  (its mech targets; the P1 window pool is still HD-QWQ's `head_sets_locus.json`), run `DT-002/runs/Qwen3-4B__mech_qwqS__s0`,
  eval `DT-002/eval/Qwen3-4B__mech_qwqS__s0`, pool `HD-S-Qwen3-4B__mech_qwqS__s0`, cell `M6q-Qwen3-4B__mech_qwqS__s0`;
  reads `DT-002/READ_DT002_*_d1prime.md`. The D1 artefacts (`mech_qwq`) keep their names and their branch-B record.
- Run names follow `RUN_RE` (`<student>__<arm>__s<seed>`): arms `mech_qwq`, `vanilla_bf16_qwq` (teacher-tagged so
  `HD-S-*` / `M6q-*` cannot collide with DT-001's cells).

Code (`scripts/dt002/`, one bullet each in its README; additive in-place edits keep DT-001's defaults):
- new: `make_model_dir.sh`, `tr009_traces.sh`, `tr009_pack.py`, `tr009_normalize.py`, `tr009_read.py`,
  `dt002_targets.sh`, `check_targets_self.py`, `dt002_las_train.sbatch`, `dt002_hds_base.sh`, `dt002_grid.sh`,
  `dt002_chain.sh` + `dt002_s6_arm.sbatch`, `read_dt002.sh`; `scripts/paper_numbers_dt002.py`.
- edits: `slurm/dt_train_body.sh` (`TARGETS_ROOT`, default `DT-000`), `slurm/dt_eval_body.sh` (`LAS_SIM`, default
  `DT-000/las_sim/final`), `scripts/vllm_generate.py` (`--tensor-parallel`, default 1), `scripts/las_simulator.py`
  (`rationale_of` guard), `scripts/precompute_targets.py` (`--row-chunk`, default off), `scripts/paper_numbers.py`
  (`ARM_TOK` / `ARM_TEX` / `ARM_HUMAN` for `mech_qwq` → `MistillQwq`, `vanilla_bf16_qwq` → `VanillaBfQwq`;
  `Evals(roots=…)`; one hook after `PR.run`).

Paper ids reserved: **R-D30** (task tiers, LAS, M1 with the second teacher; `tab_second_distill.tex`), **R-D31**
(own-heads recovery with the second teacher; `tab_second_own.tex`); macros `Qwq.*`. **Integration rule for D1′ (user,
2026-10-13):** the paper's tables carry BOTH MISTILL rows, labelled by their pool — "pool from the full-inventory
characterization (as pre-registered)" and "pool ranked on the training distribution (add-on)" — and the text states
which is the pre-registered result (D1, branch B) and that D1′ was added after reading it, with the gate of §6.3; macros
`Qwq.*` for D1 and `QwqS.*` for D1′; no paper wording moves before the user reviews the draft (§8).

## 6. Verification gates (each logged here with its date before the next stage opens)

### 6.1 Stage 1a smoke — mandatory before any batch slot (`rtx-devel` allocates in seconds; Runpod H200 if busy)

1. ✅ 2026-10-12 14:45 ET (`scripts/dt002/smoke_cpu.py`, AICR `srun -p cpu`; `DT-002/smoke/cpu_checks.json`): `len(tok)`
   151,669 for QwQ-32B, `QwQ-32B-dt002` and Qwen3-4B; `<think>` / `</think>` = 151667 / 151668 in all three;
   `TG.tokenizer_fingerprint` `151669:1a1fcf825ad2510c` in all three.
2. ✅ same run, 4 shortlist notes: QwQ's generation prompt ends with `<think>\n`, the trimmed dir's does not and
   `trimmed + "<think>\n" == orig` (string); `tok(orig_prompt) == tok(trimmed_prompt) + [151667, 198]` on 4/4 notes; the
   trace half of the identity (`tok("<think>\n" + raw) == [151667, 198] + tok(raw)`, hence the whole stream) 3/3 on a
   synthetic run built from TR-008's own traces (`tr009_pack` → `tr009_normalize` → `tr009_read` reproduced TR-008's
   `record.json` fields and event counts exactly: P1 / P2 / P2C 49.7 / 187.7 / 144.3 per note on both sides). Qwen3-4B's
   own generation prompt carries no opener (it emits `<think>` itself), so the student's stream is TR-008's convention.
   The identity is re-checked on every real trace by `tr009_normalize.py` (`NORMALIZED.json`).
3. 🟡 vLLM half ✅ 2026-10-12 16:11 ET on the Lambda 2× H100 (TP = 2; `lambda_tr009.sh` stage `smoke`; the first 24
   corpus notes + 2 validation notes, which ARE the first files of TR-009 / TR-009v — same seeds): 24/24 generated in
   3,427 s (83–89 generated tok/s aggregate, **2.38 min/note**; prompt p50 29,464 tokens; generated p50 / p90 / max
   13,183 / 16,384 / 16,384); closure 19/24, **cap hits 5/24 (21%)**, degenerate 5 (= the cap hits), valid 19,
   trainable 14/19 train rows, retained-token share 0.66; `tr009_pack` → `tr009_normalize` (token identity 24/24 and
   2/2) → `tr009_read` produced the TR-009 layout; events per note (char mode, QwQ-32B-dt002 tokenizer) P1 / P2 / P2C
   62.2 / 227.5 / 130.2 against Qwen3-14B's 43.8 / … on the same notes (QwQ's traces are 2.0× longer: 12,441 vs 6,196
   tokens); teacher test micro-F1 0.248 on the 5 test notes among them (Qwen3-14B 0.227 on all 150). A pack bug found
   here and fixed (`ff14376`): `parse_answer` on the raw text judged 2 unclosed traces valid from a list inside the
   reasoning; the pack now parses the normalized text. HF half ✅ 2026-10-12 16:57 ET (`b200-devel` 1301502, `DT-002/smoke/TR-009-hf`):
   2 notes through `pilot_teacher_mimic.py` (QwQ's own template, YaRN ×4) took 3,829 s (15,789 tokens, 4.1 tok/s) and
   713 s (cap hit) at an 85.5 GB peak — 5–27× the vLLM box's per-note time, so the HF path is the fallback in name only.
   On the same two notes both samplers behave alike: `dt_train_000_nodx` closes under both (vLLM 10,162 tokens, F1 0.53;
   HF 15,789, F1 0.38), `dt_train_001_nodx` hits the cap under both; events per phase in the same range (HF P1 / P2 /
   P2C 78 / 260 / 100 and 98 / 373 / 360 vs vLLM 53 / 173 / 56 and 98 / 367 / 238; `TR-009-hf/READOUT_vs_vllm.json`).
4. ✅ 2026-10-12 17:02 ET (`b200-devel` 1301502, `DT-002/smoke/targets_dtk` + `targets_mech_dtk`, through
   `QwQ-32B-dt002`, `HD_RUN=REBUTTAL/S2-C/HD-QWQ`): logit targets for the 19 valid smoke notes in ≈ 80 s (peak 92.6 GB —
   over the RTX's comfortable range, B200 / H200 for the full pass as planned); mech targets for the 14 trainable train
   notes in 3.5 min (≈ 15 s/note; peak 87.7 GB; pools P1 / P2 / P2C / locus 40 heads over 17 / 16 / 14 / 14 layers, 28
   layers captured, window 8); `check_targets_self.py` PASS: worst self-loss 0.0 (tier-1 and three-term forms), config
   64 × 40, pool layers 32–63, model and head-set paths as intended, fingerprint present, char mode; `top_ids.max()` =
   151,668 < 151,669 over the 19 logit files (D7 holds); `event_coverage.py --mode char --student models/Qwen3-4B`:
   kept 822 / 2,975 / 1,373 of 822 / 2,975 / 1,373 P1 / P2 / P2C events (100% on all 14 notes; `coverage_qwen3-4b.json`).
5. ✅ `--limit 16 --epochs 1` training smoke of both arms: `b200-devel` 1301502 (`DT-002/smoke/runs/Qwen3-4B__{mech,vanilla}_qwq_smoke__s0`)
   trained the 14 trainable notes to `final` + `done` (mech 2 steps in 296 s, peak 58.8 GB; vanilla peak 52.5 GB); the
   trainer's trace-id assertion passed on every note and it reported "student tokenizer MATCHES the teacher's
   (151669:1a1fcf825ad2510c)" → **D7 ✅, `KL_MODE=topk`**. The per-step terms come from the `--log-every 1` re-run on
   `rtx-devel` (1303164 mech, 1303165 vanilla, 17:14–17:25 ET, `…_smokelog__s0`): mech step 1 loss 1.557, ce 0.809, kl
   0.519, **P1 1.168, P2 1.130** (P1_attn 1.165, P1_inter 0.003, P2_attn 1.108, P2_inter 0.022; 855 rows; peak 37.5 →
   52.0 GiB at step 2); vanilla step 1 ce 0.809, kl 0.519, step 2 ce 0.772, kl 0.426, finite throughout. **D2 gate: P1
   1.11× and P2 0.78× of DT-001's first record (1.048 / 1.448) → within 2× → λ = 0.1 / 0.1 stands.** Noted, not a gate:
   the P2 interaction term is 0.02× DT-001's (0.022 vs 0.882) while P2_attn is 1.96× — with QwQ's pools the P2 term is
   carried by the attention term; the write scalars' scale differs across teachers (descriptive; the term is kept as
   pre-registered).
6. ✅ 2026-10-12 16:24 ET (`rtx-devel` 1301548, 41 min incl. the wait for the traces; `DT-002/smoke/eval/Qwen3-4B__base__val2`):
   the base student on TR-009v's first 2 notes (`mimic_000_full`, `mimic_000_nodx`) through vLLM (128 gen tok/s);
   `metrics.json` n = 2 with the teacher-trace perplexity (PPL 2.58; valid 1.00; micro-F1 0.000 on these 2);
   `las.json` LAS +0.154 (DT-000's simulator, the smoke stand-in for D6); `mechanism.json` P1 / P2 / P2C / NULL
   n = 79 / 307 / 251 / 40 (pos 0.709 / 0.596 / 0.669 / 0.025); `rationale_of` returns the think block only on the
   teacher's normalized traces (52,825 of 52,876 chars; 27,331 of 27,431) and on the student's generations (opener
   present, no closer inside the rationale).
7. 🟡 Budget re-estimate (provisional until Explorer's first chunk is timed; written into §4 then). Measured: the
   2× H100 box generates 83–89 tok/s aggregate at TP = 2 (2.4–2.5 min/note; KV-bound at ≈ 6 concurrent 45k-token
   sequences); generated p50 / p90 12,801 / 16,384 on the first 50 (≈ 12.5k mean); so TR-009 + TR-009v ≈ 9M generated
   tokens ≈ 29 box-hours alone — 3× the plan's 8–15 GPU-h, which assumed Qwen3-14B-length traces and more
   concurrency. Routing taken: the box keeps shard 0/8 (≈ 82 notes, ≈ 3.5 h) and Explorer's 4 H200 lanes (free; ≈ 4 × 60
   tok/s expected) take the rest; expected TR-009 + TR-009v completion ≈ 8–10 h after 17:17 ET. HF path: 12–64 min/note
   on a B200 — not a fallback. Targets: 4 s/note logit (peak 92.6 GB) and 15 s/note mech (87.7 GB) on a B200 → the full
   passes are ≈ 1 h each, not 3 + 5–8 GPU-h. Training step: ≈ 150 s (B200) / 230 s (RTX) at batch 8 → 2 epochs × ≈ 46
   steps ≈ 2–3 h per arm, under the plan's 5–9 h.
   **D3 — RESOLVED 2026-10-13 11:57 ET by the user: (a), keep the cap, n_train 377.** The escalation as written (projected n_train ≈ 368 < 400): (a) keep the 16,384 cap as pre-registered — both arms
   train on the same ≈ 370 notes (DT-001 used 493; its learning curve measured 100 / 250 / 500), disclosed as the
   retained-token share 0.66 and `n_train`; (b) regenerate only the cap-hit notes (≈ 20%) at a 32,768 cap for the
   training traces — ≈ 130 notes × up to 32k tokens, ≈ 3–4 h on the Explorer lanes, breaks cap parity with the
   student's 16,384 eval cap and DT-001's protocol; (c) resample the cap-hit notes once at a new seed under the same
   cap (rejection toward shorter traces; a selection effect to disclose). Recommendation: (a). Generation continues
   under every option (a trace that closed under 16,384 is unchanged by a larger cap), and so do Stage 1c's targets
   (computed for closed traces only); only the cap-hit notes' fate waits on the answer.
   **Routing taken while the answer is pending (2026-10-13 01:00 ET):** everything D3-independent ran (targets, simulator,
   base pool, base eval); the pair is queued on AICR `rtx-devel` (free) under (a), marked provisional; paid compute waits.
   If the answer is (b) or (c): cancel / discard the pair (its dirs renamed `_d3a.*`), regenerate the affected notes
   with `vllm_generate.py --max-new-tokens 32768` or a new `--seed`, re-pack, re-target, and re-launch the pair.
### 6.2 Stage exits

- Stage 1b ✅ 2026-10-12 22:15 ET: 750 / 750 traces with `record.json`; `NORMALIZED.json` (identity 650 / 650, 100 /
  100); `READOUT.json` for both runs (numbers in the status block and §7); the D3 gate on the first 50: 20.0% cap hits
  (PASS at the boundary), projected n_train 368 → measured 377 < 400 → flagged for the user (§6.1 item 7). Sampler
  note for the walkthrough: vLLM 0.29 (cu129 / cu130 builds), TP = 2 on H100s and single-GPU engines on H200s, chunked
  per 16–24 notes, per-example seed; the HF runner agreed on closure and events on the 2 compared notes.
- Stage 1c ✅ 2026-10-13 01:05 ET: logit targets for all 489 valid notes (377 train + 112 test) and mech targets for all
  377 trainable train notes (Explorer H200s 11021707 + 11022786, 11021708 + 11031388; pulled to AICR, contained);
  `check_targets_self.py` PASS on the full set (worst self-loss 0.0; config 64 × 40, pools L32–63; `top_ids.max()`
  151,668); coverage 100% for P1 / P2 / P2C (22,140 / 81,356 / 44,475 events over 377 notes; `DT-002/coverage_qwen3-4b.json`);
  `DT-002/las_sim/final` (Qwen3-1.7B, 383 notes × 2 rows, Explorer 11022215); `HD-S-Qwen3-4B-qwq/head_sets_contrast.json`
  (top P2C heads L35H25, L34H7, L35H26, L24H21, L29H5; top-40 overlap with the Qwen3-14B-event pool 36 / 38 / 37 of 40).
- Stage 2 ✅ 2026-10-13 10:27 ET (D3 resolved to (a) at 11:57 ET, so no longer provisional): both arms' trajectories read every 15 min (no NaN; both arms'
  last four CE records rise ≈ 0.01 at the same steps — shared note order at lr ≈ 0); three evals complete with all
  three outputs on n = 150 (`DT-002/eval/Qwen3-4B__{base, vanilla_bf16_qwq, mech_qwq}__s0`; vLLM, no fallback); the
  tables are `DT-002/READ_DT002_stage2.md` (`read_dt.py --markdown`).
- Stage 3 (D1 arms) ✅ 2026-10-13 22:16 ET: `M6q-Qwen3-4B__{base, mech_qwq__s0, vanilla_bf16_qwq__s0}` complete (knock-in 150 / 150 +
  `faithfulness2.json`, read side 150 / 150 + `readside.json`; own pools `HD-S-*` 100 / 100), every cell on both clusters
  (containment-verified); the primary readout run (`m4_paired.py --prefix M6q- --cluster-notes`: −0.011, 56 / 94, p 0.0024)
  and the branch (B) written into §7 and walkthrough §5.4–§5.6; generated reads `DT-002/READ_DT002_stage3_primary.md`,
  `READ_DT002_stage3_readside.md`. The D1′ add-on (§6.3) closed at its gate 2026-10-14 04:53 ET (FAIL; no `mech_qwqS` cells exist).
- Stage 5: walkthrough rewritten; LOGBOOK run records; paper pipeline self-check; presubmit green; anon snapshot
  VERIFY_OK; two-sided audit of `TR-009`, `TR-009v`, `DT-002/`, `HD-S-*-qwq`, `M6q-*`.

### 6.3 Add-on D1′ — the pool ranked on the training distribution (proposed and pre-registered 2026-10-13; **the user's go 21:17 ET**; **CLOSED 2026-10-14 04:53 ET: the gate failed → not trained**)

**Diagnosis of the seed-0 branch B (CPU, from the stored targets; walkthrough §5.6).** With Qwen3-14B an attention-only
objective kept the own-heads gain (DT-001 §5.8: 0.861 vs vanilla 0.834), so the near-zero interaction term alone does
not explain losing it. What differs is what QwQ's pool (D1: HD-QWQ, ranked on 100 full-inventory traces) teaches on the
shortlist prompts the student trains on, per supervised event, median over the first 60 train notes:

| target component | QwQ-32B pool (DT-002) | Qwen3-14B pool (DT-001) |
|---|---|---|
| region mass m of the pooled attention, P2 / P1 | 0.097 / 0.052 | 0.358 / 0.094 |
| pooled set's margin contribution \|c\|, P2 / P1 | 0.086 / 0.113 | 1.35 / 0.28 |
| interaction target m·c, P2 | +0.0015 | +0.32 |
| pooled-attention entropy over buckets, P2 / P1 | 5.3 / 4.0 nats | 2.6 / 3.3 |
| pool weight on the top head, P1 / P2 / P2C | 0.53 / 0.66 / 0.41 | 0.25 / 0.30 / 0.22 |
| top head per phase | L63H28 in all three | L27H11 / L39H10 / L39H29 |
| the teacher's own recovery at its pool, P2C ki@40 | 0.72 (HD-QWQ, val) | 0.85 (HD-002, val) |

The QwQ targets are a diffuse, low-region-mass attention pattern dominated by one final-layer head that tops every
phase, whose pooled contribution to the decision margin is ≈ 0 — so the student was taught to spread its pooled
attention and to contribute nothing to the margin through its pooled heads (the interaction term's target is ≈ 0, which
is an instruction, not an absence). Two readings fit: (i) the full-inventory ranking does not pick the decision-specific
heads on shortlist prompts (D1's disclosed deviation; QwQ's own pool recovers only 0.72), or (ii) QwQ's mechanism is
genuinely diffuse. (i) is testable and is the method applied as DT-001 applied it.

**D1′, pre-registered.** Rank QwQ-32B's heads on the training distribution — the HD-001 attribution pass through
`models/QwQ-32B-dt002` on TR-009v (the 100 shortlist validation notes, QwQ's own traces, char events, YaRN ×4) →
`HD-QWQ-short/head_sets_contrast.json` (the P1 window pool stays HD-QWQ's `head_sets_locus.json`; the P1 term is inert at
this dose, DT-001 §5.7). **Gate before any training (fixed now):** recompute the mech targets with the new pools
(`DT-002/targets_mech_dtk_short`) and read the same component table; proceed to training only if the P2 region mass
median ≥ 0.2 and \|c\| median ≥ 0.5 (DT-001's range); otherwise the diffuseness is QwQ's own, the result stays branch B
with this table as its explanation, and nothing is re-trained. If the gate passes: one MISTILL run
`Qwen3-4B__mech_qwqS__s0` (identical recipe, the new targets and pool; the vanilla arm does not depend on the pool and is
reused), its evaluation and its own-heads chain, read by the unchanged primary rule (A / B / C). **Reporting rule:**
both the D1 (seed 0, branch B) and D1′ results are reported; D1′ is described as the pool ranked on the training
distribution, as HD-002 was for the first teacher; neither replaces the other in the record. Not changed: λ, k, τ (DT-001
§5.8 shows the readout insensitive to all three), the cap, the notes, the seed. Cost: ≈ 15 H200-h (attribution of a 32B
model on 100 × 45k-token notes, 4 single-GPU Explorer jobs ≈ 3–4 h wall) + ≈ 3 h targets + ≈ 3 h training + ≈ 2.5 h eval
+ ≈ 8 h chain ≈ 1.5–2 days; free (Explorer H200s, AICR `rtx-devel`). A second seed of the D1 pair is a robustness
check, not a cause, and is not part of this add-on.

**Verdict (2026-10-14 04:53 ET; `DT-002/D1PRIME_GATE.txt` + `D1PRIME_target_stats.json`, on both clusters).** The
attribution ran as planned (Explorer 11056090–11056093, 4.1–5.1 h each on single H200s, 21:35 → 02:57 ET; readout
11056095) and the targets with the new pool followed (11067938–11067939, 03:02 → 04:43 ET; 377 / 377 `.mech.pt`, pulled
to AICR, containment-verified). The pool ranked on the shortlist traces overlaps the full-inventory pool in 35 / 32 / 36
of 40 heads (P1 / P2 / P2C) and keeps L63H28 at the top of P2 and P2C (P1's top moves to L45H11); it is less
concentrated (top head 0.32 / 0.45 / 0.31 of the pool weight against 0.53 / 0.66 / 0.41). On the same first 60 train
notes and the same events (`target_stats.py`; the traces did not change, only the pool):

| per supervised event, median | D1: HD-QWQ (full inventory) | D1′: HD-QWQ-short (shortlist) | gate | DT-001: HD-002 (shortlist) |
|---|---|---|---|---|
| region mass m, P2 / P1 | 0.097 / 0.052 | **0.142** / 0.093 | P2 ≥ 0.2 | 0.358 / 0.094 |
| margin contribution \|c\|, P2 / P1 | 0.086 / 0.113 | **0.090** / 0.200 | P2 ≥ 0.5 | 1.35 / 0.28 |
| interaction target m·c, P2 | +0.0015 | +0.0028 | — | +0.32 |
| attention entropy, P2 / P1 (nats) | 5.3 / 4.0 | 4.7 / 3.9 | — | 2.6 / 3.3 |
| top head, P1 / P2 / P2C | L63H28 ×3 | L45H11 / L63H28 / L63H28 | — | L27H11 / L39H10 / L39H29 |

**FAIL on both thresholds** (m 0.142 < 0.2; \|c\| 0.090 < 0.5). Re-ranking on the training distribution moved the
region mass by a third and the margin contribution not at all; both stay an order of magnitude below the first
teacher's. Reading (ii) holds: the diffuse, zero-margin target is QwQ-32B's own mechanism as the objective reads it —
its top-ranked heads carry the decision's region weakly and contribute ≈ 0 to the margin at the supervised events —
not an artefact of the pool choice. Per the pre-registration nothing is re-trained: `Qwen3-4B__mech_qwqS__s0` does not
exist, and the seed-0 result stays branch B with this table as its explanation. What is and is not claimed: the test
excludes the pool's prompt distribution as the cause; it does not test other pool constructions (a margin-selected
pool, a larger k) and none is claimed. Cost: ≈ 19 H200-h attribution + ≈ 3.2 H200-h targets on Explorer; 2 CPU-min on
AICR; no rented machine.

## 7. Results against the pre-registration (seed 0 read 2026-10-13: branch B; add-on D1′ closed at its gate 2026-10-14)

| readout | pre-registered expectation | measured | branch |
|---|---|---|---|
| own-heads P2C ki@40, MISTILL − vanilla (bf16), note-clustered | > 0, p < 0.05 (A / C) or interval through 0 (B) | **−0.011 median Δ (means 0.864 / 0.879), 56 / 94 notes, sign p 0.0024, Wilcoxon p 0.0022** (seed 0, 2026-10-13; DT-001: +0.029, 102 / 48) | **B** |
| task micro-F1, MISTILL − vanilla (bf16), per-note 95% CI | includes 0 (A / B) or detected cost (C) | −0.015 [−0.038, +0.008], Wilcoxon p 0.23, n 150 (seed 0) | consistent with B |
| M1 P2C, teacher-forced on TR-009 test traces (the 113 closed, answer-valid ones) | descriptive | base 0.681, vanilla bf16 0.706, MISTILL 0.704 frac-positive (no lead, unlike DT-001) | — |
| own-heads P2C ki@8 | descriptive | −0.119, 3 / 147 (DT-001 +0.130, 143 / 7); P2 ki@40 +0.052, 145 / 5; P2 ki@8 −0.101, 0 / 150 | — |
| M2 read-side lift, MISTILL − vanilla, own top heads | descriptive | P1 +0.344 (145 / 5), P2C +0.229 (130 / 20) — recurs (DT-001 +0.218 / +0.314); the causal gain does not | — |
| base student own-heads ki@40 on QwQ traces | descriptive (0.788 on Qwen3-14B traces) | 0.834 (k = 8: 0.527); MISTILL − base +0.025 (89 / 61, p 0.027), vanilla − base +0.038 (100 / 50); at k = 8 both below the base (MISTILL −0.141, vanilla −0.024) | — |
| cap hits / `n_train` / retained tokens | reported | 161 / 650 (24.8%); n_train 377 / 500; retained share 0.68 (TR-009, 2026-10-12) | — |
| add-on D1′ gate (§6.3): P2 region mass ≥ 0.2 and \|c\| ≥ 0.5 with the shortlist-ranked pool | pass → train `mech_qwqS`; fail → branch B stands, nothing re-trained | m **0.142**, \|c\| **0.090** (D1 0.097 / 0.086; DT-001 0.358 / 1.35) → **FAIL** (2026-10-14 04:53 ET) | B stands; D1′ not trained |

## 8. Docs and closing rule

- **Paper wording: review first (user, 2026-10-13).** No edits to the stamp sources, macros, tables or RESULTS_INDEX for
  DT-002 until the user has reviewed a draft; drafts live in this repo (walkthrough §6, marked as a draft).

- This file is rewritten to current state after each stage (status block first); `WALKTHROUGH/DISTILLATION-QWQ.md` is
  the paper-facing account, rewritten never appended; `LOGBOOK.md` gets one chronology entry per session, run records
  for TR-009 / targets / training / chains, and the decision register rows D1–D9 (written 2026-10-12).
- Closing rule: the campaign closes when §7 is filled for every seed that ran, the walkthrough's §5–§6 are written
  with intervals, both clusters hold every artefact (two-sided audit), and the paper carries R-D30 / R-D31 through the
  numbers pipeline (`scripts/paper_numbers_dt002.py`), App. N, RESULTS_INDEX and a green presubmit; the anonymous
  snapshot is re-synced and its 4open mirror refreshed. Target: results read by Oct 31, paper by Nov 4.

## 9. B0 audit of this record (DT-004 Stage 1, 2026-10-23; this repo only — U2: nothing here enters the paper or the responses)

**Status of the campaign after the user's decision of 2026-10-14:** DT-002 is out of the paper and the responses; the walkthrough's
§6 wording draft is not applied; `scripts/paper_numbers_dt002.py` is not written (the §8 closing rule's paper clause is superseded by
that decision; the rest of §8 stands). The records (`artifacts/DT-002/`, `TR-009`, `TR-009v`, `HD-S-*-qwq`, `M6q-*`, `HD-QWQ-short`) are on
both clusters. This section reads them once more, names the estimand behind every quoted number, and lists what the record rules
out and what it leaves open, so that DT-004 (`PLAN/DT-004-GENERALITY.md` E14, E9) builds on the right lesson.

**Readers rerun 2026-10-23 (AICR `srun -p cpu`, `SEEDS=0 bash scripts/dt002/read_dt002.sh` → `artifacts/DT-002/READ_DT002_audit_20261023.md`).**
The stored reads of 2026-10-13 (`READ_DT002_stage2.md`, `READ_DT002_stage3_primary.md`, commit 0283614) reproduce line for line; the
reader has since gained a bootstrap interval on the mean paired difference (`m4_paired.py boot_mean_ci`, added for DT-003 W0.2), which
the stored read did not carry. (The script's unguarded seed detection exits under `set -e` when seeds 1–2 are absent; pass `SEEDS=0`.)

| quoted number | reader | exact estimand | value (seed 0) |
|---|---|---|---|
| "−0.011" (primary) | `m4_paired.py --prefix M6q- --kind P2C --k 40 --cluster-notes` | **median over the 150 shared test notes of the per-note difference** MISTILL − vanilla bf16 in own-heads P2C knock-in recovery at k = 40, where a note's value is the mean over its events above the 1-nat range gate of (knocked − corrupted) / (all − corrupted) | −0.011 |
| mean paired difference (not in the stored read) | same reader, bootstrap column | **mean over notes of the per-note difference**, percentile bootstrap over notes (10,000) | **−0.014 [−0.023, −0.006]** |
| "means 0.864 / 0.879" | same reader (`mean A / B`) | per-arm mean of the per-note means over the shared notes; their difference −0.015 is neither the median Δ (−0.011) nor the bootstrap mean Δ (−0.014): a median of differences is not a difference of means, and the mean of differences equals the difference of means only up to the shared-note set (here identical, so −0.015 vs −0.014 is rounding of the per-arm means) | 0.864 / 0.879 |
| "56 / 94, sign p 0.0024, Wilcoxon p 0.0022" | same reader | notes with a positive / negative difference; two-sided sign test; Wilcoxon signed-rank over notes; Clopper–Pearson win-rate interval [0.30, 0.46] | as quoted |
| "task −0.015 [−0.038, +0.008]" | `read_dt.py --reference vanilla_bf16_qwq` | per-note micro-F1 difference MISTILL − vanilla (seed-averaged per note; one seed here), paired bootstrap 95 % interval over notes, Wilcoxon p 0.227, n 150; beside it PSP@15 −0.015 [−0.035, +0.005], LAS −0.004 [−0.027, +0.017] | as quoted |
| levels 0.834 / 0.860 / 0.869 | `read_m4.py --prefix M6q-` | median over notes of the per-note mean P2C ki@40 for base / MISTILL / vanilla; random-set floors 0.033 / 0.047 / 0.046; each arm − base (paired): MISTILL +0.022 [+0.007, +0.038] (median +0.025; 89 / 61; p 0.027), vanilla +0.037 [+0.023, +0.051] (100 / 50) | as quoted |
| k = 8 and the other phases | `m4_paired.py` | P2C ki@8 MISTILL − vanilla −0.123 [−0.133, −0.113] (3 / 147); P2 ki@40 **+0.053 [+0.048, +0.058]** (145 / 5); P1 ki@40 −0.009 [−0.011, −0.007] | descriptive |
| M1 P2C 0.681 / 0.706 / 0.704 | `read_dt.py` | teacher-forced fraction-positive at QwQ's P2C events on the 113 closed, answer-valid test traces, base / vanilla / MISTILL | descriptive |
| DT-001 reference on the same instruments | `m4_paired.py --prefix M6-` | Qwen3-14B teacher, bf16 pair s0: P2C ki@40 +0.029 median Δ (102 / 48), ki@8 +0.130 | context |

**Confounds, as recorded (none resolved by the record):** one seed pair (seeds 1–2 are not owed on branch B by §1 and were not run);
λ = 0.1 transferred from the Qwen3-14B selection, not re-selected for QwQ's targets; QwQ's traces are longer and were capped (161 / 650 =
24.8 % cap hits at 16,384; `n_train` 377 of 500 against DT-001's 493 — fewer training notes and truncated reasoning on a quarter of
them); the pool construction (D1: `HD-QWQ`, ranked on 100 full-inventory traces, a disclosed deviation from DT-001's shortlist ranking;
D1′: `HD-QWQ-short`, ranked on the shortlist validation traces); the base student's own-heads level on QwQ's traces (0.834) sits above its
level on Qwen3-14B's (0.788), so k = 40 is nearer its ceiling here (k = 8 is far from it and goes the other way for both arms).

**What the D1′ gate tested and did not.** It tested one explanation for the diffuse, near-zero-margin targets — the pool's prompt
distribution — by re-ranking QwQ's heads on the training distribution and recomputing the targets: P2 region mass 0.097 → 0.142 (gate
≥ 0.2), |c| 0.086 → 0.090 (gate ≥ 0.5), against DT-001's 0.358 / 1.35 → FAIL, nothing trained. It did not test other pool constructions
(a margin-selected pool, a larger k, another τ), a λ re-selected for these targets, uncapped or length-matched traces, a matched
training-set size, or a second seed. Its thresholds are DT-001's observed range used as a development heuristic, which is why DT-004
records the target component statistics (m, |c|, m·c, entropy) and does not gate on them (E14).

**What the record rules out, and what it does not.** At seed 0 under this recipe it rules out an own-heads P2C k = 40 gain of the size
seen with Qwen3-14B when QwQ-32B supplies the events and the pool (the interval's upper bound is −0.006 against DT-001's +0.029), while the
read-side attention lift recurs (P1 +0.344, P2C +0.229) and a positive P2 effect exists (+0.053) — the attention-moves-while-the-causal-
gain-does-not dissociation that motivates DT-004's recovery-versus-behaviour framing. It does not show that event-local supervision fails
with QwQ in general (one seed, a transferred λ, capped traces, two pool constructions), and it does not bear on task transfer (B2)
except as a caution: a teacher's targets can be diffuse under the objective's own reading, so the component statistics are read before
training (DT-004 Stage 5, recorded not gated), λ is selected per task (E9), cap hits are reported as coverage, and the base student's
headroom on the new task's recovery estimand is measured at Stage 3 before the lock.
