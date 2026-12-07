<!-- Paper-facing account of DT-002, the second-teacher distillation (QwQ-32B → Qwen3-4B), rewritten to current state after each run (never appended). Plan: PLAN/DT-002-QWQ.md; run records and decisions: LOGBOOK.md; launchers and readers: scripts/dt002/README.md. The DT-001 account it extends is WALKTHROUGH/DISTILLATION.md. -->

# MISTILL with a second teacher — setup, design, metrics

> **Status (2026-10-13 18:20 ET): the smoke passed; the teacher's traces (§5.1), the targets, simulator and base pool (§5.2),
> the seed-0 task / LAS / M1 table (§5.3) and the own-heads primary readout (§5.4) are measured. Branch B: the own-heads
> gain does not recur with QwQ-32B. The base floor and the read side (§5.5) are running; §6–§7 follow.** §1–§4 state the
> setup, the design and the metrics as fixed in PLAN/DT-002-QWQ.md §1–§2 before any job. The question: with QwQ-32B's decision
> events and head pool, does MISTILL still raise the causal recovery of the contrastive decision in Qwen3-4B's own top
> heads, at no detected task cost at matched precision (the paper's R-D22 / R-D27 / R-D29 pattern)?

## 0. What this document is for

The ICLR 2027 revision (stamp `main` e5c12d0) shows the characterization recurs in QwQ-32B (App. H) and the transfer
with one teacher, Qwen3-14B. This document is the account from which the second-teacher distillation enters the paper:
one sentence in the abstract / §4.4 / §6 and a short App. H.x subsection with two tables (R-D30 task / LAS / M1, R-D31
own-heads recovery). Every number here is written by `scripts/paper_numbers_dt002.py` from the artifacts, as the rest of
the paper's numbers are.

## 1. Setup

**Teacher.** QwQ-32B (Qwen2.5 base, RL-trained reasoner; 64 layers × 40 heads, 8 KV heads, native window 40,960, YaRN ×4
as for Qwen3-14B). Chosen in the rebuttal by the smoke rule over DeepSeek-R1-Distill-Qwen-14B and Qwen3-32B (S2-C);
still Qwen-lineage, which the paper states. Tokenizer: the same 26 added tokens as Qwen3 (`<think>` 151667,
`</think>` 151668; `len(tok)` 151,669), identical to the student's on the inventory. Its chat template emits `<think>\n`
inside the prompt, so its generated text begins with the reasoning and carries only `</think>`; the traces are
normalized to Qwen3-14B's form (`"<think>\n" + text`) and the teacher-side passes load the model through
`models/QwQ-32B-dt002`, whose template omits the tag, so the token stream is identical to generation time (PLAN D8).

**Corpus and prompt.** DT-001's: `dtk` (500 training / 150 test notes, one note per patient, no diagnosis section) and
`tr006k` (the 100 characterization notes as validation), each with the RT-003 shortlist (K = 1,000 plus the category
siblings of the top 200; ≈ 30k-token prompts). Unchanged, so the only moving part is the teacher.

**Traces (TR-009 corpus, TR-009v validation).** Sampled with vLLM at the paper's decoding (temperature 0.6, top-p 0.95,
top-k 20, 16,384 generated-token cap, YaRN ×4, a per-example seed), tensor-parallel over two or four GPUs (PLAN D9; the
HF runner that produced TR-007 / TR-008 remains the slow path). The same validity filter as DT-001 selects the
training notes (`answer_valid & think_closed & not degenerate`); `n_train`, the cap-hit share and the retained-token
share are reported (§5.1). QwQ reasons about 2.4× longer than Qwen3-14B on the same notes.

**Student.** Qwen3-4B, as DT-001 (36 layers × 32 heads; YaRN ×2; bf16 parameters, no fp32 master copy, for both arms).

**Hardware and routing.** Traces on AICR `rtx-devel` (two RTX Pro 6000, TP = 2) or a Lambda 4× H100; targets on B200 /
H200 (the fp32 top-32 log-softmax and the worst mech notes exceed 95 GiB); training and evaluation on `rtx-devel`; the
own-heads chains on a Lambda H100 box or `rtx-batch`. Budget ≈ 65–75 GPU-h for seed 0 (PLAN §4).

## 2. What is distilled (design)

The objective is DT-001's, unchanged: `L = L_CoT + 0.1 (L_attn + L_inter)` per phase (k = 40, τ = 1.0, window 8, the
attention and interaction terms only; the write term stays removed), λ transferred from DT-001's bf16 selection (PLAN
D2, with a step-0 loss-scale gate). What changes is every teacher-side input:
- **Events:** QwQ's P1 / P2 / P2C events on its own traces, aligned to the student by character offset (`--event-mode
  char`; coverage reported as the paper's App. I table; ≈ 100% expected for Qwen3-4B).
- **Teacher head pool:** QwQ's full-inventory contrast rankings from the rebuttal characterization (HD-QWQ; top-40 per
  phase in layers 43–63) and its `P1_locus` set for the window (PLAN D1; DT-001 pooled Qwen3-14B's shortlist ranking,
  HD-002, and App. G shows the two rankings agree for that teacher — a disclosed deviation).
- **Logit targets:** QwQ's top-32 log-probabilities per trace position (`KL_MODE=topk`, PLAN D7; the pre-registered
  fallback is the cross-tokenizer path for both arms).
- **Student pool:** Qwen3-4B's own ranking on QwQ's validation traces (`HD-S-Qwen3-4B-qwq`), as DT-001 ranked it on
  Qwen3-14B's.

**Add-on D1′ (2026-10-13, after the seed-0 read; pre-registered in PLAN §6.3 before any run; the user's go).** The
pre-registered teacher pool was HD-QWQ's, ranked on 100 full-inventory traces (D1, the disclosed deviation from DT-001,
whose pool HD-002 was ranked on shortlist traces). §5.6 finds that this pool teaches a diffuse, one-head pattern with
no margin contribution on the shortlist prompts the student trains on. D1′ ranks QwQ's heads on the shortlist
validation traces (TR-009v), as HD-002 was ranked for the first teacher, recomputes the targets, applies a target-
statistics gate fixed in advance, and — only if it passes — trains one more MISTILL arm (`mech_qwqS`) read by the
unchanged rule against the same vanilla reference. Both results are reported, labelled by their pool; D1 stays the
pre-registered result. Nothing else changes (λ, k, τ, cap, notes, seed). **Outcome (2026-10-14 04:53 ET):** the gate
failed (§5.6: region mass 0.142 and margin contribution 0.090 against thresholds 0.2 / 0.5), so no `mech_qwqS` arm was
trained; the campaign's result is the pre-registered D1 one, and D1′ is reported as the test that excluded the pool
choice as its cause.

## 3. Baselines, and why these

- **Vanilla CoT-KD at matched precision** (`vanilla_bf16_qwq`): `L_CoT` on QwQ's traces with bf16 parameters, the paper's
  decisive comparison (R-D17 / R-D22: the task difference between the objectives is detected only when the precision
  differs).
- **The untrained student** (`base`), re-read on QwQ's traces and events: the floor for the own-heads recovery and M1.
- Not run (user's scope, 2026-10-12): fp32 pairs, SmolLM3-3B, RandHeads, λ re-selection. Each is a known chain and can
  be added later under the same names.

## 4. Metrics — what each tells us here

- **Task** (150 test notes, the student's own generations through vLLM): micro-F1 with per-note and corpus-level
  bootstrap intervals, the paper's tiers, valid rate; **LAS** against QwQ's own final answers with a simulator
  retrained on QwQ's traces (`DT-002/las_sim`; the 20k-char rationale truncation is shared by all arms and disclosed).
- **M1**: the student's margin at QwQ's decision events, teacher-forced on QwQ's test traces (the supervised readout).
- **M4 own-heads knock-in** (the pre-registered primary readout): heads ranked after training on the 100 validation
  traces (intact hook) and read on the 150 test notes at k = 8 / 40 against random floors, the 1-nat range gate, the
  donor being the next note's prompt plus its QwQ trace; seed-matched, note-clustered tests (sign and Wilcoxon over the
  150 notes; bootstrap-over-notes intervals).
- **M2 / M3**: the read side on the same heads (descriptive).
- The branch rule and what each branch does to the paper: PLAN §1.

## 5. Results

### 5.1 The teacher's traces (TR-009 / TR-009v) — measured 2026-10-12

| | TR-009 (650 corpus notes) | TR-009v (100 validation notes) | Qwen3-14B (TR-008 / TR-007) |
|---|---|---|---|
| closed `</think>` | 496 (76.3%) | 82 | 650 / 99 |
| hit the 16,384 cap (= degenerate = invalid) | 161 (24.8%) | 19 | 0 / 1 |
| `n_train` (train split, `answer_valid & think_closed & not degenerate`) | **377 of 500** | — | 493 |
| retained-token share (train) | 0.68 | — | ≈ 1 |
| generated tokens p50 / p90 / mean | 12,733 / 16,384 / 12,580 | 11,789 / 16,384 / — | 6,458 (mean, same notes) |
| teacher micro-F1 on the 150 test notes (invalid = empty) | **0.228** (0.276 on the 113 valid) | — | 0.227 |
| events per note P1 / P2 / P2C | 66.3 / 243.7 / 144.0 | 58.5 / 215.6 / 120.2 | 42.7 / 160.5 / 117.3 (TR-008); 40.8 / 155.6 / 106.3 (TR-007) |

QwQ-32B reasons 1.95× longer than Qwen3-14B on the same shortlist notes and a quarter of its traces do not close under
the shared cap, so the training set is 377 notes against DT-001's 493 (the pre-registered rule keeps the cap and
reports this; the user confirmed keeping the cap on 2026-10-13 — DT-001's learning curve shows the supervised effect
from 100 training notes, so the smaller set is inside the regime where it appeared). Its final answers score at
Qwen3-14B's level on the test split. Its traces carry ≈ 1.5× the decision events per note (P2C 144 vs 117), and
every event is realised in the student's tokenizer (coverage 100%, §5.2).

Sampler and provenance: vLLM 0.29.0 with the paper's decoding and a per-example seed; the HF runner (the path that
produced TR-007 / TR-008) agreed with it on closure and event counts on the two notes compared, at 5–27× the time.
Generated on a rented 2× H100 (125 notes) and Explorer H200s (575 + 100), merged, then normalized to Qwen3-14B's form
(`"<think>\n" + text`; the token identity holds on 750 / 750 traces). Readouts: `artifacts/TR-009/READOUT.json`,
`artifacts/TR-009v/READOUT.json`; cost ≈ 25 GPU-h for 9.3M generated tokens.

### 5.2 Targets, coverage and the student's own pool — measured 2026-10-12 / 13

| | value | DT-001 (Qwen3-14B teacher) |
|---|---|---|
| notes with logit targets (valid traces, train + test) | 489 (377 + 112) | 639 (DT-000/targets_dtk) |
| notes with mech targets (trainable train notes) | **377** | 493 (DT-001/targets_mech_dtk) |
| teacher pool (D1) | HD-QWQ full-inventory top-40 per phase: P1 / P2 / P2C / locus over 17 / 16 / 14 / 14 layers, all in L32–63 | HD-002 shortlist top-40 |
| decision events supervised, P1 / P2 / P2C | 22,140 / 81,356 / 44,475 (58.7 / 215.8 / 118.0 per note) | — |
| supervised rows per note, P1 window + P2 | 528 + 334 = 862 | ≈ 655 |
| events realised in the student's tokenizer (char mode) | 100% in every phase, every note | ≈ 100% |
| self-check (loss with student = teacher) | 0.0 on every file; every top-32 id < 151,669 | — |

The base student's own pool on QwQ's validation traces (`HD-S-Qwen3-4B-qwq`, the arm's w^S) is nearly the pool it has
on Qwen3-14B's traces: the top-40 heads overlap in 36 / 38 / 37 of 40 for P1 / P2 / P2C (top-8: 6 / 7 / 6), and L35H25
ranks first in every phase under both teachers. So which student heads carry the decision is set by the student, not
by the teacher whose events define the decision; what changes with the teacher is the events themselves (≈ 1.5× as
many per note) and the teacher-side pool the targets are read through.

The LAS simulator (D6) is Qwen3-1.7B trained on QwQ's training traces with DT-000's recipe (383 answer-valid, closed
train notes × with / without rationale = 766 rows, 2 epochs; final loss 0.53). It and the targets were computed on
Explorer H200s (the AICR B200 queue was two days deep) and copied to AICR.

**Step-0 loss scale (D2).** On the 14-note smoke the mech terms at the first step were P1 1.17 / P2 1.13 against
DT-001's 1.05 / 1.45 (within 2×, so λ = 0.1 / 0.1 transfers); the P2 term is carried by its attention part (1.11 vs
0.57) while its interaction part is small (0.02 vs 0.88).

### 5.3 Main table (R-D30) — measured 2026-10-13, seed 0

All three students were evaluated on TR-009's 150 test notes with the same pipeline: their own generations through
vLLM at the teacher's decoding (16,384 cap, YaRN ×2); LAS with the DT-002 simulator and one shared note-only cache;
M1 teacher-forced at QwQ's events on the 113 test traces that closed (37 hit the cap); all on AICR RTX Pro 6000s.
The tables below are written by `scripts/read_dt.py --markdown` (the command is in §7) and pasted unedited.

**Task metrics (external).**

| student / arm | seeds | micro-F1 | micro-P | micro-R | macro-F1 | head macro-F1 | tail macro-F1 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.093 | 0.160 | 0.065 | 0.034 | 0.059 | 0.036 |
| Qwen3-4B__vanilla_bf16_qwq | 1 | 0.144 | 0.232 | 0.105 | 0.052 | 0.100 | 0.048 |
| Qwen3-4B__mech_qwq | 1 | 0.134 | 0.217 | 0.097 | 0.048 | 0.093 | 0.041 |

**Ranking and propensity-scored metrics.**

| student / arm | seeds | P@8 | P@15 | R@8 | R@15 | PSP@8 | PSP@15 | PSnDCG@8 | PSnDCG@15 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.113 | 0.067 | 0.058 | 0.063 | 0.084 | 0.064 | 0.082 | 0.072 |
| Qwen3-4B__vanilla_bf16_qwq | 1 | 0.162 | 0.107 | 0.094 | 0.115 | 0.123 | 0.109 | 0.116 | 0.110 |
| Qwen3-4B__mech_qwq | 1 | 0.158 | 0.099 | 0.088 | 0.101 | 0.115 | 0.094 | 0.097 | 0.088 |

**Fidelity to the teacher.**

| student / arm | seeds | teacher-trace PPL | BLEU-4 | LAS | F1(note+rationale) | F1(note) |
|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 2.226 | 0.039 | 0.052 | 0.082 | 0.030 |
| Qwen3-4B__vanilla_bf16_qwq | 1 | 1.891 | 0.129 | 0.117 | 0.147 | 0.030 |
| Qwen3-4B__mech_qwq | 1 | 1.901 | 0.129 | 0.114 | 0.143 | 0.030 |

**Generation behaviour.**

| student / arm | seeds | valid rate | hit-cap rate | mean gen tokens |
|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.987 | 0.013 | 4575 |
| Qwen3-4B__vanilla_bf16_qwq | 1 | 0.767 | 0.233 | 11836 |
| Qwen3-4B__mech_qwq | 1 | 0.740 | 0.260 | 12125 |

**Mechanism M1 — P(margin > 0) at teacher events, and median margin (nats).**

| student / arm | seeds | P1 pos | P1 med | P2 pos | P2 med | P2C pos | P2C med | NULL pos | NULL med |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.772 | 4.47 | 0.616 | 1.34 | 0.681 | 1.75 | 0.015 | -4.80 |
| Qwen3-4B__vanilla_bf16_qwq | 1 | 0.795 | 2.59 | 0.646 | 1.00 | 0.706 | 1.50 | 0.014 | -4.79 |
| Qwen3-4B__mech_qwq | 1 | 0.793 | 2.55 | 0.642 | 0.97 | 0.704 | 1.50 | 0.013 | -4.66 |

**Mechanism M1 — P(margin > 0) restricted to events whose target is a gold code.**

| student / arm | seeds | P1 gold | P2 gold | P2C gold |
|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.820 | 0.689 | 0.771 |
| Qwen3-4B__vanilla_bf16_qwq | 1 | 0.855 | 0.740 | 0.796 |
| Qwen3-4B__mech_qwq | 1 | 0.855 | 0.729 | 0.787 |

**Gap-to-teacher recovered on micro-F1** — (arm − base) / (teacher − base), teacher = 0.228.

| student | arm | micro-F1 | recovered |
|---|---|---|---|
| Qwen3-4B | vanilla_bf16_qwq | 0.144 | 0.38 |
| Qwen3-4B | mech_qwq | 0.134 | 0.31 |

**Paired comparisons vs vanilla_bf16_qwq** — same 150 test notes, seed-averaged per note; bootstrap 95% CI and Wilcoxon on the per-note differences.

| student / arm | metric | Δ | 95% CI | Wilcoxon p | n |
|---|---|---|---|---|---|
| Qwen3-4B__base | micro_f1 | -0.051 | [-0.072, -0.029] | 1.30e-05 | 150 |
| Qwen3-4B__base | P@15 | -0.040 | [-0.056, -0.021] | 2.06e-05 | 150 |
| Qwen3-4B__base | PSP@15 | -0.045 | [-0.063, -0.027] | 6.21e-06 | 150 |
| Qwen3-4B__base | bleu4_mean | -0.090 | [-0.098, -0.083] | 5.23e-26 | 150 |
| Qwen3-4B__base | LAS | -0.065 | [-0.090, -0.040] | 1.18e-06 | 150 |
| Qwen3-4B__mech_qwq | micro_f1 | -0.015 | [-0.038, +0.008] | 2.27e-01 | 150 |
| Qwen3-4B__mech_qwq | P@15 | -0.008 | [-0.028, +0.013] | 4.90e-01 | 150 |
| Qwen3-4B__mech_qwq | PSP@15 | -0.015 | [-0.035, +0.005] | 2.30e-01 | 150 |
| Qwen3-4B__mech_qwq | bleu4_mean | -0.001 | [-0.007, +0.006] | 5.77e-01 | 150 |
| Qwen3-4B__mech_qwq | LAS | -0.004 | [-0.027, +0.017] | 7.11e-01 | 150 |

**Reading.** At matched precision the second teacher reproduces the paper's task pattern: MISTILL − CoT-KD is −0.015
micro-F1 with a 95% interval of [−0.038, +0.008] (Wilcoxon p 0.23, n = 150), so no task cost is detected, and LAS is
level (−0.004, [−0.027, +0.017]). Both trained arms clear the base by about 0.05 micro-F1 and learn QwQ's length:
mean generations of ≈ 12k tokens and a quarter of them at the cap, against 4.6k and 1% for the base. Unlike DT-001,
M1 at the teacher's events is level between the arms (P2C 0.704 vs 0.706) — the supervised read-out does not lead
here; whether the causal recovery in the student's own heads moves is §5.4's question and the pre-registered decider.
Seed 0 only; the user kept the cap (D3, n_train 377).

**Paired per note, MISTILL vs vanilla bf16 (`scripts/pilot_compare.py paired`; notes where MISTILL is ahead / behind,
ties excluded; exact sign test), against DT-001's seed-0 bf16 pair with the first teacher:**

| readout | QwQ-32B teacher | Qwen3-14B teacher (DT-001) |
|---|---|---|
| task, per-note F1 (n 150) | 55 / 65, p 0.41, mean −0.015 | 74 / 57, p 0.16, mean +0.015 |
| M1 P1, per-note frac(margin > 0) | 29 / 34, p 0.61, −0.003 (n 113) | 15 / 44, p 0.0002, −0.007 (n 147) |
| M1 P2 | 31 / 63, p 0.0013, −0.0035 | 56 / 66, p 0.42, −0.002 |
| M1 P2C | 41 / 48, p 0.53, −0.0003 | **117 / 11, p < 10⁻⁴, +0.033** |

The one change of substance is the P2C row: with Qwen3-14B MISTILL led vanilla on 117 of 128 non-tied notes, with
QwQ-32B it does not lead. Vanilla's P2 edge here is consistent but small (0.35 percentage points of events per note),
like DT-001's P1 edge in vanilla's favour. A candidate cause, not tested: the interaction part of the P2 term carried
almost nothing with QwQ's pools (0.02 at the first step vs 0.88 with Qwen3-14B's), so the objective mostly matched
pooled attention and exerted little pressure on the pooled heads' contribution to the decision margin.

### 5.4 Own-heads recovery (R-D31) — measured 2026-10-13, seed 0: branch B

Each arm's own heads were ranked on QwQ's 100 validation traces (HD-S on the trained checkpoint, intact hook) and read
by knock-in on TR-009's 150 test notes (donor = the next note's prompt and QwQ trace; k = 8 / 40; random-set floors;
1-nat range gate). Generated by `scripts/read_m4.py` and `scripts/m4_paired.py` (§7) into
`DT-002/READ_DT002_stage3_primary.md` and pasted unedited; the teacher row is QwQ-32B's full-inventory cell (HD-QWQ,
100 validation notes; `read_m4.py` labels any teacher row "HD-002").

**M4 causal recovery** — knock-in into a donor context at each arm's own global top-k, held-out test notes; `rand` is the random-set control.

| arm | notes | P1 ki@8 | P1 ki@40 | P1 ki@40 rand | P1 nec@40 | P2C ki@40 | P2C ki@40 rand | P2 ki@40 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 150 | 0.826 | 0.973 | 0.059 | 1.883 | 0.834 | 0.033 | 0.709 |
| Qwen3-4B__mech_qwq__s0 | 150 | 0.723 | 0.966 | 0.061 | 3.301 | 0.860 | 0.047 | 0.833 |
| Qwen3-4B__vanilla_bf16_qwq__s0 | 150 | 0.825 | 0.977 | 0.067 | 2.995 | 0.869 | 0.046 | 0.777 |
| teacher (HD-002, val) | 100 | 0.601 | 0.895 | 0.029 | 1.645 | 0.723 | 0.001 | 0.696 |

**Pre-registered primary: MISTILL − vanilla bf16, own-heads P2C ki@40, note-clustered.**

```
M4 P2C ki@40 global, paired per note (first − second)
  Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.864 / 0.879  median Δ -0.011  higher 56 lower 94  p 0.0024  CI [0.30, 0.46]
  note-clustered (150 notes, mean of 1 pairs per note; Wilcoxon p 0.0022) n 150  mean nan / nan  median Δ -0.011  higher 56 lower 94  p 0.0024  CI [0.30, 0.46]
```

**Each arm − base (descriptive), P2C ki@40 and ki@8.**

```
mech_qwq__s0           ki@40    Qwen3-4B__mech_qwq__s0 − Qwen3-4B__base          n 150  mean 0.864 / 0.842  median Δ +0.025  higher 89 lower 61  p 0.027  CI [0.51, 0.67]
mech_qwq__s0           ki@8     Qwen3-4B__mech_qwq__s0 − Qwen3-4B__base          n 150  mean 0.370 / 0.527  median Δ -0.141  higher 2 lower 148  p 1.6e-41  CI [0.00, 0.05]
vanilla_bf16_qwq__s0   ki@40    Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__base  n 150  mean 0.879 / 0.842  median Δ +0.038  higher 100 lower 50  p 5.4e-05  CI [0.59, 0.74]
vanilla_bf16_qwq__s0   ki@8     Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__base  n 150  mean 0.493 / 0.527  median Δ -0.024  higher 55 lower 95  p 0.0014  CI [0.29, 0.45]
```

**Descriptive: k = 8 and the other phases — QwQ-32B teacher (`M6q-`), then DT-001's Qwen3-14B teacher on its `M6-` cells.**

```
M6q-  P2C  ki@40    Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.864 / 0.879  median Δ -0.011  higher 56 lower 94  p 0.0024  CI [0.30, 0.46]
M6q-  P2C  ki@8     Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.370 / 0.493  median Δ -0.119  higher 3 lower 147  p 7.9e-40  CI [0.00, 0.06]
M6q-  P1   ki@40    Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.966 / 0.975  median Δ -0.009  higher 26 lower 124  p 1.7e-16  CI [0.12, 0.24]
M6q-  P1   ki@8     Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.723 / 0.826  median Δ -0.102  higher 0 lower 150  p 1.4e-45  CI [0.00, 0.02]
M6q-  P2   ki@40    Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.827 / 0.774  median Δ +0.052  higher 145 lower 5  p 8.6e-37  CI [0.92, 0.99]
M6q-  P2   ki@8     Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 0.278 / 0.382  median Δ -0.101  higher 0 lower 150  p 1.4e-45  CI [0.00, 0.02]
M6-   P2C  ki@40    Qwen3-4B__mech__s0 − Qwen3-4B__vanilla_bf16__s0  n 150  mean 0.865 / 0.832  median Δ +0.029  higher 102 lower 48  p 1.2e-05  CI [0.60, 0.75]
M6-   P2C  ki@8     Qwen3-4B__mech__s0 − Qwen3-4B__vanilla_bf16__s0  n 150  mean 0.605 / 0.478  median Δ +0.130  higher 143 lower 7  p 4.3e-34  CI [0.91, 0.98]
M6-   P1   ki@40    Qwen3-4B__mech__s0 − Qwen3-4B__vanilla_bf16__s0  n 150  mean 0.955 / 0.949  median Δ +0.007  higher 97 lower 53  p 0.00041  CI [0.56, 0.72]
M6-   P1   ki@8     Qwen3-4B__mech__s0 − Qwen3-4B__vanilla_bf16__s0  n 150  mean 0.732 / 0.744  median Δ -0.010  higher 52 lower 98  p 0.00022  CI [0.27, 0.43]
M6-   P2   ki@40    Qwen3-4B__mech__s0 − Qwen3-4B__vanilla_bf16__s0  n 150  mean 0.736 / 0.749  median Δ -0.015  higher 49 lower 101  p 2.6e-05  CI [0.25, 0.41]
M6-   P2   ki@8     Qwen3-4B__mech__s0 − Qwen3-4B__vanilla_bf16__s0  n 150  mean 0.306 / 0.294  median Δ +0.012  higher 102 lower 48  p 1.2e-05  CI [0.60, 0.75]
```

**Reading (pre-registered, PLAN §1).** The primary readout is negative: in the student's own top-40 heads MISTILL
recovers less of the contrastive decision than CoT-KD at matched precision (per-note mean 0.864 vs 0.879, median
difference −0.011, MISTILL ahead on 56 of 150 notes, sign p 0.0024, Wilcoxon p 0.0022). With no detected task
difference (§5.3) this is **branch B: the own-heads gain is specific to the Qwen3-14B teacher's events and head pool**.
By the seed rule the campaign stops at seed 0 and the result is reported as single-seed.

**What the descriptive cells add.** With Qwen3-14B as teacher MISTILL's gain sat at P2C and was largest in the top 8
heads (+0.130, 143 / 7 notes). With QwQ-32B the P2C picture reverses at both sizes (−0.011 at k = 40, −0.119 at k = 8,
3 / 147), and MISTILL's own heads instead carry more of the all-code P2 decision when 40 are restored (+0.052, 145 / 5)
but less when 8 are (−0.101, 0 / 150) — the decision is spread over more of its heads rather than concentrated in its
top few. MISTILL's own top-40 P2C level is the same as with the first teacher (0.864 vs 0.865); what moved is CoT-KD's
(0.879 on QwQ's traces vs 0.832 on Qwen3-14B's) — the two cells read different traces and events, so this is a
description, not a test. Together with M1 (§5.3: no P2C lead) and the training terms (the interaction part of the P2
term ≈ 0.02 with QwQ's pools against 0.88 with Qwen3-14B's), one consistent but untested account is that with QwQ's
pools the objective matched pooled attention without pressing the pooled heads' contribution to the decision margin.

**The floor.** The untrained student's own top-40 heads already recover 0.834 of the contrastive decision on QwQ's traces
(0.788 on Qwen3-14B's, DT-001 §5.4), and its top 8 recover 0.527. Both trained arms rise above the floor at k = 40 (MISTILL
+0.025, 89 / 61 notes, p 0.027; vanilla +0.038, 100 / 50, p 5 × 10⁻⁵) and both fall below it at k = 8 (vanilla −0.024,
55 / 95; MISTILL −0.141, 2 / 148): training on QwQ's traces spreads the decision over more of the student's heads, and
MISTILL's objective — which with this pool matched a diffuse, one-head-dominated target (§5.6) — spread it most.

### 5.5 Read side (M2 / M3) — measured 2026-10-13, seed 0: the attention gain recurs, the causal gain does not

M2 is the median lift of an arm's own top heads' attention onto the decision's region (the emitted chapter's inventory
lines at P1; the code's own line, earlier mentions and prefix at P2C) over the block prior, with a random-head group
beside it; M3 is the share of the top P2C heads' attention on earlier mentions of the near-miss against the code's own.
Generated by `scripts/read_mech.py` and `m4_paired.py --m2` into `DT-002/READ_DT002_stage3_readside.md`; pasted
unedited (the teacher row's M2 / M3 are blank: no read side was run on HD-QWQ, PLAN §3).

| arm | notes | M2 P1 lift top (rand), won | M2 P2C lift top (rand), won | M3 P2C near-miss / own (rand) | M3 top head: near-miss/own | M5 locus median [p10, p90] | M5 at q / window / inherited |
|---|---|---|---|---|---|---|---|
| teacher (HD-002) | — | — | — | — | — | 10 [2, 48] | 0.02 / 0.35 / 0.18 |
| Qwen3-4B__base | 150 | 1.72 (0.71), 150/150 | 2.55 (1.15), 150/150 | 0.068 / 0.036 (0.013) | L24H21 0.241/0.089 | — | — |
| Qwen3-4B__mech_qwq__s0 | 150 | 2.07 (0.85), 150/150 | 3.52 (1.38), 150/150 | 0.065 / 0.048 (0.014) | L24H21 0.194/0.072 | — | — |
| Qwen3-4B__vanilla_bf16_qwq__s0 | 150 | 1.72 (0.64), 150/150 | 3.25 (1.22), 150/150 | 0.076 / 0.051 (0.023) | L34H30 0.250/0.139 | — | — |

**M2 at P1, arm vs arm, paired on the same notes** (sign test on the per-note lift of the arm's own top-16 P1 heads; within a student only).

| comparison | median Δ lift | notes higher | sign p | 95% CI on the win rate |
|---|---|---|---|---|
| Qwen3-4B__mech_qwq__s0 − Qwen3-4B__base | +0.399 | 142/150 | 0.000 | [0.90, 0.98] |
| Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__base | +0.050 | 89/150 | 0.027 | [0.51, 0.67] |
| Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__mech_qwq__s0 | -0.345 | 5/150 | 0.000 | [0.01, 0.08] |

**M2 at P2C, arm vs arm, paired on the same notes** (sign test on the per-note lift of the arm's own top-16 P2C heads; within a student only).

| comparison | median Δ lift | notes higher | sign p | 95% CI on the win rate |
|---|---|---|---|---|
| Qwen3-4B__mech_qwq__s0 − Qwen3-4B__base | +1.002 | 144/150 | 0.000 | [0.91, 0.99] |
| Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__base | +0.770 | 142/150 | 0.000 | [0.90, 0.98] |
| Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__mech_qwq__s0 | -0.229 | 20/150 | 0.000 | [0.08, 0.20] |

**M2 read-side lift, paired per note, note-clustered (first − second).**

```
P1     Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 2.113 / 1.773  median Δ +0.344  higher 145 lower 5  p 8.6e-37  CI [0.92, 0.99]
P2C    Qwen3-4B__mech_qwq__s0 − Qwen3-4B__vanilla_bf16_qwq__s0 n 150  mean 3.681 / 3.446  median Δ +0.229  higher 130 lower 20  p 6e-21  CI [0.80, 0.92]
P1     Qwen3-4B__mech_qwq__s0 − Qwen3-4B__base          n 150  mean 2.113 / 1.729  median Δ +0.401  higher 142 lower 8  p 7.8e-33  CI [0.90, 0.98]
P2C    Qwen3-4B__mech_qwq__s0 − Qwen3-4B__base          n 150  mean 3.681 / 2.619  median Δ +1.008  higher 144 lower 6  p 2.1e-35  CI [0.91, 0.99]
P1     Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__base  n 150  mean 1.773 / 1.729  median Δ +0.051  higher 89 lower 61  p 0.027  CI [0.51, 0.67]
P2C    Qwen3-4B__vanilla_bf16_qwq__s0 − Qwen3-4B__base  n 150  mean 3.446 / 2.619  median Δ +0.771  higher 142 lower 8  p 7.8e-33  CI [0.90, 0.98]
```

**The same instrument on DT-001 (Qwen3-14B teacher, `M6-` cells, seed 0; the base row there is the untrained student on Qwen3-14B's traces).**

| arm | notes | M2 P1 lift top (rand), won | M2 P2C lift top (rand), won | M3 P2C near-miss / own (rand) | M3 top head: near-miss/own | M5 locus median [p10, p90] | M5 at q / window / inherited |
|---|---|---|---|---|---|---|---|
| teacher (HD-002) | 100 | 3.04 (1.25), 99/100 | 3.38 (1.95), 93/100 | 0.054 / 0.030 (0.013) | L30H11 0.263/0.088 | 9 [2, 60] | 0.01 / 0.27 / 0.35 |
| Qwen3-4B__base | 150 | 1.74 (0.68), 150/150 | 2.56 (1.17), 150/150 | 0.074 / 0.041 (0.026) | L24H21 0.263/0.109 | 8 [1, 47] | 0.03 / 0.29 / 0.28 |
| Qwen3-4B__mech__s0 | 150 | 2.26 (0.77), 149/150 | 3.65 (1.56), 148/150 | 0.067 / 0.053 (0.023) | L24H21 0.231/0.088 | 7 [1, 39] | 0.02 / 0.24 / 0.20 |
| Qwen3-4B__vanilla_bf16__s0 | 150 | 2.12 (0.85), 150/150 | 3.36 (1.53), 150/150 | 0.077 / 0.056 (0.022) | L34H30 0.242/0.157 | — | — |

**Reading (descriptive).** MISTILL raises its own heads' attention onto the decision's region with either teacher — at P1
by +0.344 (145 / 5 notes) with QwQ-32B and +0.218 (130 / 20) with Qwen3-14B, at P2C by +0.229 (130 / 20) and +0.314
(122 / 28). What does not recur is the causal half (§5.4): with Qwen3-14B the better-attending heads also restored more of
the contrastive decision (+0.029), with QwQ-32B they restore less (−0.011). The objective's attention term transfers
across teachers; its effect on what the heads contribute to the decision does not. This is the pattern the training
terms predicted (the interaction part of the P2 term, which ties the pooled heads' region mass to their share of the
decision margin, carried ≈ 0.02 with QwQ's pools against 0.88 with Qwen3-14B's), but the link is not tested.

**The floor.** The untrained student's own heads read the decision's region the same way on either teacher's traces
(lifts 1.72 / 2.55 on QwQ's, 1.74 / 2.56 on Qwen3-14B's); both trained arms raise it (MISTILL − base P1 +0.401, 142 / 8,
P2C +1.008, 144 / 6; vanilla − base +0.051, 89 / 61, and +0.771, 142 / 8). Stage 3 is complete; the add-on D1′
closed at its gate without training (§5.6).

### 5.6 Why the gain did not recur — diagnosis from the stored targets, and the D1′ test (diagnosis 2026-10-13 20:57 ET; D1′ gate 2026-10-14 04:53 ET; no new training)

Candidate causes, in the order they were ruled on. (1) *The interaction term was inert* (≈ 0.02 at the first step
against 0.88 with Qwen3-14B). Not sufficient: with the first teacher the attention-only objective kept the gain
(DT-001 §5.8, 0.861 vs vanilla 0.834), and here the attention gain did transfer (§5.5). (2) *λ, k, τ.* DT-001's
ablations put the readout within noise across λ 0.03–0.1, k 8–100 and τ 0.5–2; not the lever. (3) *The student's own
pool.* Its ranking on QwQ's traces is the ranking on Qwen3-14B's (§5.2). (4) *What the teacher's pool teaches.* The
stored targets differ in kind, not degree (first two columns against the last). (5) *Whether that is the pool choice or
the teacher.* The add-on D1′ (§2; PLAN §6.3) re-ranked QwQ's heads on the shortlist validation traces, as HD-002 was
ranked for the first teacher, recomputed the targets with that pool and applied a gate fixed before the run: train again
only if the P2 region-mass median reaches 0.2 and the margin-contribution median 0.5, the first teacher's range.

| per supervised event, median over the first 60 train notes | QwQ-32B, HD-QWQ (D1: full-inventory ranking) | QwQ-32B, HD-QWQ-short (D1′: shortlist ranking) | Qwen3-14B, HD-002 (shortlist ranking) |
|---|---|---|---|
| region mass of the pooled attention, P2 / P1 | 0.097 / 0.052 | 0.142 / 0.093 | 0.358 / 0.094 |
| pooled set's contribution to the margin \|c\|, P2 / P1 | 0.086 / 0.113 | 0.090 / 0.200 | 1.35 / 0.28 |
| interaction target m·c, P2 | +0.0015 | +0.0028 | +0.32 |
| pooled-attention entropy over buckets, P2 / P1 | 5.3 / 4.0 nats | 4.7 / 3.9 | 2.6 / 3.3 |
| pool weight on its top head, P1 / P2 / P2C | 0.53 / 0.66 / 0.41 | 0.32 / 0.45 / 0.31 | 0.25 / 0.30 / 0.22 |
| top head per phase | L63H28 for all three | L45H11 / L63H28 / L63H28 | L27H11 / L39H10 / L39H29 |
| the teacher's own knock-in recovery at this pool, P2C k = 40 | 0.72 | not run (the ranking is the same) | 0.85 |

With QwQ's pool the student was taught a diffuse attention pattern with a tenth of the region mass, dominated by one
final-layer head that tops every phase, and an interaction target of zero — an instruction that its pooled heads
contribute nothing to the decision margin. That the student's own top heads then attend more to the region (§5.5) yet
carry less of the decision (§5.4) is what that supervision predicts.

**The D1′ test puts this on the teacher, not on the pool.** QwQ's ranking on the shortlist traces (`HD-QWQ-short`, 100
notes) overlaps its full-inventory ranking in 35 / 32 / 36 of 40 heads (P1 / P2 / P2C) and keeps L63H28 at the top of
P2 and P2C; the pool is less concentrated, and the recomputed targets gain a third in region mass (0.097 → 0.142) and
nothing in margin contribution (0.086 → 0.090). Both stay an order of magnitude below the first teacher's and below the
gate — **it failed (2026-10-14 04:53 ET)** and, as pre-registered, no arm was trained with the new pool. The account
for the paper is therefore mechanistic: as the objective reads it, QwQ-32B's top-ranked heads carry the decision's
region weakly and contribute ≈ 0 to its margin at the supervised events (the teacher recovers 0.72 of its own decision
at this pool, against Qwen3-14B's 0.85), so the mechanism objective has little decision-specific signal to transfer from
this teacher, and the student receives the attention pattern (§5.5) without the causal gain (§5.4). Not tested and not
claimed: whether another pool construction (selected by margin contribution rather than by knock-out contrast, or a
larger k) would change this.

## 6. What the paper should say — DRAFT FOR THE USER'S REVIEW (written 2026-10-14 05:05 ET after the D1′ gate; nothing in the paper has been changed, PLAN §8)

**Scope of the change.** The paper's distillation claims (abstract, contribution (3), §4.4, the conclusion) are made for
the Qwen3-14B teacher and nowhere assert that the own-heads gain recurs with another teacher; the characterization's
recurrence in QwQ-32B (App. "second", rebuttal S2-C, branch A) is a separate claim and stands. Branch B therefore
retracts nothing. It adds the second-teacher distillation as a reported negative with its mechanistic explanation, and
scopes the two sentences that now read as general (the conclusion's "raises the contrastive decision's causal
recovery", the limitations' "two reasoners of one lineage"). Proposed edits, one place each, numbers only through
`scripts/paper_numbers_dt002.py` (macros `Qwq.*`; `QwqS.*` for the D1′ column):

1. **§4.4, one closing paragraph** after the fp32 comparison: *"With a second teacher, QwQ-32B, supplying the traces,
   the events and the head pool (Appendix N), the task score again shows no detected cost (\NQwqTaskDelta
   [\NQwqTaskLo, \NQwqTaskHi]) and the attention lift in the student's own top heads recurs (\NQwqMTwoPOne,
   \NQwqMTwoPTwoC), but the own-heads knock-in gain does not (\NQwqOwnDelta over bf16 \vanillakd, higher on
   \NQwqOwnHigher of 150 notes, $p$ \NQwqOwnP, note-clustered; one seed). The stored targets say why: QwQ's pooled heads
   carry a tenth of Qwen3-14B's region mass at the supervised events and contribute ≈ 0 to the decision margin
   (\NQwqTargetMass vs \NDtTargetMass; \NQwqTargetC vs \NDtTargetC), and re-ranking the pool on the training distribution
   leaves both where they are (\NQwqSTargetMass, \NQwqSTargetC). What \mistill{} transfers is the teacher's decision as
   its pooled heads carry it; where they carry little of it, the attention pattern transfers and the causal gain does
   not."*
2. **Limitations**, replace *"The study covers two reasoners of one lineage, ..."* by *"The study covers two reasoners of
   one lineage, ...; the own-heads gain is shown for one teacher, and with QwQ-32B as teacher the attention lift
   transfers but the causal gain does not (Appendix N)."*
3. **Conclusion**, after *"...with no detected task cost at matched precision"*: *"— when the teacher's decision is
   concentrated in its pooled heads; with a teacher whose top-ranked heads carry little of the decision's margin
   (QwQ-32B), the attention pattern transfers and the causal gain does not."*
4. **Contribution (3)** (the user's call whether the list carries a negative): append *"..., and a second teacher on
   which the attention transfers and the causal gain does not, with the target statistics that separate the two cases."*
5. **Abstract**: no change proposed (it makes no second-teacher distillation claim). If the user wants one clause:
   *"; with a second teacher the attention pattern transfers but the causal gain does not."*
6. **Appendix N (new), "A second teacher for distillation: QwQ-32B → Qwen3-4B".** (a) Protocol and disclosed
   deviations: the pool from the full-inventory ranking (D1) with the shortlist re-ranking as the add-on (D1′, added
   after the seed-0 read, gate fixed before the run; neither replaces the other), trace normalization (D8), vLLM
   sampling (D9), the 16,384 cap with n_train 377 / 500 and retained-token share 0.68 (D3), char events (D4), the base
   student re-read on QwQ's traces as the floor (D5), the simulator retrained on TR-009 (D6), top-32 KL (D7), λ
   transferred (D2). (b) Table R-D30 = §5.3 (task / LAS / M1, three arms, intervals). (c) Table R-D31 = §5.4 (own-heads
   ki@40 / ki@8 at P2C / P2 / P1, paired against vanilla and against the base; the read side M2 / M3 of §5.5). (d) The
   target-component table of §5.6 with its three columns and the gate (R-D32). (e) Result ids, artefact paths, seeds
   (one), and the statement that seeds 1–2 were not run because the pre-registered reading did not call for them.
7. **RESULTS_INDEX**: R-D30, R-D31, R-D32 with the artefact paths (`DT-002/`, `HD-S-*-qwq`, `M6q-*`, `HD-QWQ-short`,
   `TR-009`, `TR-009v`); App. M's list.
8. **Not to say:** that the transfer "fails with QwQ-32B" in general (one student, one seed, one pool construction; the
   D1′ gate excludes the pool's prompt distribution as the cause, not every pool); that the inert interaction term is
   the cause (DT-001's attention-only ablation kept the gain); anything about seeds 1–2.

## 7. Reproducing — as run, 2026-10-12 → 14 (launchers in `scripts/dt002/`, each documented in its README; job records in the LOGBOOK)

Every step writes under `$MISTILL_DURABLE/artifacts/` on AICR (`${AICR_DURABLE}/artifacts`) and is
mirrored to Explorer (`${EXPLORER_DURABLE}/artifacts`); a step that ran on Explorer or a rented box was pulled
to AICR and verified by containment before the next step read it.

1. **Teacher model dir (D8).** `bash scripts/dt002/make_model_dir.sh` → `models/QwQ-32B-dt002` (symlinked weights, a
   chat template without the trailing `<think>\n`).
2. **Traces (Stage 1b).** `scripts/vllm_generate.py` (vLLM 0.29.0, paper decoding, per-example seed, YaRN ×4,
   16,384-token cap): the smoke, the D3 cap gate on the first 50 corpus notes and shard 0/8 of the corpus on a Lambda
   2×H100 (`lambda_tr009.sh`, TP = 2), the remaining corpus shards and the validation set as single-H200 data-parallel
   jobs on Explorer (`tr009_explorer_dp.sbatch` and single-GPU jobs; TP = 4 hangs there); merged on AICR
   (`~/bin/pull_tr009_explorer.sh`), then `tr009_pack.py` → `tr009_normalize.py` (D8; `NORMALIZED.json`) →
   `tr009_read.py` (`TR-009/READOUT.json`: closure, cap hits 161 / 650, n_train 377, QwQ's test F1, events vs TR-008).
   Same for TR-009v (`tr006k`, 100 notes).
3. **Targets, simulator, base pool (Stage 1c).** `bash scripts/dt002/dt002_targets.sh logit` and `… mech`
   (Explorer H200, `MODEL_NAME=QwQ-32B-dt002 HD_RUN=REBUTTAL/S2-C/HD-QWQ K=40 TAU_SCALE=1.0 WINDOW=8 EVENT_MODE=char
   YARN_FACTOR=4.0`) → `DT-002/targets_dtk`, `DT-002/targets_mech_dtk`; `python scripts/dt002/check_targets_self.py`
   (self-loss < 1e-6, 64 × 40 heads, vocab bound). `sbatch scripts/dt002/dt002_las_train.sbatch` (Explorer; Qwen3-1.7B on
   TR-009 → `DT-002/las_sim/final`). `bash scripts/dt002/dt002_hds_base.sh` (AICR `rtx-devel`; the base student's pool
   on TR-009v → `HD-S-Qwen3-4B-qwq`).
4. **The pair and the base eval (Stage 2).** `ARMS="mech vanilla" SEEDS=0 bash scripts/dt002/dt002_grid.sh` and
   `ARMS=base bash scripts/dt002/dt002_grid.sh` (AICR `rtx-devel`, `--array=1-4%1` resumable training, eval chained:
   vLLM generation on the 150 test notes, LAS against `DT-002/las_sim/final`, M1 at QwQ's char events) →
   `DT-002/runs/Qwen3-4B__{mech_qwq,vanilla_bf16_qwq}__s0`, `DT-002/eval/Qwen3-4B__{base,mech_qwq__s0,vanilla_bf16_qwq__s0}`.
5. **Own-heads chains (Stage 3).** `sbatch --export=ARM=<arm>,STAGES="hds m4 m2m3" scripts/dt002/dt002_s6_arm.sbatch`
   per arm (AICR `rtx-devel`, 3 lanes, 4-h arrays with resume) → `HD-S-<arm>` (100 val traces), `M6q-<arm>` (knock-in
   at k = 8 / 40 on the 150 test notes; read side).
6. **Reads.** `bash scripts/dt002/read_dt002.sh` → `DT-002/READ_DT002_stage2.md` (task / LAS / M1 with
   `--reference vanilla_bf16_qwq --teacher-f1`), `READ_DT002_stage3_primary.md` (`m4_paired.py --kind P2C --k 40
   --cluster-notes`, the pre-registered rule), `READ_DT002_stage3_readside.md` (`--m2`). Diagnosis (§5.6): `python
   scripts/dt002/target_stats.py --targets artifacts/DT-002/targets_mech_dtk --compare artifacts/DT-001/targets_mech_dtk`.
7. **Add-on D1′ (closed at its gate).** `bash scripts/dt002/dt002_hdqwq_short.sh` (Explorer, four single-H200 shards +
   readout → `HD-QWQ-short/head_sets_contrast.json`); `HD_RUN=HD-QWQ-short LOCUS_HD=REBUTTAL/S2-C/HD-QWQ TGT_SUFFIX=_short
   bash scripts/dt002/dt002_targets.sh mech` → `DT-002/targets_mech_dtk_short`; the gate `python
   scripts/dt002/target_stats.py --targets artifacts/DT-002/targets_mech_dtk_short --compare
   artifacts/DT-001/targets_mech_dtk --gate --out artifacts/DT-002/D1PRIME_target_stats.json` (exit 1 = fail, as it did;
   `DT-002/D1PRIME_GATE.txt`). On a pass the chain would have continued with `ARMS=mechS SEEDS=0 bash
   scripts/dt002/dt002_grid.sh` and step 5 for `Qwen3-4B__mech_qwqS__s0`; it did not.
8. **Paper numbers (Stage 5, after the user's review of §6).** `scripts/paper_numbers_dt002.py` (macros `Qwq.*`, and
   `QwqS.*` for the D1′ target table), called from `scripts/paper_numbers.py`.
