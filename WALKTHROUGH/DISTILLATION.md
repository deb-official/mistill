<!-- Paper-facing account of the DISTILLATION half, rewritten to current state after each run (never appended). One document for both campaigns: DT-000 (baselines; PLAN/DT-000-BASELINES.md) and DT-001 (MISTILL + ablations; PLAN/DT-001-MISTILL.md) share the main table. No note or trace text (MIMIC DUA): only public ICD codes, head names, statistics. History: LOGBOOK.md. -->

# MISTILL — distilling the two-phase mechanism: setup, baselines, metrics

> **Status (final, 2026-09-26): closed — DT-000 and DT-001 are complete and measured, including DT-001's ablations
> (§5.8) and its precision control (§5.9), and this document is the account the submitted paper (ICLR 2027,
> 2026-09-26) was written from.** §5.1 has the retriever bake-off and the HD-002 comparison; §5.2 the students and
> decoding protocol; **§5.3 the main table** (base, vanilla, **Mech**, DistiLLM-2, OPD, feature-KD, GOLD); **§5.4 M4
> causal recovery on every arm's own heads at 150 test notes, with the RandHeads / RandPos controls**; **§5.5 M2 / M3
> / M5 on the same notes**; §5.6 MISTILL's selection stage on val; §5.7 the learning curve and the extra tier-1 cells;
> **§5.8 the ablations**; **§5.9 the precision control**. The result: Mech installs the contrastive mechanism it
> supervises — on the primary student by a small, seed-stable margin over vanilla measured causally on the student's
> own heads (P2C +0.011 pooled over three seed pairs); on the cross-family student, whose base is causally near-absent
> at P2C, by +0.238 / +0.225 on two seeds (at matched precision +0.032 on Qwen3-4B, with P2 reversing, and +0.317 on
> SmolLM3-3B; §5.9). Its task cost depends on the precision: vanilla trained at Mech's bf16 precision scores at Mech's
> level on both students, while Mech trained with fp32 master weights (three seeds) gains little from them and trails fp32
> vanilla by 0.024 [0.009, 0.039] micro-F1 (§5.9). The controls and ablations locate the transfer: **the teacher's event positions
> are necessary on both students** — the student's own top-ranked heads at random positions fall below the untrained
> base (Qwen3-4B 0.631, SmolLM3-3B 0.304), while random heads at random positions are inert; the P2C gain is Phase
> 2's. **Where the mechanism must be installed, it lands in the student's own top-ranked heads whichever heads are
> supervised:** on SmolLM3-3B the supervised set decides how much (the base's 40 most negatively attributed heads
> 0.841 / 0.835, its top-40 0.789 / 0.774, its top-8 0.671, random heads 0.585), but in every arm the carriers after
> training are the base's natural top heads — the supervised heads are an injection point; on Qwen3-4B, whose base
> already restores 93% of the teacher, random heads and any top-ranked pool size reproduce Mech, and only the most
> negatively attributed heads damage it. Mech's seeds agree where vanilla's and RandHeads' do not. M3, M4-P1, M5 and
> SmolLM3's M2 are shared properties or track the supervision target, and across the ablations neither M2 nor the
> prefix share follows recovery — M4 at P2C is the readout the claims rest on. The grid was reduced on 2026-09-14 and
> cut again on 2026-09-15 (PLAN §2 footnotes). Plans: `PLAN/DT-000-BASELINES.md` (closed 2026-09-19) and `PLAN/DT-001-MISTILL.md`
> (closed 2026-09-26).

## 0. What this document is for

The characterization half (`WALKTHROUGH/CHARACTERIZATION.md`) established, on Qwen3-14B in
thinking mode over the full 5,651-code ICD-10-CM inventory, that the chapter decision is carried
by a small global set of attention heads with causal standing (necessity and knock-in
sufficiency on every note), that for the mentions decided in the reasoning a mid-layer set sharing none of the
emission top-8 makes the decision in prose a few tokens before the letter, and that contrastive (near-miss)
refinement is carried by its own set.
This half asks whether those mechanisms can be **distilled** into smaller students better than
generic distillation does — and it has to do so in a way that survives the objections the
previous submission drew: numbers traceable to runs, real seeds and intervals, external metrics,
generic attention/representation-KD controls, and a stated tokenizer-alignment procedure for
cross-family students.

## 1. Setup

**Teacher.** `Qwen/Qwen3-14B`, native thinking mode, sampling temp 0.6 / top_p 0.95 / top_k
20, seed 0 — the same traces machinery as TR-006. A reasoning-*trained* teacher, which is what
two reviewers asked for.

**Students, and why these two.** `Qwen/Qwen3-4B` (same family and tokenizer, reasoning-trained with a think
mode) and `HuggingFaceTB/SmolLM3-3B` (cross-family: another tokenizer, which splits a code's digits differently, and
a dual-mode model with a think mode of its own). They answer different questions: the base Qwen3-4B, evaluated
undistilled, says whether a modern reasoning-capable small model *already* carries the two-phase mechanism (it
largely does: it restores 93% of the teacher's contrastive decision, §5.4); SmolLM3-3B says whether the mechanism can
be *instilled* into a student whose tokenizer and training differ from the teacher's (its undistilled state cannot
close its reasoning block on this task, §5.3). The plan's first cross-family choice, Llama-3.2-3B-Instruct, stayed
gated on Hugging Face; SmolLM3-3B replaced it (user decision 2026-09-14), and Llama never ran
(`PLAN/DT-000-BASELINES.md` §0.1).

**Checkpoint revisions** (Hugging Face commit hashes, read 2026-09-24 from the download records of AICR's local copies
under `models/`, which every run loads offline; the paper's model appendix lists the same):

| checkpoint | revision | role |
|---|---|---|
| `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | teacher |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | student |
| `HuggingFaceTB/SmolLM3-3B` | `a07cc9a04f16550a088caea529712d1d335b0ac1` | student |
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | LAS simulator |
| `thenlper/gte-large` | `4bef63f39fcc5e2d6b0aae83089f307af4970164` | retriever encoder |

**Candidate presentation: a retrieved shortlist.** The characterization ran on the full
inventory (≈ 106k tokens). Distillation runs on a retrieved shortlist: note chunks are embedded
(gte-large), a **supervised multi-label linear head** trained on the MIMIC-IV train split
scores every code from the pooled chunk features, its ranking is fused with the zero-shot
chunk-to-description similarity, the top-1000 codes are kept, and the inventory siblings
(same 3-character category) of the top-200 are added so the near-miss structure Phase 2
depends on is preserved. The construction is deterministic and identical at train,
validation and test; the retriever is trained on the train split only (the corpus is drawn
from the test split), and it is part of the characterised system, disclosed like the
positional scaling. Retriever recall is a hard ceiling shared by every arm: **0.903** on the
characterization notes, **0.939** on the corpus (test split 0.936). The resulting prompts carry
≈ 1,550 candidate lines and are 27–34k tokens (median 30k) — 3.5× shorter than the full
inventory. Because the head sets were measured on the full inventory, the characterization is
**replicated on the shortlist setting** (HD-002) before any distillation target is read, and
the agreement between the two settings is itself reported (§5.1).

**Decoding and context windows (one protocol for every arm).** Students are evaluated under
the teacher's decoding — temperature 0.6 / top-p 0.95 / top-k 20, seeded per example, cap
16,384 tokens — not greedy. Two measured reasons: the teacher's shortlist traces are long
(median 6.1k tokens, p90 9.7k, 11 of 650 at its cap), so a student that reproduces them needs
the same cap; and Qwen3's documentation warns that greedy decoding in thinking mode produces
endless repetition, which the first pilot reproduced exactly (24 of 24 notes looped to a
6,144 cap without an answer). A prompt plus trace reaches 52k tokens, beyond Qwen3-4B's
40,960 window, so that student runs under static YaRN ×2 (81,920) in training, generation
and every teacher-forced metric — the same mechanism the teacher uses (×4), one factor for
the whole run; SmolLM3-3B (65,536 native) needs none. Every `metrics.json` records the
setting.

**Corpus.** 500 training notes and 150 test notes, new, from the same eligible pool and
stratification as TR-006 (one note per subject; TR-006's subjects excluded); the 100
characterization notes, regenerated at K, are the validation set (λ grid, early stopping) and
never enter training. The test size is what proves the result: 150 paired notes resolve a
micro-F1 difference of ≈ 0.025 at 80% power; the mechanism metrics are per-event and far better
powered. The learning curve (100 / 250 / 500 notes, §5.7) ran once the mechanistic arm existed; the tier-1 runs use
all 493 training notes with a valid teacher trace (the 7 invalid ones excluded, as in DT-000).

**Cross-tokenizer alignment (the previous review's P0).** Decision events are defined on text
spans (the code string in the trace) and mapped to each tokenizer's own tokens by offsets, so
P1/P2/P2C events exist for any student; attention targets are pooled over **span buckets** (one
per shortlist line, note sentence, trace sentence), which are tokenizer-invariant; the interaction term is a scalar
(pooled region mass × the pooled set's contribution to the decision margin). The token-level term for SmolLM3-3B is
ULD (universal logit distillation, which needs no shared vocabulary), identically in every arm, so the arms differ
only in the mechanistic terms.

## 2. What is distilled (design)

`L = L_CoT + λ_P1 L_P1 + λ_P2 L_P2` under teacher forcing on the teacher's trace. L_CoT is the
standard token-level CE + KL (top-32 KL for Qwen3-4B, ULD for SmolLM3-3B), identical to the vanilla arm. L_P1 acts at
each chapter (P1) event and the W = 8 tokens before it (between the characterization's median locus distances, 7 on
the full inventory and 9 on the shortlist): the teacher's attention pooled over span buckets and over its HD-002
chapter set (the emission set at the letter, the prose-time set on the window) is matched by the student's attention
pooled over its own P1 set (from HD-S on the base student, at the letter and on the window — no student prose-time
set exists, an asymmetry disclosed in `PLAN` §1). L_P2 acts at character and contrastive events with buckets = the
code prefix, the earlier mentions of the code (S) and of the near-miss (N). Head pools are fixed for the run
(stationary objective). Full specification: `PLAN/DT-001-MISTILL.md` §1.

**The objective as run (selected on val, §5.6).** Two terms per phase — the attention KL and the
interaction `m · c` — at λ_P1 = λ_P2 = 0.1. The plan pre-registered a third, a squared error on
the pooled set's margin contribution `c`; measured at pilot size it was harmful in both forms tried
(as written, it is minimised by a constant `c`; standardised per note, it learns the teacher's
pattern and still lowers the task score and every M1 phase), so it was removed and is reported as
a negative in §5.6. `c` remains the quantity M1 evaluates. Full specification and the measured
tables: `PLAN/DT-001-MISTILL.md` §1–§3.

## 3. Baselines, and why these

One strongest generic representative per distillation family, each run from its official code
where it is not a few lines of ours:

| family | method | source |
|---|---|---|
| sequence-level KD | vanilla CoT-KD (CE + KL) | ours |
| off-policy logit KD | DistiLLM-2 (Ko et al., ICML 2025 oral) | official code, pinned |
| on-policy logit KD | on-policy distillation (GKD lineage; 2026 reference practice) | TRL `DistillationTrainer` / `GOLDTrainer`, pinned |
| feature-level KD | MiniLM/TinyBERT-style attention + hidden-state KD | ours, canonical citations |

The mechanistic arm differs from the feature-KD row (bucket-pooled attention of all heads in four mapped layer
pairs, and RMS-normalised hidden states, at sampled trace positions) in *which heads* are pooled (the student's
causally ranked top-40, weighted), *at which positions* the loss acts (the teacher's decision events) and in having an
interaction term where feature-KD has a hidden-state term (`PLAN/DT-000-BASELINES.md` §0.2) — which is what the
controls and ablations isolate (random heads at the true events; the student's own top heads at random positions;
each term alone, §5.4, §5.8). Not run, with reasons: UniCoTT (built for
chain/tree/graph explanation structure on small NLU students; on chain traces its structural loss
is degenerate), MoRSD (repository empty), CWT/Skip-Thinking (no code), Circuit Distillation (no
code), SemCoT (student emits implicit tokens; no rationale to score).

## 4. Metrics — what each usually does, what it tells us here

Pre-registered before any run, with the headline claim placed on the external tier. As measured, the external
tier shows no gain for the mechanistic arm (§5.3, §5.9), and the claims the half makes rest on causal mechanism
recovery on the students' own heads (§5.4, §6), stated beside the task result.

**External (ICD coding / extreme multi-label).** Micro-F1, Macro-F1, P@8, P@15 are the standard
ICD-coding metrics (CAML lineage); PSP@k and PSnDCG@k are the propensity-scored XMC metrics that
up-weight rare labels — where a coarse-filter-then-refine mechanism was expected to help most.
Also reported as the share of the teacher–base gap recovered, because absolute numbers on this
task are small.

**Fidelity to the teacher (CoT distillation).** Teacher-trace perplexity under the student,
BLEU-4 between teacher and student traces, and LAS (leakage-adjusted simulatability) adapted to
multi-label: one frozen simulator predicts the code set from note ⊕ rationale, and LAS is its
micro-F1 gain over note alone.

**Mechanism recovery (replacing the paper's Focus / Confusion / Sharp / Align / Loop / Help).**
M1 decision-margin agreement at the teacher's events; M2 region lift of the student's own top
chapter heads; M3 near-miss loop-back of its contrastive heads; M4 causal recovery (necessity
and knock-in bins at the student's own global top-8 / 40 against a random set, on all 150 test notes); M5
locus distance (Base / Vanilla / Mech). M2–M5 are measured on
the student's own ranked heads, not on the pooled target the loss matches, which is why they are
not tautological with the objective.

## 5. Results

### 5.1 The shortlist: retriever bake-off (RT-003) and HD-002 vs HD-001

Macro recall over notes at the code level; "completed" adds the siblings of the top-N
retrieved codes. The zero-shot encoder is the arm measured earlier (TR-005d); BM25 is the
lexical baseline; the supervised head is a multi-label logistic regression on frozen
[max ; mean]-pooled gte-large chunk embeddings (89k train-split notes, dev recall@500 0.81).

| retriever | @500 val / corpus | @1000 val / corpus | @2000 val / corpus |
|---|---|---|---|
| zero-shot encoder | 0.45 / 0.39 | 0.60 / 0.55 | 0.78 / 0.74 |
| BM25 | 0.31 / 0.30 | 0.45 / 0.44 | 0.65 / 0.67 |
| supervised head | 0.72 / 0.81 | 0.79 / 0.88 | 0.88 / 0.95 |
| **head + zero-shot fusion** | **0.80 / 0.84** | **0.89 / 0.92** | **0.96 / 0.97** |

| K / completed top-N | recall val / corpus | mean lines | gold codes with a sibling present |
|---|---|---|---|
| 500 / none | 0.80 / 0.84 | 500 | 0.75 / 0.73 |
| 1000 / none | 0.89 / 0.92 | 1,000 | 0.85 / 0.84 |
| **1000 / 200 (chosen)** | **0.90 / 0.94** | **1,550** | **0.91 / 0.93** |
| 1000 / all | 0.94 / 0.97 | 2,994 | 0.95 / 0.97 |

What this says: an off-the-shelf sentence encoder cannot shortlist ICD codes from a discharge
summary (0.45 at K = 500), a supervised first stage can, and the pre-registered rule (smallest
K with completed recall ≥ 0.9 on both sets) lands on K = 1000 with restricted completion. The
ceiling every arm shares is 0.94 on the test split. On these prompts the teacher scores
micro-F1 0.199 on the characterization notes and 0.227 on the test split (0.168 on the full
inventory, the same notes): the shorter candidate list raises recall (0.164 against 0.128) at about the same precision
(0.252 against 0.246), despite the retriever's 0.903 recall ceiling.

**HD-002 vs HD-001: the mechanism is the same on the shortlist.** The same instrument on the
same 100 notes, the only change being the candidate list (`artifacts/HD-002/compare.json`).
*Rankings:* the contrast rankings agree at Spearman 0.55 (chapter), 0.63 (character), 0.55
(contrastive) over all 1,600 heads, with 31–32 of the top-40 shared per phase and 5–7 of the
top-8; the families persist — region readers L26H36 / L28H21 and prose readers L27H11 / L27H13 in the chapter
top-8, character heads L39H10 / L39H29 / L39H12 / L37H6, the contrastive head L30H11 — and the
anchor-cosine heads stay non-causal. One shift: the shared emission head L39H38 leaves the
chapter top-8 on the shortlist. *Causal standing:* knock-in sufficiency of the global sets
(full inventory / shortlist, median share of the decision restored) is 0.86 / 0.92 for the
chapter top-40, 0.79 / 0.82 character, 0.85 / 0.85 contrastive, random ≤ 0.04, global above
random on 100/100 notes in every bin; necessity at k = 40 flips the margin on both. *Read
side:* the chapter top-16 put 14% of their attention on the emitted chapter's lines (10% on the
full inventory; lift 3.0 vs 3.5; 99/100 notes) — fewer, more relevant lines to read. *Prose
locus:* the chapter is decided a median of 9 tokens before the letter (7 on the full
inventory), at a word of the code's own description 28% of the time (lift 11), by the same
mid-layer prose-time set (Spearman 0.79; the top three L24H19 / L22H16 / L24H1 on the full inventory, L22H16 /
L24H19 / L22H17 on the shortlist), whose
window-only faithfulness (+1.04) versus the emission set's (+0.19) reproduces the dissociation.
This is the rank-stability-across-conditions result the review asked for, and it licenses
reading the distillation targets (`head_sets_contrast.json`, `head_sets_locus.json`) from
HD-002 while HD-001 remains the paper's primary characterization.

### 5.2 Students: tokenization and fit

Qwen3-4B tokenises codes exactly as the teacher (letter one token; 99.6% of character-level
decisions single-token). SmolLM3-3B, like Llama-3, merges digit runs, so its Phase-2 events
are chunk-level (972 trie decisions instead of 2,318); the event extractor's token mode
handles this, and it is stated in the paper. SmolLM3-3B runs in its native thinking mode
(`enable_thinking=True`, identical to its template's default) in training and evaluation
alike — the vanilla baseline's configs lack the `--thinking` flag, but without it the template's default applies,
which renders the byte-identical prompt (verified 2026-09-24) — and the base model does open a reasoning block on the shortlist prompts; the rate at
which each arm's generations close it is a reported column. Training fits one RTX Pro 6000 at the 36k-token
sequences: Qwen3-4B with fp32 master weights peaks at 78 GiB and takes 11 s per step;
SmolLM3-3B 60 GiB and 6 s; the worst case (36k prompt + 16,384-token trace, YaRN ×2) is
81 GiB and 19 s (the fit gate's figures; the tier-1 fp32 runs peaked at up to 92 GiB, and the Mech-family arms train
bf16 parameters, §5.9). Llama-3.2-3B-Instruct stayed gated and was not run (§1). Generation runs in vLLM
under the same YaRN override: 209 tokens/s across 8 concurrent prompts on one RTX Pro 6000
(19 s per note) versus 260 s per note with HF generate.

### 5.3 Main table — every pre-registered metric, generated from the eval dirs

Every number below is emitted by `scripts/read_dt.py --markdown` over
`artifacts/DT-001/eval_main/` — a directory that links the DT-000 baseline rows and the DT-001 Mech
rows (`Qwen3-4B__mech__s{0,1,2}` and `SmolLM3-3B__mech__s0`, trained 2026-09-21; `SmolLM3-3B__mech__s1` and the
second SmolLM3 vanilla seed `SmolLM3-3B__vanilla__s1`, trained 2026-09-23) into one place — so
nothing is transcribed by hand, and the command in §7 regenerates this whole block. (The §5.4 controls' and the §5.8
ablations' task rows are not main-table rows; they are read with `read_dt.py --compact` in §5.8.) 150 test notes, the revised decoding protocol (§1), mean ± sd over seeds
where an arm has more than one; paired tests are on identical notes with the seed-averaged
per-note value as the unit. **Teacher reference (Qwen3-14B, TR-008, same split): micro-F1
0.227.** DistiLLM-2 has no SmolLM3 cell (same-tokenizer loss, LOGBOOK decision 2026-09-15),
and **`mech` is MISTILL as selected on val (§5.6): `L_CoT + 0.1 (attention + interaction)` per phase, its
reading below**. **`SmolLM3-3B__opd` is the GOLD arm and scores 0.000; it is a
measured null with an identified cause, analysed below — it is reported, not dropped.**
One reproducibility caveat attaches to the **feature-KD** rows and to nothing else: at the
time they were trained, the trainer seeded torch/numpy/python *after* constructing the
feature-KD adapters, so `--seed` did not control their initialisation (fixed 2026-09-19 in
`e553f8b`, LOGBOOK §8). Re-running those four configs will therefore not reproduce their exact
digits — the archived checkpoints and run records are their provenance — and the quoted seed
spread (Qwen3-4B 0.153 ± 0.010) is an **upper** bound on true seed variance, since it mixes
adapter-init noise into it. The effect the row is used for, feature-KD below vanilla by
−0.035 [−0.049, −0.021], is larger than that spread (0.035 against a 0.010 seed sd). No other arm has
adapters, and the CE, KL and attention terms were never affected.

**Task metrics (external).**

| student / arm | seeds | micro-F1 | micro-P | micro-R | macro-F1 | head macro-F1 | tail macro-F1 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.104 | 0.180 | 0.073 | 0.036 | 0.071 | 0.029 |
| Qwen3-4B__vanilla | 3 | 0.187 ± 0.007 | 0.296 ± 0.014 | 0.137 ± 0.004 | 0.072 ± 0.005 | 0.137 ± 0.001 | 0.059 ± 0.010 |
| Qwen3-4B__mech | 3 | 0.149 ± 0.002 | 0.243 ± 0.007 | 0.108 ± 0.003 | 0.054 ± 0.002 | 0.107 ± 0.003 | 0.043 ± 0.002 |
| Qwen3-4B__distillm2 | 1 | 0.187 | 0.287 | 0.139 | 0.067 | 0.130 | 0.050 |
| Qwen3-4B__opd | 1 | 0.179 | 0.275 | 0.132 | 0.068 | 0.123 | 0.063 |
| Qwen3-4B__feature_kd | 3 | 0.153 ± 0.010 | 0.276 ± 0.009 | 0.106 ± 0.009 | 0.054 ± 0.006 | 0.103 ± 0.013 | 0.042 ± 0.003 |
| SmolLM3-3B__base | 1 | 0.003 | 0.043 | 0.002 | 0.002 | 0.004 | 0.000 |
| SmolLM3-3B__vanilla | 2 | 0.130 ± 0.025 | 0.295 ± 0.014 | 0.084 ± 0.019 | 0.048 ± 0.002 | 0.091 ± 0.004 | 0.027 ± 0.012 |
| SmolLM3-3B__mech | 2 | 0.051 ± 0.013 | 0.229 ± 0.024 | 0.029 ± 0.008 | 0.017 ± 0.005 | 0.030 ± 0.009 | 0.009 ± 0.001 |
| SmolLM3-3B__feature_kd | 1 | 0.062 | 0.245 | 0.036 | 0.023 | 0.041 | 0.012 |
| SmolLM3-3B__opd | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

**Ranking and propensity-scored metrics.**

| student / arm | seeds | P@8 | P@15 | R@8 | R@15 | PSP@8 | PSP@15 | PSnDCG@8 | PSnDCG@15 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.125 | 0.075 | 0.068 | 0.075 | 0.093 | 0.074 | 0.093 | 0.082 |
| Qwen3-4B__vanilla | 3 | 0.226 ± 0.014 | 0.140 ± 0.005 | 0.130 ± 0.009 | 0.148 ± 0.005 | 0.168 ± 0.010 | 0.138 ± 0.005 | 0.157 ± 0.006 | 0.141 ± 0.004 |
| Qwen3-4B__mech | 3 | 0.185 ± 0.005 | 0.110 ± 0.003 | 0.104 ± 0.004 | 0.115 ± 0.005 | 0.135 ± 0.006 | 0.108 ± 0.006 | 0.126 ± 0.008 | 0.112 ± 0.008 |
| Qwen3-4B__distillm2 | 1 | 0.228 | 0.142 | 0.130 | 0.150 | 0.165 | 0.139 | 0.147 | 0.135 |
| Qwen3-4B__opd | 1 | 0.229 | 0.136 | 0.126 | 0.137 | 0.167 | 0.131 | 0.157 | 0.138 |
| Qwen3-4B__feature_kd | 3 | 0.184 ± 0.012 | 0.108 ± 0.009 | 0.105 ± 0.007 | 0.115 ± 0.007 | 0.132 ± 0.008 | 0.104 ± 0.008 | 0.124 ± 0.007 | 0.109 ± 0.007 |
| SmolLM3-3B__base | 1 | 0.003 | 0.002 | 0.003 | 0.003 | 0.002 | 0.002 | 0.002 | 0.002 |
| SmolLM3-3B__vanilla | 2 | 0.142 ± 0.029 | 0.086 ± 0.019 | 0.085 ± 0.020 | 0.094 ± 0.024 | 0.105 ± 0.024 | 0.085 ± 0.022 | 0.098 ± 0.026 | 0.088 ± 0.025 |
| SmolLM3-3B__mech | 2 | 0.052 ± 0.012 | 0.029 ± 0.008 | 0.032 ± 0.007 | 0.034 ± 0.009 | 0.038 ± 0.010 | 0.030 ± 0.009 | 0.035 ± 0.009 | 0.031 ± 0.009 |
| SmolLM3-3B__feature_kd | 1 | 0.064 | 0.036 | 0.040 | 0.043 | 0.050 | 0.040 | 0.052 | 0.046 |
| SmolLM3-3B__opd | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

**Fidelity to the teacher.**

| student / arm | seeds | teacher-trace PPL | BLEU-4 | LAS | F1(note+rationale) | F1(note) |
|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 1.749 | 0.120 | 0.093 | 0.152 | 0.059 |
| Qwen3-4B__vanilla | 3 | 1.516 ± 0.002 | 0.173 ± 0.003 | 0.267 ± 0.004 | 0.326 ± 0.004 | 0.059 ± 0.000 |
| Qwen3-4B__mech | 3 | 1.590 ± 0.001 | 0.168 ± 0.002 | 0.192 ± 0.008 | 0.251 ± 0.008 | 0.059 ± 0.000 |
| Qwen3-4B__distillm2 | 1 | 1.556 | 0.180 | 0.271 | 0.329 | 0.059 |
| Qwen3-4B__opd | 1 | 1.638 | 0.200 | 0.229 | 0.288 | 0.059 |
| Qwen3-4B__feature_kd | 3 | 1.586 ± 0.004 | 0.161 ± 0.006 | 0.213 ± 0.017 | 0.271 ± 0.017 | 0.059 ± 0.000 |
| SmolLM3-3B__base | 1 | 1.947 | 0.025 | -0.019 | 0.040 | 0.059 |
| SmolLM3-3B__vanilla | 2 | 1.621 ± 0.001 | 0.147 ± 0.010 | 0.226 ± 0.016 | 0.284 ± 0.016 | 0.059 ± 0.000 |
| SmolLM3-3B__mech | 2 | 1.708 ± 0.001 | 0.090 ± 0.004 | 0.080 ± 0.000 | 0.139 ± 0.000 | 0.059 ± 0.000 |
| SmolLM3-3B__feature_kd | 1 | 1.760 | 0.106 | 0.117 | 0.176 | 0.059 |
| SmolLM3-3B__opd | 1 | 2.132 | 0.116 | -0.051 | 0.007 | 0.059 |

**Generation behaviour.**

| student / arm | seeds | valid rate | hit-cap rate | mean gen tokens |
|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.987 | 0.013 | 4329 |
| Qwen3-4B__vanilla | 3 | 0.824 ± 0.028 | 0.176 ± 0.028 | 7851 ± 267 |
| Qwen3-4B__mech | 3 | 0.893 ± 0.012 | 0.107 ± 0.012 | 7045 ± 138 |
| Qwen3-4B__distillm2 | 1 | 0.880 | 0.120 | 7285 |
| Qwen3-4B__opd | 1 | 0.973 | 0.027 | 6991 |
| Qwen3-4B__feature_kd | 3 | 0.780 ± 0.046 | 0.220 ± 0.046 | 8501 ± 482 |
| SmolLM3-3B__base | 1 | 0.153 | 0.847 | 14147 |
| SmolLM3-3B__vanilla | 2 | 0.547 ± 0.066 | 0.453 ± 0.066 | 10716 ± 685 |
| SmolLM3-3B__mech | 2 | 0.297 ± 0.033 | 0.703 ± 0.033 | 13239 ± 276 |
| SmolLM3-3B__feature_kd | 1 | 0.360 | 0.640 | 12471 |
| SmolLM3-3B__opd | 1 | 0.613 | 0.387 | 10794 |

**Mechanism M1 — P(margin > 0) at teacher events, and median margin (nats).**

| student / arm | seeds | P1 pos | P1 med | P2 pos | P2 med | P2C pos | P2C med | NULL pos | NULL med |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.813 | 5.40 | 0.660 | 1.88 | 0.759 | 2.50 | 0.018 | -4.94 |
| Qwen3-4B__vanilla | 3 | 0.888 ± 0.000 | 4.73 ± 0.06 | 0.746 ± 0.001 | 2.00 ± 0.00 | 0.791 ± 0.002 | 2.50 ± 0.00 | 0.016 ± 0.001 | -4.83 ± 0.02 |
| Qwen3-4B__mech | 3 | 0.858 ± 0.001 | 3.66 ± 0.02 | 0.713 ± 0.002 | 1.70 ± 0.01 | 0.803 ± 0.001 | 2.62 ± 0.00 | 0.014 ± 0.000 | -4.72 ± 0.00 |
| Qwen3-4B__distillm2 | 1 | 0.891 | 4.84 | 0.736 | 1.90 | 0.788 | 2.12 | 0.017 | -4.82 |
| Qwen3-4B__opd | 1 | 0.865 | 5.36 | 0.718 | 2.05 | 0.770 | 2.12 | 0.016 | -4.83 |
| Qwen3-4B__feature_kd | 3 | 0.873 ± 0.002 | 4.10 ± 0.12 | 0.726 ± 0.001 | 1.76 ± 0.02 | 0.771 ± 0.003 | 2.25 ± 0.00 | 0.017 ± 0.000 | -5.61 ± 0.41 |
| SmolLM3-3B__base | 1 | 0.731 | 2.46 | 0.379 | -1.08 | 0.721 | 2.25 | 0.019 | -5.22 |
| SmolLM3-3B__vanilla | 2 | 0.879 ± 0.001 | 5.28 ± 0.06 | 0.592 ± 0.000 | 1.09 ± 0.02 | 0.787 ± 0.002 | 3.75 ± 0.00 | 0.016 ± 0.000 | -5.17 ± 0.01 |
| SmolLM3-3B__mech | 2 | 0.845 ± 0.000 | 4.33 ± 0.00 | 0.538 ± 0.001 | 0.46 ± 0.01 | 0.741 ± 0.000 | 2.75 ± 0.00 | 0.019 ± 0.000 | -5.62 ± 0.01 |
| SmolLM3-3B__feature_kd | 1 | 0.861 | 4.53 | 0.560 | 0.75 | 0.746 | 2.88 | 0.011 | -4.81 |
| SmolLM3-3B__opd | 1 | 0.832 | 5.70 | 0.355 | -1.04 | 0.732 | 1.75 | 0.018 | -5.54 |

**Mechanism M1 — P(margin > 0) restricted to events whose target is a gold code.**

| student / arm | seeds | P1 gold | P2 gold | P2C gold |
|---|---|---|---|---|
| Qwen3-4B__base | 1 | 0.827 | 0.717 | 0.804 |
| Qwen3-4B__vanilla | 3 | 0.935 ± 0.006 | 0.839 ± 0.002 | 0.857 ± 0.003 |
| Qwen3-4B__mech | 3 | 0.900 ± 0.003 | 0.782 ± 0.003 | 0.848 ± 0.002 |
| Qwen3-4B__distillm2 | 1 | 0.939 | 0.837 | 0.853 |
| Qwen3-4B__opd | 1 | 0.912 | 0.803 | 0.827 |
| Qwen3-4B__feature_kd | 3 | 0.917 ± 0.003 | 0.812 ± 0.002 | 0.831 ± 0.006 |
| SmolLM3-3B__base | 1 | 0.700 | 0.375 | 0.749 |
| SmolLM3-3B__vanilla | 2 | 0.935 ± 0.001 | 0.734 ± 0.002 | 0.843 ± 0.001 |
| SmolLM3-3B__mech | 2 | 0.877 ± 0.000 | 0.620 ± 0.004 | 0.813 ± 0.002 |
| SmolLM3-3B__feature_kd | 1 | 0.909 | 0.687 | 0.818 |
| SmolLM3-3B__opd | 1 | 0.855 | 0.405 | 0.773 |

**Gap-to-teacher recovered on micro-F1** — (arm − base) / (teacher − base), teacher = 0.227.

| student | arm | micro-F1 | recovered |
|---|---|---|---|
| Qwen3-4B | vanilla | 0.187 | 0.68 |
| Qwen3-4B | mech | 0.149 | 0.37 |
| Qwen3-4B | distillm2 | 0.187 | 0.68 |
| Qwen3-4B | opd | 0.179 | 0.61 |
| Qwen3-4B | feature_kd | 0.153 | 0.40 |
| SmolLM3-3B | vanilla | 0.130 | 0.57 |
| SmolLM3-3B | mech | 0.051 | 0.21 |
| SmolLM3-3B | feature_kd | 0.062 | 0.26 |
| SmolLM3-3B | opd | 0.000 | -0.01 |

**Paired comparisons vs vanilla** — same 150 test notes, seed-averaged per note; bootstrap 95% CI and Wilcoxon on the per-note differences.

| student / arm | metric | Δ | 95% CI | Wilcoxon p | n |
|---|---|---|---|---|---|
| Qwen3-4B__base | micro_f1 | -0.081 | [-0.101, -0.063] | 2.63e-11 | 150 |
| Qwen3-4B__base | P@15 | -0.065 | [-0.080, -0.051] | 1.55e-12 | 150 |
| Qwen3-4B__base | PSP@15 | -0.064 | [-0.080, -0.050] | 4.69e-12 | 150 |
| Qwen3-4B__base | bleu4_mean | -0.053 | [-0.064, -0.041] | 1.21e-13 | 150 |
| Qwen3-4B__base | LAS | -0.174 | [-0.206, -0.142] | 3.31e-18 | 150 |
| Qwen3-4B__mech | micro_f1 | -0.034 | [-0.050, -0.018] | 4.02e-05 | 150 |
| Qwen3-4B__mech | P@15 | -0.029 | [-0.043, -0.015] | 6.29e-05 | 150 |
| Qwen3-4B__mech | PSP@15 | -0.030 | [-0.044, -0.016] | 2.90e-05 | 150 |
| Qwen3-4B__mech | bleu4_mean | -0.005 | [-0.013, +0.003] | 3.54e-01 | 150 |
| Qwen3-4B__mech | LAS | -0.075 | [-0.095, -0.056] | 1.04e-11 | 150 |
| Qwen3-4B__distillm2 | micro_f1 | +0.003 | [-0.016, +0.021] | 5.70e-01 | 150 |
| Qwen3-4B__distillm2 | P@15 | +0.002 | [-0.015, +0.018] | 7.00e-01 | 150 |
| Qwen3-4B__distillm2 | PSP@15 | +0.001 | [-0.015, +0.017] | 7.98e-01 | 150 |
| Qwen3-4B__distillm2 | bleu4_mean | +0.007 | [-0.003, +0.019] | 1.14e-01 | 150 |
| Qwen3-4B__distillm2 | LAS | +0.004 | [-0.027, +0.032] | 3.71e-01 | 150 |
| Qwen3-4B__opd | micro_f1 | -0.005 | [-0.025, +0.015] | 6.72e-01 | 150 |
| Qwen3-4B__opd | P@15 | -0.004 | [-0.021, +0.013] | 3.70e-01 | 150 |
| Qwen3-4B__opd | PSP@15 | -0.007 | [-0.023, +0.010] | 3.70e-01 | 150 |
| Qwen3-4B__opd | bleu4_mean | +0.027 | [+0.018, +0.036] | 3.56e-08 | 150 |
| Qwen3-4B__opd | LAS | -0.038 | [-0.065, -0.011] | 6.28e-03 | 150 |
| Qwen3-4B__feature_kd | micro_f1 | -0.035 | [-0.049, -0.021] | 1.75e-05 | 150 |
| Qwen3-4B__feature_kd | P@15 | -0.032 | [-0.044, -0.019] | 3.74e-06 | 150 |
| Qwen3-4B__feature_kd | PSP@15 | -0.034 | [-0.045, -0.022] | 3.31e-07 | 150 |
| Qwen3-4B__feature_kd | bleu4_mean | -0.012 | [-0.021, -0.004] | 3.10e-03 | 150 |
| Qwen3-4B__feature_kd | LAS | -0.054 | [-0.074, -0.035] | 2.65e-08 | 150 |
| SmolLM3-3B__base | micro_f1 | -0.112 | [-0.130, -0.094] | 2.97e-19 | 150 |
| SmolLM3-3B__base | P@15 | -0.084 | [-0.099, -0.070] | 4.32e-19 | 150 |
| SmolLM3-3B__base | PSP@15 | -0.083 | [-0.097, -0.069] | 2.73e-19 | 150 |
| SmolLM3-3B__base | bleu4_mean | -0.122 | [-0.131, -0.113] | 2.39e-26 | 150 |
| SmolLM3-3B__base | LAS | -0.244 | [-0.273, -0.217] | 8.25e-23 | 150 |
| SmolLM3-3B__mech | micro_f1 | -0.071 | [-0.089, -0.053] | 1.24e-12 | 150 |
| SmolLM3-3B__mech | P@15 | -0.056 | [-0.072, -0.042] | 5.84e-12 | 150 |
| SmolLM3-3B__mech | PSP@15 | -0.055 | [-0.069, -0.041] | 3.88e-12 | 150 |
| SmolLM3-3B__mech | bleu4_mean | -0.056 | [-0.067, -0.046] | 1.20e-17 | 150 |
| SmolLM3-3B__mech | LAS | -0.145 | [-0.174, -0.117] | 1.06e-16 | 150 |
| SmolLM3-3B__feature_kd | micro_f1 | -0.060 | [-0.080, -0.038] | 2.39e-07 | 150 |
| SmolLM3-3B__feature_kd | P@15 | -0.049 | [-0.066, -0.032] | 4.77e-08 | 150 |
| SmolLM3-3B__feature_kd | PSP@15 | -0.046 | [-0.062, -0.028] | 2.62e-07 | 150 |
| SmolLM3-3B__feature_kd | bleu4_mean | -0.040 | [-0.052, -0.029] | 2.61e-09 | 150 |
| SmolLM3-3B__feature_kd | LAS | -0.109 | [-0.142, -0.077] | 1.57e-09 | 150 |
| SmolLM3-3B__opd | micro_f1 | -0.115 | [-0.133, -0.097] | 2.72e-19 | 150 |
| SmolLM3-3B__opd | P@15 | -0.086 | [-0.101, -0.072] | 1.98e-19 | 150 |
| SmolLM3-3B__opd | PSP@15 | -0.085 | [-0.100, -0.072] | 2.73e-19 | 150 |
| SmolLM3-3B__opd | bleu4_mean | -0.031 | [-0.042, -0.019] | 2.50e-06 | 150 |
| SmolLM3-3B__opd | LAS | -0.277 | [-0.305, -0.251] | 6.64e-24 | 150 |

Vanilla vs base: Δ micro-F1 **+0.081 [+0.063, +0.101]** (paired bootstrap 95% CI, Wilcoxon
p = 3 × 10⁻¹¹, n = 150), Δ PSP@15 +0.064 [+0.050, +0.080]; plain CoT-KD recovers ≈ 0.67 of the
base→teacher gap on micro-F1 from 493 training notes. Its cost shows in the validity column:
15–21% of vanilla generations run to the 16,384-token cap in a repetition loop (base 1%,
teacher 2%), scored as empty answers. M1 rises at the chapter events (0.81 → 0.89 P(margin > 0))
more than at the contrastive ones (0.76 → 0.79). **LAS** (Qwen3-1.7B simulator, teacher-answer
F1 from note ⊕ rationale minus note alone): base +0.09, vanilla +0.27 / +0.26 / +0.27 — the
distilled rationale carries the teacher's decision. SmolLM3-3B: the base model opens a
reasoning block on every note but closes it on 23 / 150 (valid 0.15, F1 0.003); its vanilla
student (ULD term) reaches 0.148 / 0.113 on two seeds (0.130 ± 0.025) with valid 0.59 / 0.50 (41% / 50% loop to the
cap); LAS −0.02 → +0.24 / +0.21.

**DistiLLM-2 (off-policy logit KD, 1 seed) is indistinguishable from vanilla CoT-KD here:**
micro-F1 0.187 (Δ vs vanilla +0.003 [−0.016, +0.021], p = 0.57), PSP@15 0.139 (+0.001), LAS
+0.27 (+0.004), M1 P1 0.89 / P2C 0.79 — the same numbers to the second decimal — with a
somewhat higher valid rate (0.88 vs 0.79–0.85) and the best fidelity of the table (BLEU-4
0.180, PPL 1.56). Its contrastive skew-KL on the teacher trace plus the base student's own
trace for the same prompt buys nothing over CE + top-32 KL on this task: the traces are long
and the student's own generations are the failure mode (loops), so the reverse-KL term on
them mostly teaches "do not loop", which shows in validity, not in the answer.

**OPD (on-policy distillation, 1 seed, 2 epochs) matches vanilla on the answer and separates
from it everywhere the teacher is the reference.** micro-F1 0.179 (Δ vs vanilla **−0.005
[−0.025, +0.015]**, Wilcoxon p = 0.67, n = 150) and PSP@15 0.131 (−0.007 [−0.023, +0.010],
p = 0.37) — indistinguishable. What moves is everything else, and it moves consistently: **LAS
0.229 (Δ −0.038 [−0.065, −0.011], p = 0.006)**, teacher-trace PPL 1.64 (vanilla 1.52), M1 P1
0.865 (0.888) and P2C 0.770 (0.791). All four are measured against the teacher, and all four
say the student has moved off the teacher's trace distribution — which is what training on the
student's own rollouts is *for*, not a defect. The compensation is the validity column, where
this arm is the outlier of the table: **answer-valid rate 0.973, hit-cap rate 0.027**, against
0.79–0.85 for vanilla, 0.88 for DistiLLM-2 and 0.75–0.83 for feature-KD, with mean generation
length 6,990 tokens. The repetition loop that costs every off-policy arm a sixth to a quarter of
its answers is, for OPD, training data: the loops are student-generated, so an on-policy
objective gets gradient on them where CE on teacher traces never sees them. Rollouts never hit
the 12,288-token cap during training (`clipped_ratio` 0 at every logged step), so unlike GOLD
this row carries no truncation caveat.

The arm is also the table's warning about fidelity metrics. Its **BLEU-4 is the highest of any
row (0.200 vs vanilla's 0.173)** while its LAS is significantly *lower* — the traces are more
teacher-like token-for-token and less load-bearing for the decision. A paper reporting surface
fidelity alone would rank OPD the best baseline; LAS, which asks whether a frozen simulator can
recover the answer from the rationale, ranks it below plain CoT-KD. That dissociation is an
argument for keeping LAS in the metric set, and it is reported here rather than resolved. **It holds
against the fp32 reference only.** OPD trains bf16 weights (TRL, no fp32 master copy), and against the
precision-matched bf16 vanilla (§5.9) it is higher on BLEU-4 (+0.031 [+0.022, +0.040]) and on LAS alike
(+0.046 [+0.021, +0.073]), with M1 level (0.865 / 0.770 against 0.863 / 0.773), so the paper's main text
does not use it and the appendix states it with this caveat. On the answer OPD is level with fp32 vanilla
and above bf16 vanilla (+0.037 [+0.018, +0.055], p 4e-4): it is the one bf16 arm that reaches the fp32
level, so §5.9's precision cost is claimed for the off-policy objectives only.
Tail macro-F1 is nominally the table's best (0.063 vs vanilla's 0.059), but at one seed against
a ±0.010 spread no weight is put on it.

**Feature-KD (the generic attention + hidden-state control) trains worse than plain CoT-KD
on both students.** Qwen3-4B: micro-F1 0.153 ± 0.010 (0.163 / 0.152 / 0.142) against vanilla's
0.187 ± 0.007 — Δ **−0.035 [−0.049, −0.021]** (paired bootstrap 95% CI, Wilcoxon p = 2 × 10⁻⁵,
n = 150), PSP@15 −0.034 [−0.045, −0.022], LAS −0.054 [−0.074, −0.035]; still above the base
student (+0.046 [+0.028, +0.066]). More of its generations loop to the cap (valid 0.75–0.83
vs 0.79–0.85), fidelity is close (PPL 1.59 vs 1.52, BLEU-4 0.16 vs 0.17) and the teacher-forced
decision margins are level (M1 P1 0.87 vs 0.89, P2C 0.77 vs 0.79). Its training CE ends
higher (0.43 vs 0.38, KL 0.15 vs 0.11): matching every head at every sampled position through
the bucket-pooled KL and the normalised hidden MSE (weights 1 / 1, four uniformly mapped layer
pairs) spends capacity the answer does not get back. On the cross-family student the same
control is harmful outright: SmolLM3-3B feature-KD reaches 0.062 against vanilla's 0.130 ± 0.025 (two seeds;
Δ −0.060 [−0.080, −0.038], p = 2 × 10⁻⁷), with **64% of generations looping to the cap**
(valid 0.36; mean 12.5k tokens) although its teacher-forced margins are as good as vanilla's
(M1 P1 0.86 vs 0.88) — the free-running behaviour breaks, not the decisions; hidden states
matched across architectures (36 vs 40 layers, 2,048 vs 5,120 wide, through a linear adapter)
are the likely culprit and the row is reported as measured. This is the row Mech must beat by
more than the seed spread, and it already says that attention-matching machinery is not where
a gain comes from by itself; whether *which* heads and *which* positions matter is the DT-001
question (its objective is sparse — a median of 562 supervised rows × 40 heads per note — for this reason).

**GOLD (cross-family on-policy, SmolLM3-3B, 1 epoch) is a measured null — micro-F1 0.000 on
150/150 notes — and the mechanism metrics say exactly why.** This row is reported rather than
dropped, and the cause is identified rather than asserted, because a zero in a baseline table
is otherwise indistinguishable from a botched run.

*What the model does.* It is not degenerate. 92 / 150 generations close a well-formed answer
block (valid 0.61) and the reasoning is fluent and on-topic — it even names correct billable
codes in prose ("M0600, which is the correct code"). But the final JSON emits **3-character ICD
categories instead of billable codes**: `["I48","M06","J45","I10","E03","M80"]` where the gold
set contains `I48.91`, `M06.09`, `J45.909`. Every prediction therefore fails inventory
validation and **0 / 150 notes yield a single scored code**, so micro-F1, P@k, PSP@k and PSnDCG@k
are all exactly 0. Teacher-trace PPL 2.13 (the table's highest) and BLEU-4 0.116 (low, though SmolLM3-3B's base,
Mech and feature-KD rows are lower: 0.025, 0.090, 0.106) are finite and confirm a coherent policy, not a collapsed one.

*Where the failure is, mechanistically.* M1 localises it to **phase 2**. Against the base
SmolLM3 student (P1 0.731 / P2 0.379 / P2C 0.721) GOLD improves chapter selection
(**P1 0.832**) and leaves contrastive refinement near base (**P2C 0.732**), but its **P2 margin
is *below* base and still negative: 0.355 positive, median −1.04 nats**, where plain CoT-KD on
the same student reaches 0.592 / +1.08. P2 events are precisely the "which full code inside
this category" decisions — so the metric that was pre-registered to detect phase-2 refinement
failure reports its absence, and the category-level output is that absence made visible in the
answer. The task score and the mechanism score fail *together and in the same place*, which is
the strongest internal evidence available that the null is real rather than a scoring artefact.

*Cause, and why it is a disclosed deviation rather than a mystery.* This arm ran under three
pre-registered deviations forced by memory (§2 footnote, LOGBOOK 2026-09-18): 1 epoch, rollouts
capped at **6,144 tokens**, and — the operative one — the **teacher completion truncated to the
same cap for 200 / 500 training traces**. The teacher's median trace is ≈ 6k tokens with a p90
near 9.7k, so truncation removes the *end* of the longer traces, which is exactly where the
answer block and its full-code emissions live. The arm was thus trained with phase-1 reasoning
intact and phase-2 emission systematically amputated on 40% of its data, and it learned the
truncated behaviour. An earlier attempt at λ = 1.0 failed differently and more loudly (policy
collapse to repeated `0`s, valid 0.00); λ = 0.5 fixed *that* failure — the run's ULD losses are
healthy end to end, minimum matched 7.43 against a 4.0 collapse floor — which is why the
training-loss monitor reported healthy to the last step. **Loss health did not predict task
failure here, and that is the lesson the run buys:** a generation-level probe on a handful of
notes mid-run is the check that would have caught it, and it is cheap.

*Consequence for the table.* The cross-family on-policy cell is unresolved, not refuted: what
is measured is GOLD *under a 6,144-token cap*, not GOLD. The honest reading is that ULD-based
on-policy distillation of a long-trace task needs a rollout budget the hardware did not allow
here, and the row is labelled with its cap wherever it is quoted. The same-family on-policy
cell (OPD, no truncation, `clipped_ratio` 0 throughout) carries the on-policy comparison.

**Mech (MISTILL, Qwen3-4B 3 seeds; SmolLM3-3B 2 seeds) installs the mechanism it supervises and pays
for it on everything else.** On Qwen3-4B the three seeds land at **0.149 ± 0.002** micro-F1 against
vanilla's 0.187 ± 0.007 — Δ −0.034 [−0.050, −0.018], Wilcoxon p 4e-5 on the same 150 notes, seed-averaged
per note; paired seed-to-seed, lower on 234 of 450 note-pairs — the same level as feature-KD (0.153),
with LAS −0.075 [−0.095, −0.056], PSP@15 −0.030, and P1 / P2 recovery below feature-KD (0.858 / 0.713 vs
0.873 / 0.726; vanilla 0.888 / 0.746). The one readout it wins is the one its loss targets: **M1 P2C
0.803 ± 0.001, above vanilla's 0.791 ± 0.002 and every other arm, higher on 241 of 441 seed-matched
note-pairs (p < 10⁻⁴)**. Its generations are valid more often than vanilla's (0.893 vs 0.824; OPD's 0.973 and the
bf16 vanilla's 0.898, §5.9, are higher) and shorter (7,045 vs 7,851 tokens), so the deficit is in the completed answers: precision 0.243
vs 0.296, recall 0.108 vs 0.137. A same-seed replicate trained on different hardware
(`Qwen3-4B__mech__s2_gh200`, §5.7) reproduces seed 2 to 0.155 vs 0.150 and P2C to 0.802 vs 0.804, so the
task gap is ≈ 8× the one-seed noise and the P2C gain ≈ 4×. On SmolLM3-3B the Mech row is a negative at
feature-KD's level (**0.051 ± 0.013** over two seeds — 0.060 / 0.042 — vs 0.062; vanilla 0.130 ± 0.025 over two
seeds; paired −0.071, p 1.2 × 10⁻¹²) with feature-KD's failure mode — 68% / 73% of generations run to the cap — **in both forms of the
objective**: an attention-only cell (§5.7) reproduces it
(0.036, 70% cap hits, M1 identical to the third decimal), so the cross-tokenizer offset in the interaction
term, though real in the training loss, is not the cause. What the cross-family student needs from
distillation is to stop generating — the base runs to the cap on 85% of notes, vanilla CoT-KD takes that
to 41% — and part of Mech's looping is the bf16 training's: vanilla trained at Mech's precision also runs to the cap
on 62% of notes (valid 0.380, against Mech's 0.297 and fp32 vanilla's 0.547; §5.9), so the attention term is not
shown to cause it. The learning curve (§5.7) puts the Qwen task gap
between 250 and 500 training notes and shows the P2C lead at every size; what the P2C gain is made of is
answered causally in §5.4: mechanism transfer on the student's own heads, carried by the teacher's event
positions rather than by its head identities.

### 5.4 M4 — causal recovery of the mechanism in the students, on their own heads

`scripts/read_m4.py --prefix M6-` over `artifacts/M6-*/faithfulness2.json`, regenerated by the command in §7.
Each arm is knocked in at **its own** global top-k (from `HD-S-<arm>/`, the HD attribution run on that
checkpoint over 100 *validation* traces), on **all 150 held-out test notes**; the teacher row is HD-002 on its
100 validation notes. `ki@k` is the fraction of the clean decision restored when the top-k heads are knocked into a
donor note's context, median over notes of the per-note mean; `nec@40` the margin drop (nats) when they are
ablated; `rand` the same measurement on a random set of the same size, printed beside every recovery because a
recovery of 0.9 means nothing until the floor is known — and the floors differ by student (SmolLM3 0.10–0.15 vs
Qwen3-4B 0.03–0.07), so absolute values are **not** comparable across students. DT-000's 20-note cells
(`M4-*/`) were re-run at 150 here; two of their readings did not survive (below).

| arm | notes | P1 ki@8 | P1 ki@40 | P1 ki@40 rand | P1 nec@40 | P2C ki@40 | P2C ki@40 rand | P2 ki@40 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B__base | 150 | 0.734 | 0.946 | 0.043 | 1.553 | 0.788 | 0.030 | 0.815 |
| Qwen3-4B__vanilla__s0 | 150 | 0.771 | 0.945 | 0.063 | 1.839 | 0.840 | 0.035 | 0.749 |
| Qwen3-4B__vanilla__s1 | 150 | 0.767 | 0.948 | 0.061 | 1.912 | 0.848 | 0.038 | 0.763 |
| Qwen3-4B__vanilla__s2 | 150 | 0.767 | 0.943 | 0.064 | 1.889 | 0.891 | 0.035 | 0.664 |
| Qwen3-4B__feature_kd__s0 | 150 | 0.836 | 0.962 | 0.068 | 2.282 | 0.844 | 0.048 | 0.888 |
| Qwen3-4B__mech__s0 | 150 | 0.722 | 0.956 | 0.054 | 2.358 | 0.873 | 0.025 | 0.736 |
| Qwen3-4B__mech__s1 | 150 | 0.727 | 0.955 | 0.053 | 2.314 | 0.870 | 0.025 | 0.736 |
| Qwen3-4B__mech__s2 | 150 | 0.726 | 0.958 | 0.055 | 2.296 | 0.874 | 0.026 | 0.734 |
| Qwen3-4B__mech_randheads_t1__s0 | 150 | 0.776 | 0.958 | 0.057 | 1.904 | 0.869 | 0.032 | 0.880 |
| Qwen3-4B__mech_randpos_t1__s0 | 150 | 0.634 | 0.907 | 0.055 | 1.763 | 0.631 | 0.042 | 0.771 |
| SmolLM3-3B__base | 150 | 0.841 | 0.985 | 0.134 | 2.700 | 0.416 | 0.107 | 0.809 |
| SmolLM3-3B__vanilla__s0 | 150 | 0.810 | 0.975 | 0.126 | 1.957 | 0.541 | 0.105 | 0.735 |
| SmolLM3-3B__vanilla__s1 | 150 | 0.814 | 0.978 | 0.130 | 2.001 | 0.523 | 0.098 | 0.714 |
| SmolLM3-3B__feature_kd__s0 | 150 | 0.873 | 0.988 | 0.139 | 2.306 | 0.628 | 0.099 | 0.933 |
| SmolLM3-3B__mech__s0 | 150 | 0.887 | 1.004 | 0.147 | 2.433 | 0.789 | 0.121 | 0.866 |
| SmolLM3-3B__mech__s1 | 150 | 0.888 | 1.006 | 0.149 | 2.481 | 0.774 | 0.127 | 0.868 |
| SmolLM3-3B__mech_randheads_t1__s0 | 150 | 0.887 | 0.999 | 0.144 | 2.131 | 0.585 | 0.116 | 0.725 |
| SmolLM3-3B__mech_randpos_t1__s0 | 150 | 0.859 | 0.993 | 0.117 | 2.232 | 0.304 | 0.095 | 0.891 |
| teacher (HD-002, val) | 100 | 0.472 | 0.915 | 0.041 | 1.350 | 0.847 | 0.015 | 0.821 |

**Phase 1 is saturated everywhere, including undistilled** — every arm restores 0.91–1.00 of the chapter decision
at k = 40, the base students 0.946 / 0.985, at or above the teacher's 0.915. Chapter selection is not what
distillation installs; P1 recovery cannot discriminate arms and is not presented as if it did.

**Phase 2C is where arms separate, and on the primary student the comparison must be seed-matched.** Two seeds
of the *same* method separate with a highly significant sign test (vanilla s2 − s1 at P2C +0.040, higher on 112
of 150, p 10⁻⁹; at P2 the spread is 0.099), so a single-seed comparison is uninterpretable: vanilla s2 beats
every Mech seed at P2C and loses to every one at P2 on 144 of 150 notes. Paired per note within a seed and pooled
over the three seed pairs (`scripts/m4_paired.py`, 450 note-pairs), **Mech − vanilla is +0.011 at P1 (319 / 131,
p 4 × 10⁻¹⁹), +0.011 at P2 (254 / 196, p 0.007) and +0.011 at P2C (250 / 200, p 0.02)**. Mech's three seeds agree
within 0.004 on every phase; vanilla's do not — the mechanism objective determines how strongly the student's own
circuit restores the decision, CoT distillation leaves it to the seed. (*Which* heads carry it is seed-stable under
both: own top-40 overlap at P2C 39 / 40 between Mech seed pairs, 36–38 / 40 between vanilla's, 39 / 40 between
SmolLM3's two vanilla seeds.)

**On Qwen3-4B the controls say the positions carry the transfer.** RandHeads — the same
objective on forty *random* heads at the teacher's decision events — matches Mech at P2C (0.869 vs 0.870–0.874;
paired 70 / 80, 73 / 77, 79 / 71 against the three seeds, p 0.46–0.81) and exceeds it at P2 (0.880 vs 0.736,
150 / 150). RandPos — the student's own top-ranked heads (the HD pool) at random positions — collapses the near-miss
circuit: P2C 0.631,
**0.16 below the untrained base**, lower than every Mech seed on 136–138 of 150 notes (p < 10⁻²⁶) and lower than
vanilla on 137 of 150. All three mechanism arms pay a similar task cost (micro-F1 0.129–0.149 against vanilla's
0.187). Supervising attention at the teacher's decision events raises causal recovery when random or top-ranked
heads carry the signal; supervising the student's own top-ranked heads at the wrong events destroys it. §5.8 sharpens
both halves: random heads at random positions are inert (RandBoth = Mech), so the collapse needs the student's own
ranked heads at the wrong positions, and the 40 most negatively attributed heads at the true events push P2C below the
base (0.717) — head identity is interchangeable on this student only among random and top-ranked heads.

**On the cross-family student the mechanism is installed where it was absent.** SmolLM3-3B's base restores only
**0.416** of the P2C decision against a **0.107** floor — causally near-absent, on 23 of 150 notes no better than
random heads. CoT-KD lifts it to 0.541 / 0.523 on two seeds (seed 0 higher than the base on 108 / 149 notes),
feature-KD to 0.628, and **Mech to 0.789 — higher than vanilla on 129 of 150 notes (p 4 × 10⁻²⁰)**, on heads its
own attribution ranked. Its task row is 0.060 against vanilla's 0.148 (two seeds each: 0.051 ± 0.013 vs 0.130 ±
0.025). **A second Mech seed reproduces it:** 0.774, indistinguishable from seed 0 per note (median Δ +0.001, 76 /
74, p 0.93) and +0.225 over vanilla on the same 129 of 150 notes; against the second vanilla seed both Mech seeds
win by +0.245 / +0.267, and seed-matched over the two pairs Mech − vanilla is **+0.248** (257 of 300 note-pairs,
p 3 × 10⁻³⁸). **The same-student seed band:** vanilla's two seeds differ by 0.022 in mean P2C recovery (0.550 /
0.528) where Mech's differ by 0.002, but neither pair separates per note at P2C (vanilla p 0.68, Mech p 0.93); at
P2 vanilla's do (−0.021, lower on 94 / 150, p 0.002) and Mech's barely (+0.005). On this student CoT-KD alone is
steady at P2C — unlike Qwen3-4B — so Mech's reproducibility here shows in magnitude, at P2 and on the read side
(§5.5). At k = 8 Mech and vanilla
tie (per-note means 0.21–0.25), so the installed mechanism lives in the top-40 set, not a few heads (§5.8: how
concentrated it is follows how much is installed). Both feature-matching methods
install more P2C mechanism than CoT-KD here while scoring far below it on the task: on this student causal
mechanism recovery and task quality come apart.

**On the student that lacks the mechanism, the 2 × 2 comes out differently: the heads matter too.** RandPos
destroys here as on Qwen — P2C **0.304**, below the untrained base (lower on 94 of 150, p 0.002) and 0.47 below
Mech (139 / 150). But RandHeads installs only a fraction: **0.585** against Mech's 0.789 / 0.774 (lower on 123 / 121
of 150, p ≈ 10⁻¹⁵), 0.07 above CoT-KD at P2C (88 / 62, p 0.04) and nothing above it at P2 (p 0.81). The task does
not tell the three apart (micro-F1 0.061 / 0.063 against Mech's 0.060 / 0.042; paired p 0.40 / 0.44). So the
teacher's decision positions are necessary on both students; head identity is interchangeable where the base
already has the mechanism (Qwen3-4B restores 93% of the teacher undistilled), and where it does not, which heads are
supervised sets how much is installed. The carriers are not the supervised heads, though: in every arm the installed
mechanism lives in the base's own top-ranked heads (§5.8 — the base's 40 most negatively attributed heads, supervised at
the events, install at least as much as its top-40, into the same natural top heads). The arms' own rankings agree:
RandHeads' own P2C top-40 shares 34 heads with Mech's, RandPos's 29.

**Two 20-note readings withdrawn.** DT-000 read SmolLM3 vanilla at 0.685 and feature-KD at 0.677 (vanilla ≥
feature-KD); at 150 notes they are 0.541 and 0.628, and the order inverts (feature-KD higher on 101 of 150). And
DT-000's "the mechanism ordering matches the task ordering on Qwen3-4B" rested on vanilla s0 0.881 > feature-KD
0.814 at 20 notes; at 150 the seed-matched pair ties (vanilla s0 0.840 vs feature-KD s0 0.844; per note +0.001, 76 / 74,
p 0.93), though vanilla's seed 2 sits above feature-KD (+0.044, 98 / 52, p 2 × 10⁻⁴). The 20-note cells were descriptive, as
labelled; these replace them.

*Caveats.* One seed for every arm except Mech (three on Qwen3-4B, two on SmolLM3-3B) and vanilla on Qwen3-4B; the
controls are one seed each on SmolLM3-3B, and RandHeads has two on Qwen3-4B (§5.8, tier C); SmolLM3's vanilla has two
seeds. `nec@40` is an unnormalised margin drop and scales with the clean margin; it is reported, not
interpreted, and never compared across hardware. The random floors are re-drawn per bin: every §6 cell ran
bins k = 8 / 40, DT-000's and the teacher's five — the reported cells are unaffected, the floors differ by draw.

### 5.5 M2 / M3 / M5 — the read side of mechanism recovery, on each arm's own heads

M4 asks whether the decision can be *restored* by writing an arm's own top heads into another patient's context.
M2 and M3 ask what those heads **read** while making it: M2, how much more of their attention lands on the emitted
code's inventory lines than the block prior would give (a lift of 1.0 is chance), at P1 and at P2C; M3, how much
of the contrastive heads' attention lands on earlier mentions of the *near-miss* rather than of the code itself.
M5 asks *when* the chapter is decided: the forced-suffix locus, in tokens before the letter. All on the arm's own
ranked heads (100 val traces) and read on all **150 test notes**. The teacher row is HD-002's own read side on its
100 val traces, a reference point, not part of any paired comparison.

| arm | notes | M2 P1 lift top (rand), won | M2 P2C lift top (rand), won | M3 P2C near-miss / own (rand) | M3 top head: near-miss/own | M5 locus median [p10, p90] | M5 at q / window / inherited |
|---|---|---|---|---|---|---|---|
| teacher (HD-002) | 100 | 3.04 (1.25), 99/100 | 3.38 (1.95), 93/100 | 0.054 / 0.030 (0.013) | L30H11 0.263/0.088 | 9 [2, 60] | 0.01 / 0.27 / 0.35 |
| Qwen3-4B__base | 150 | 1.74 (0.68), 150/150 | 2.56 (1.17), 150/150 | 0.074 / 0.041 (0.026) | L24H21 0.263/0.109 | 8 [1, 47] | 0.03 / 0.29 / 0.28 |
| Qwen3-4B__vanilla__s0 | 150 | 2.00 (0.82), 150/150 | 3.23 (1.46), 149/150 | 0.077 / 0.059 (0.022) | L24H21 0.255/0.095 | 7 [1, 48] | 0.02 / 0.25 / 0.24 |
| Qwen3-4B__vanilla__s1 | 150 | 2.13 (0.73), 150/150 | 3.30 (1.28), 150/150 | 0.077 / 0.059 (0.023) | L24H21 0.257/0.099 | — | — |
| Qwen3-4B__vanilla__s2 | 150 | 2.12 (0.85), 150/150 | 3.81 (1.26), 150/150 | 0.081 / 0.058 (0.021) | L24H21 0.231/0.082 | — | — |
| Qwen3-4B__feature_kd__s0 | 150 | 1.92 (1.03), 150/150 | 3.05 (1.57), 150/150 | 0.066 / 0.043 (0.014) | L24H21 0.239/0.084 | — | — |
| Qwen3-4B__mech__s0 | 150 | 2.26 (0.77), 149/150 | 3.65 (1.56), 148/150 | 0.067 / 0.053 (0.023) | L24H21 0.231/0.088 | 7 [1, 39] | 0.02 / 0.24 / 0.20 |
| Qwen3-4B__mech__s1 | 150 | 2.24 (0.78), 149/150 | 3.67 (1.55), 149/150 | 0.067 / 0.054 (0.024) | L24H21 0.234/0.090 | — | — |
| Qwen3-4B__mech__s2 | 150 | 2.28 (1.05), 149/150 | 3.57 (1.70), 140/150 | 0.071 / 0.046 (0.024) | L24H21 0.233/0.091 | — | — |
| Qwen3-4B__mech_randheads_t1__s0 | 150 | 2.30 (1.13), 150/150 | 3.66 (2.21), 150/150 | 0.065 / 0.040 (0.017) | L34H30 0.213/0.150 | — | — |
| Qwen3-4B__mech_randpos_t1__s0 | 150 | 2.20 (0.85), 150/150 | 2.93 (1.45), 148/150 | 0.044 / 0.026 (0.021) | L24H21 0.191/0.070 | — | — |
| SmolLM3-3B__base | 150 | 2.37 (1.21), 150/150 | 3.57 (1.51), 150/150 | 0.081 / 0.046 (0.024) | L25H15 0.194/0.070 | — | — |
| SmolLM3-3B__vanilla__s0 | 150 | 2.95 (1.28), 150/150 | 3.75 (1.64), 150/150 | 0.058 / 0.046 (0.024) | L25H0 0.194/0.065 | — | — |
| SmolLM3-3B__vanilla__s1 | 150 | 3.01 (1.12), 150/150 | 3.87 (1.34), 150/150 | 0.061 / 0.046 (0.016) | L25H0 0.194/0.066 | — | — |
| SmolLM3-3B__feature_kd__s0 | 150 | 2.50 (1.06), 150/150 | 2.74 (1.37), 150/150 | 0.064 / 0.037 (0.025) | L34H0 0.202/0.128 | — | — |
| SmolLM3-3B__mech__s0 | 150 | 2.89 (1.15), 150/150 | 2.65 (1.31), 150/150 | 0.025 / 0.017 (0.012) | L25H0 0.102/0.028 | — | — |
| SmolLM3-3B__mech__s1 | 150 | 2.90 (1.16), 150/150 | 2.65 (1.37), 150/150 | 0.025 / 0.017 (0.015) | L25H0 0.099/0.028 | — | — |
| SmolLM3-3B__mech_randheads_t1__s0 | 150 | 3.90 (1.55), 150/150 | 3.93 (2.01), 150/150 | 0.070 / 0.040 (0.037) | L25H15 0.205/0.084 | — | — |
| SmolLM3-3B__mech_randpos_t1__s0 | 150 | 2.21 (1.24), 150/150 | 2.52 (1.36), 150/150 | 0.049 / 0.045 (0.025) | L26H0 0.112/0.116 | — | — |

**M2 at P1, arm vs arm, paired on the same notes** (sign test on the per-note lift of the arm's own top-16 P1 heads; within a student only).

| comparison | median Δ lift | notes higher | sign p | 95% CI on the win rate |
|---|---|---|---|---|
| Qwen3-4B__vanilla__s0 − Qwen3-4B__base | +0.280 | 123/150 | 0.000 | [0.75, 0.88] |
| Qwen3-4B__vanilla__s1 − Qwen3-4B__base | +0.414 | 133/150 | 0.000 | [0.82, 0.93] |
| Qwen3-4B__vanilla__s2 − Qwen3-4B__base | +0.406 | 133/150 | 0.000 | [0.82, 0.93] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__base | +0.201 | 111/150 | 0.000 | [0.66, 0.81] |
| Qwen3-4B__mech__s0 − Qwen3-4B__base | +0.527 | 148/150 | 0.000 | [0.95, 1.00] |
| Qwen3-4B__mech__s1 − Qwen3-4B__base | +0.527 | 145/150 | 0.000 | [0.92, 0.99] |
| Qwen3-4B__mech__s2 − Qwen3-4B__base | +0.547 | 145/150 | 0.000 | [0.92, 0.99] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__base | +0.571 | 148/150 | 0.000 | [0.95, 1.00] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__base | +0.411 | 141/150 | 0.000 | [0.89, 0.97] |
| Qwen3-4B__vanilla__s1 − Qwen3-4B__vanilla__s0 | +0.134 | 127/150 | 0.000 | [0.78, 0.90] |
| Qwen3-4B__vanilla__s2 − Qwen3-4B__vanilla__s0 | +0.048 | 88/150 | 0.041 | [0.50, 0.67] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__vanilla__s0 | -0.087 | 54/150 | 0.001 | [0.28, 0.44] |
| Qwen3-4B__mech__s0 − Qwen3-4B__vanilla__s0 | +0.215 | 126/150 | 0.000 | [0.77, 0.89] |
| Qwen3-4B__mech__s1 − Qwen3-4B__vanilla__s0 | +0.224 | 126/150 | 0.000 | [0.77, 0.89] |
| Qwen3-4B__mech__s2 − Qwen3-4B__vanilla__s0 | +0.246 | 135/150 | 0.000 | [0.84, 0.94] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__vanilla__s0 | +0.243 | 127/150 | 0.000 | [0.78, 0.90] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__vanilla__s0 | +0.108 | 98/150 | 0.000 | [0.57, 0.73] |
| Qwen3-4B__vanilla__s2 − Qwen3-4B__vanilla__s1 | -0.075 | 52/150 | 0.000 | [0.27, 0.43] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__vanilla__s1 | -0.219 | 28/150 | 0.000 | [0.13, 0.26] |
| Qwen3-4B__mech__s0 − Qwen3-4B__vanilla__s1 | +0.099 | 100/150 | 0.000 | [0.59, 0.74] |
| Qwen3-4B__mech__s1 − Qwen3-4B__vanilla__s1 | +0.108 | 97/150 | 0.000 | [0.56, 0.72] |
| Qwen3-4B__mech__s2 − Qwen3-4B__vanilla__s1 | +0.125 | 108/150 | 0.000 | [0.64, 0.79] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__vanilla__s1 | +0.150 | 105/150 | 0.000 | [0.62, 0.77] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__vanilla__s1 | +0.001 | 76/150 | 0.935 | [0.42, 0.59] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__vanilla__s2 | -0.183 | 13/150 | 0.000 | [0.05, 0.14] |
| Qwen3-4B__mech__s0 − Qwen3-4B__vanilla__s2 | +0.153 | 122/150 | 0.000 | [0.74, 0.87] |
| Qwen3-4B__mech__s1 − Qwen3-4B__vanilla__s2 | +0.137 | 120/150 | 0.000 | [0.73, 0.86] |
| Qwen3-4B__mech__s2 − Qwen3-4B__vanilla__s2 | +0.169 | 125/150 | 0.000 | [0.76, 0.89] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__vanilla__s2 | +0.164 | 129/150 | 0.000 | [0.79, 0.91] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__vanilla__s2 | +0.025 | 83/150 | 0.221 | [0.47, 0.63] |
| Qwen3-4B__mech__s0 − Qwen3-4B__feature_kd__s0 | +0.328 | 148/150 | 0.000 | [0.95, 1.00] |
| Qwen3-4B__mech__s1 − Qwen3-4B__feature_kd__s0 | +0.311 | 150/150 | 0.000 | [0.98, 1.00] |
| Qwen3-4B__mech__s2 − Qwen3-4B__feature_kd__s0 | +0.366 | 147/150 | 0.000 | [0.94, 1.00] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__feature_kd__s0 | +0.368 | 149/150 | 0.000 | [0.96, 1.00] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__feature_kd__s0 | +0.208 | 134/150 | 0.000 | [0.83, 0.94] |
| Qwen3-4B__mech__s1 − Qwen3-4B__mech__s0 | -0.005 | 71/150 | 0.568 | [0.39, 0.56] |
| Qwen3-4B__mech__s2 − Qwen3-4B__mech__s0 | +0.014 | 95/150 | 0.001 | [0.55, 0.71] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__mech__s0 | +0.013 | 88/150 | 0.041 | [0.50, 0.67] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech__s0 | -0.121 | 31/150 | 0.000 | [0.14, 0.28] |
| Qwen3-4B__mech__s2 − Qwen3-4B__mech__s1 | +0.019 | 103/150 | 0.000 | [0.61, 0.76] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__mech__s1 | +0.034 | 95/150 | 0.001 | [0.55, 0.71] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech__s1 | -0.119 | 34/150 | 0.000 | [0.16, 0.30] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__mech__s2 | +0.008 | 79/150 | 0.568 | [0.44, 0.61] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech__s2 | -0.141 | 22/150 | 0.000 | [0.09, 0.21] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech_randheads_t1__s0 | -0.162 | 23/150 | 0.000 | [0.10, 0.22] |
| SmolLM3-3B__vanilla__s0 − SmolLM3-3B__base | +0.594 | 145/150 | 0.000 | [0.92, 0.99] |
| SmolLM3-3B__vanilla__s1 − SmolLM3-3B__base | +0.630 | 148/150 | 0.000 | [0.95, 1.00] |
| SmolLM3-3B__feature_kd__s0 − SmolLM3-3B__base | +0.185 | 102/150 | 0.000 | [0.60, 0.75] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__base | +0.522 | 144/150 | 0.000 | [0.91, 0.99] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__base | +0.532 | 145/150 | 0.000 | [0.92, 0.99] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__base | +1.554 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__base | -0.180 | 37/150 | 0.000 | [0.18, 0.32] |
| SmolLM3-3B__vanilla__s1 − SmolLM3-3B__vanilla__s0 | +0.019 | 97/150 | 0.000 | [0.56, 0.72] |
| SmolLM3-3B__feature_kd__s0 − SmolLM3-3B__vanilla__s0 | -0.431 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__vanilla__s0 | -0.097 | 39/150 | 0.000 | [0.19, 0.34] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__vanilla__s0 | -0.084 | 41/150 | 0.000 | [0.20, 0.35] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__vanilla__s0 | +0.910 | 149/150 | 0.000 | [0.96, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__vanilla__s0 | -0.840 | 1/150 | 0.000 | [0.00, 0.04] |
| SmolLM3-3B__feature_kd__s0 − SmolLM3-3B__vanilla__s1 | -0.445 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__vanilla__s1 | -0.132 | 30/150 | 0.000 | [0.14, 0.27] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__vanilla__s1 | -0.107 | 35/150 | 0.000 | [0.17, 0.31] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__vanilla__s1 | +0.874 | 149/150 | 0.000 | [0.96, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__vanilla__s1 | -0.834 | 1/150 | 0.000 | [0.00, 0.04] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__feature_kd__s0 | +0.326 | 148/150 | 0.000 | [0.95, 1.00] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__feature_kd__s0 | +0.328 | 148/150 | 0.000 | [0.95, 1.00] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__feature_kd__s0 | +1.325 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__feature_kd__s0 | -0.389 | 11/150 | 0.000 | [0.04, 0.13] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__mech__s0 | +0.014 | 99/150 | 0.000 | [0.58, 0.74] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__mech__s0 | +1.016 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__mech__s0 | -0.720 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__mech__s1 | +1.020 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__mech__s1 | -0.736 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__mech_randheads_t1__s0 | -1.726 | 0/150 | 0.000 | [0.00, 0.02] |

**M2 at P2C, arm vs arm, paired on the same notes** (sign test on the per-note lift of the arm's own top-16 P2C heads; within a student only).

| comparison | median Δ lift | notes higher | sign p | 95% CI on the win rate |
|---|---|---|---|---|
| Qwen3-4B__vanilla__s0 − Qwen3-4B__base | +0.851 | 129/150 | 0.000 | [0.79, 0.91] |
| Qwen3-4B__vanilla__s1 − Qwen3-4B__base | +0.860 | 131/150 | 0.000 | [0.81, 0.92] |
| Qwen3-4B__vanilla__s2 − Qwen3-4B__base | +1.250 | 140/150 | 0.000 | [0.88, 0.97] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__base | +0.556 | 128/150 | 0.000 | [0.79, 0.91] |
| Qwen3-4B__mech__s0 − Qwen3-4B__base | +1.114 | 144/150 | 0.000 | [0.91, 0.99] |
| Qwen3-4B__mech__s1 − Qwen3-4B__base | +1.080 | 143/150 | 0.000 | [0.91, 0.98] |
| Qwen3-4B__mech__s2 − Qwen3-4B__base | +0.988 | 140/150 | 0.000 | [0.88, 0.97] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__base | +0.993 | 144/150 | 0.000 | [0.91, 0.99] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__base | +0.308 | 115/150 | 0.000 | [0.69, 0.83] |
| Qwen3-4B__vanilla__s1 − Qwen3-4B__vanilla__s0 | -0.012 | 68/150 | 0.288 | [0.37, 0.54] |
| Qwen3-4B__vanilla__s2 − Qwen3-4B__vanilla__s0 | +0.222 | 99/150 | 0.000 | [0.58, 0.74] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__vanilla__s0 | -0.361 | 48/150 | 0.000 | [0.25, 0.40] |
| Qwen3-4B__mech__s0 − Qwen3-4B__vanilla__s0 | +0.176 | 104/150 | 0.000 | [0.61, 0.77] |
| Qwen3-4B__mech__s1 − Qwen3-4B__vanilla__s0 | +0.234 | 106/150 | 0.000 | [0.63, 0.78] |
| Qwen3-4B__mech__s2 − Qwen3-4B__vanilla__s0 | +0.147 | 95/150 | 0.001 | [0.55, 0.71] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__vanilla__s0 | +0.004 | 77/150 | 0.807 | [0.43, 0.60] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__vanilla__s0 | -0.581 | 36/150 | 0.000 | [0.17, 0.32] |
| Qwen3-4B__vanilla__s2 − Qwen3-4B__vanilla__s1 | +0.249 | 112/150 | 0.000 | [0.67, 0.81] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__vanilla__s1 | -0.310 | 39/150 | 0.000 | [0.19, 0.34] |
| Qwen3-4B__mech__s0 − Qwen3-4B__vanilla__s1 | +0.204 | 107/150 | 0.000 | [0.63, 0.78] |
| Qwen3-4B__mech__s1 − Qwen3-4B__vanilla__s1 | +0.251 | 114/150 | 0.000 | [0.68, 0.83] |
| Qwen3-4B__mech__s2 − Qwen3-4B__vanilla__s1 | +0.163 | 102/150 | 0.000 | [0.60, 0.75] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__vanilla__s1 | +0.009 | 76/150 | 0.935 | [0.42, 0.59] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__vanilla__s1 | -0.563 | 29/150 | 0.000 | [0.13, 0.27] |
| Qwen3-4B__feature_kd__s0 − Qwen3-4B__vanilla__s2 | -0.681 | 10/150 | 0.000 | [0.03, 0.12] |
| Qwen3-4B__mech__s0 − Qwen3-4B__vanilla__s2 | -0.053 | 67/150 | 0.221 | [0.37, 0.53] |
| Qwen3-4B__mech__s1 − Qwen3-4B__vanilla__s2 | -0.017 | 72/150 | 0.683 | [0.40, 0.56] |
| Qwen3-4B__mech__s2 − Qwen3-4B__vanilla__s2 | -0.140 | 55/150 | 0.001 | [0.29, 0.45] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__vanilla__s2 | -0.226 | 41/150 | 0.000 | [0.20, 0.35] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__vanilla__s2 | -0.831 | 10/150 | 0.000 | [0.03, 0.12] |
| Qwen3-4B__mech__s0 − Qwen3-4B__feature_kd__s0 | +0.537 | 147/150 | 0.000 | [0.94, 1.00] |
| Qwen3-4B__mech__s1 − Qwen3-4B__feature_kd__s0 | +0.579 | 146/150 | 0.000 | [0.93, 0.99] |
| Qwen3-4B__mech__s2 − Qwen3-4B__feature_kd__s0 | +0.481 | 144/150 | 0.000 | [0.91, 0.99] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__feature_kd__s0 | +0.449 | 138/150 | 0.000 | [0.86, 0.96] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__feature_kd__s0 | -0.208 | 39/150 | 0.000 | [0.19, 0.34] |
| Qwen3-4B__mech__s1 − Qwen3-4B__mech__s0 | +0.013 | 90/150 | 0.018 | [0.52, 0.68] |
| Qwen3-4B__mech__s2 − Qwen3-4B__mech__s0 | -0.060 | 44/150 | 0.000 | [0.22, 0.37] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__mech__s0 | -0.142 | 47/150 | 0.000 | [0.24, 0.39] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech__s0 | -0.749 | 8/150 | 0.000 | [0.02, 0.10] |
| Qwen3-4B__mech__s2 − Qwen3-4B__mech__s1 | -0.087 | 31/150 | 0.000 | [0.14, 0.28] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__mech__s1 | -0.170 | 43/150 | 0.000 | [0.22, 0.37] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech__s1 | -0.765 | 7/150 | 0.000 | [0.02, 0.09] |
| Qwen3-4B__mech_randheads_t1__s0 − Qwen3-4B__mech__s2 | -0.087 | 57/150 | 0.004 | [0.30, 0.46] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech__s2 | -0.686 | 5/150 | 0.000 | [0.01, 0.08] |
| Qwen3-4B__mech_randpos_t1__s0 − Qwen3-4B__mech_randheads_t1__s0 | -0.620 | 11/150 | 0.000 | [0.04, 0.13] |
| SmolLM3-3B__vanilla__s0 − SmolLM3-3B__base | +0.077 | 86/150 | 0.086 | [0.49, 0.65] |
| SmolLM3-3B__vanilla__s1 − SmolLM3-3B__base | +0.191 | 113/150 | 0.000 | [0.68, 0.82] |
| SmolLM3-3B__feature_kd__s0 − SmolLM3-3B__base | -0.943 | 5/150 | 0.000 | [0.01, 0.08] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__base | -0.957 | 2/150 | 0.000 | [0.00, 0.05] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__base | -0.964 | 1/150 | 0.000 | [0.00, 0.04] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__base | +0.172 | 98/150 | 0.000 | [0.57, 0.73] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__base | -1.034 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__vanilla__s1 − SmolLM3-3B__vanilla__s0 | +0.141 | 139/150 | 0.000 | [0.87, 0.96] |
| SmolLM3-3B__feature_kd__s0 − SmolLM3-3B__vanilla__s0 | -1.185 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__vanilla__s0 | -1.152 | 1/150 | 0.000 | [0.00, 0.04] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__vanilla__s0 | -1.180 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__vanilla__s0 | -0.008 | 73/150 | 0.807 | [0.40, 0.57] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__vanilla__s0 | -1.194 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__feature_kd__s0 − SmolLM3-3B__vanilla__s1 | -1.313 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__vanilla__s1 | -1.320 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__vanilla__s1 | -1.337 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__vanilla__s1 | -0.144 | 57/150 | 0.004 | [0.30, 0.46] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__vanilla__s1 | -1.304 | 0/150 | 0.000 | [0.00, 0.02] |
| SmolLM3-3B__mech__s0 − SmolLM3-3B__feature_kd__s0 | -0.038 | 64/150 | 0.086 | [0.35, 0.51] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__feature_kd__s0 | -0.065 | 58/150 | 0.007 | [0.31, 0.47] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__feature_kd__s0 | +1.146 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__feature_kd__s0 | -0.102 | 57/150 | 0.004 | [0.30, 0.46] |
| SmolLM3-3B__mech__s1 − SmolLM3-3B__mech__s0 | -0.010 | 59/150 | 0.011 | [0.31, 0.48] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__mech__s0 | +1.214 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__mech__s0 | -0.089 | 60/150 | 0.018 | [0.32, 0.48] |
| SmolLM3-3B__mech_randheads_t1__s0 − SmolLM3-3B__mech__s1 | +1.224 | 150/150 | 0.000 | [0.98, 1.00] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__mech__s1 | -0.058 | 56/150 | 0.002 | [0.30, 0.46] |
| SmolLM3-3B__mech_randpos_t1__s0 − SmolLM3-3B__mech_randheads_t1__s0 | -1.305 | 0/150 | 0.000 | [0.00, 0.02] |

**M2 discriminates at both phases and, across §5.4's arms, agrees with the causal readout at P2C on the primary
student.**
Seed-matched and pooled over the three Mech / vanilla pairs (per-note lifts from `readside.json`), Mech − vanilla
is **+0.170 at P1** (348 / 102, p 2 × 10⁻³²) and **+0.113 at P2C** (273 / 177, p 7 × 10⁻⁶); every Mech seed beats
feature-KD at P2C on 144–147 of 150 notes. The read side carries the same seed band as M4 (vanilla s2 − s1 at P2C
+0.249, 112 / 150). What the arms' own P2C heads look at, by category (`scripts/read_shares.py`): the teacher's
put 0.260 of their attention on the code's prefix in the trace (random 0.087); **Mech's put 0.264 / 0.265 /
0.277 — the teacher's share to the second decimal, seed-stable** — against vanilla's 0.196 / 0.193 and the base's
0.185, and they leave the sink as the teacher's do (0.103 vs vanilla 0.151, teacher 0.159). RandHeads' heads read
the prefix at 0.290; RandPos' at **0.076**, less than half the base — the same asymmetry as M4. Across the §5.8
ablations neither agreement holds: RandBoth restores Mech's P2C with an M2 lift of 2.69 and a prefix share of 0.139,
below the base's, and bottom-40 restores 0.717 with Mech's lift (3.68).

**On the cross-family student the pre-registered M2 at P2C follows the supervision target, not the mechanism.**
Mech's own P2C heads on SmolLM3 read the emitted code's inventory lines *less* than vanilla's (2.65 vs 3.75, lower on
149 / 150; seed 1 identical at 2.65; vanilla's second seed 3.87) while their prefix share overshoots the teacher's (0.439 / 0.441 vs 0.260).
RandPos's heads have the same lift as Mech's (2.52), RandHeads' the same as vanilla's (3.93; paired −0.008, p 0.81):
M2 separates the arms that supervise the HD pool from those that do not, while Mech and RandPos, sharing the lift,
restore 0.789 and 0.304 of the decision. The **prefix share** is the read-side quantity that follows recovery on
both students — here RandPos 0.050 < base 0.121 < vanilla 0.165 < RandHeads 0.284 < Mech 0.44, the order of their
P2C knock-in, and on Qwen3-4B RandPos's 0.076 is likewise the floor — across §5.4's arms. The §5.8 ablations break it
on both students (Qwen3-4B RandBoth 0.139 at recovery 0.863; SmolLM3-3B bottom-40 0.279, at RandHeads' level, at the
highest recovery on that student, 0.841). At P2C the inventory-line category is a small
part of the teacher's pattern (0.053), so M2 measures the Phase-1 mechanism well and the Phase-2C one poorly; the
causal readout (§5.4) is the one the P2C claim rests on.

**M3 does not discriminate.** The loop-back is present before distillation and barely moves: on Qwen3-4B one head,
L24H21, is the top loop-back head in 17 of the 23 arms read here, in §5.8 and §5.9, at 0.12–0.26 — L34H30 in the other six
(RandHeads seed 0, bottom-40, attention-only and the three bf16 vanilla seeds, 0.24) — against the teacher's L30H11 (0.263), and the group-level near-miss
share sits at 0.040–0.082 across all twenty. On SmolLM3-3B it *falls* with distillation (0.081 → 0.058 →
0.025 — vanilla 0.058 / 0.061 on its two seeds, both Mech seeds 0.025; RandHeads 0.070, RandPos 0.049; §5.8's bottom-40 0.042, k = 8 0.037) while the task score rises fifty-fold. A quantity that moves the wrong way across a fifty-fold task
improvement is not measuring what the task depends on; M3 joins M4-P1 as a property every arm shares.

**M5 does not discriminate either.** The three students decide the chapter 7–8 tokens before the letter against
the teacher's 9; distillation of either kind moves the median by one token. Mech's tail is tighter (p90 39 vs the
base's 47 and the teacher's 60) and it inherits the region from an earlier code least often (0.21 vs 0.28) —
consistent with the tighter circuit §5.4 shows, descriptive on one seed.

*Note count.* The first pass of this read side (2026-09-20) ran 20 notes because the read passes enumerated
notes from pass-1 attribution; at n = 20 the sign test has 25% power against a 0.65 win rate, and an 11 / 20
comparison was briefly written up as a dissociation. Pass 1 was made optional (`--no-attr`) for the read side
and then for the knock-in and locus passes — gated by reproducing a 20-note cell without it to the third decimal
— and every number above is on 150 notes.

### 5.6 MISTILL at pilot size: how the objective was selected (val, 100 train notes)

*Everything here is on the 100 **val** notes (`tr006k` / TR-007), Qwen3-4B, 100 train notes,
2 epochs — the selection stage, reported as such. The comparison arm is vanilla CoT-KD trained on
the same 100 notes ("vanilla-100"); the untrained student ("base") and the teacher's own M1 on its
own traces anchor the mechanism numbers. Tier-1 rows on the 150 test notes are §5.3.*

**The pre-registered write term is a measured negative, in both forms.** The plan's third term per
phase, `(c^S − c^T)²` on the pooled heads' margin contribution, is minimised by a constant `c^S`
when the student does not yet track the teacher: trained at λ = (1, 1) its Phase-1 value fell 93%
while the student–teacher correlation of `c` went from +0.11 to −0.06, the supervised heads
stopped carrying the chapter margin (M1 P1 0.815 → 0.300), and every cell of the pre-registered
3 × 3 λ grid scored below the untrained student (0.033–0.048 vs 0.076). Standardising `c` per note
before the squared error makes the term learn the pattern (correlation +0.38) and still leaves the
arm below vanilla at every λ tried, below the base on completed answers, with M1 down in every
phase. Without the term the objective clears the base:

| arm (λ_P1 = λ_P2 = λ), seed 0 | val micro-F1 | valid | M1 P2C |
|---|---|---|---|
| base (untrained) | 0.076 | 0.99 | 0.752 |
| vanilla-100 | 0.101 | 0.90 | 0.752 |
| pre-registered objective, best of 9 λ cells | 0.048 | 0.99 | 0.766 |
| standardised write term, λ = 1 / 0.3 / 0.1 | 0.056 / 0.071 / 0.066 | 0.71 / 0.76 / 0.89 | 0.743 / 0.743 / 0.750 |
| **attention + interaction**, λ = 1 / 0.3 / 0.1 | 0.086 / 0.074 / **0.110** | 0.75 / 0.83 / 0.92 | 0.778 / 0.775 / 0.773 |

**λ, and a dose-response.** At λ = 1 the mechanism terms carry about ten times the task loss's
gradient, and the arms over-generate: 94 of the 100 val notes strip the discharge diagnosis, and
those are the notes whose generations run to the 16,384-token cap (27–29% of them at λ = 1
against vanilla's 11% and the base's 1%). The pre-registered floor of 0.3 was therefore extended
to 0.1, disclosed as an extension. Paired per note against vanilla-100 on the same seed, the
attention + interaction arm's M1 shifts scale with λ — P2C +0.024 / +0.034 / +0.041 and P1
−0.007 / −0.015 / −0.020 at λ = 0.1 / 0.3 / 1, every P2C shift p < 10⁻⁴ — while validity and the
task score fall with λ. The objective moves the contrastive decision toward the teacher in
proportion to its weight, the other phases slightly away, and the task holds only at the smallest
weight. λ = 0.1 is the arm.

**The selected arm against same-size vanilla, three seeds each, paired per note.**

| | vanilla-100 (3 seeds) | Mech, λ = 0.1 (3 seeds) | seed-matched paired test, 300 note-pairs |
|---|---|---|---|
| task micro-F1 | 0.101 / 0.092 / 0.091 = **0.095 ± 0.006** | 0.110 / 0.099 / 0.103 = **0.104 ± 0.006** | higher 116 / lower 86 / tied 98, **p 0.04**, +0.012 |
| valid | 0.90 / 0.95 / 0.91 | 0.92 / 0.91 / 0.97 | — |
| M1 P2C (base 0.752, teacher 0.807) | 0.752 / 0.751 / 0.752 — at the base | 0.773 / 0.772 / 0.772 — **37% of the gap** | higher 202 / lower 31, **p < 10⁻⁴**, +0.024 |
| M1 P1 (base 0.815, teacher 0.887) | 0.839 / 0.837 / 0.840 — 33% of the gap | 0.832 / 0.831 / 0.832 — 24% | lower 100 / higher 42, p < 10⁻⁴, −0.007 |
| M1 P2 (base 0.647, teacher 0.750) | 0.665 / 0.664 / 0.671 | 0.663 / 0.663 / 0.667 | 105 / 146, p 0.01, −0.003 |
| M2 region lift of the supervised heads, top-16 median (P1 / P2 / P2C) | 2.01–2.09 / 3.29–3.31 / 2.61–2.68 | 2.28–2.33 / 3.56–3.58 / 2.84–2.89 | every Mech × vanilla seed pairing higher on **78–99 of 100 notes**, +0.20 to +0.32, all p < 10⁻⁴; vanilla's seeds differ from each other by ≤ 0.03 |

On the task the Mech student is at least the vanilla student, with a small edge the per-note
paired test supports and a three-seed comparison of means cannot (t ≈ 2). On the mechanism the two
are unambiguously different: the supervised heads read the emitted code's region an order of
magnitude more than seed noise moves it — attention leaves the sink token for the same-category
block lines and the code prefix, the teacher's pattern of §5.5 — and they carry the near-miss
decision a third of the way from the base to the teacher, where vanilla distillation on the same
notes leaves it at the base on every seed. The cost is a small, significant drop on the chapter
decision, the phase §5.4 and the teacher anchor show to be nearly saturated already. Whether the
P1 cost can be removed while keeping the P2C gain is one cell of the tier-1 batch (λ_P1 = 0.03).

*What this section does not show:* anything at tier-1 size — that is §5.3's Mech rows and §5.7 — or the
read side on each arm's own ranked heads, which is §5.4 and §5.5.
Commands: `scripts/pilot_compare.py {breakdown,paired,pooled,m2}` on the `artifacts/DT-001/eval/`
and `M2val-*/` directories; `slurm/m2val.sh` for the M2-on-val read; `scripts/diag_mech_terms.py`
for the write-term diagnostics.

### 5.7 Tier 1 and the learning curve: the arms tie at matched precision (DT-001 §4–§5)

*150 test notes throughout; Qwen3-4B; seed 0 unless stated; every number from the evaluation
directories via `scripts/pilot_compare.py`. The 500-note rows are the §5.3 Mech rows.*

| train notes | micro-F1 vanilla / Mech | valid | PSP@15 | LAS | M1 P1 | M1 P2 | **M1 P2C** | paired per note |
|---|---|---|---|---|---|---|---|---|
| 0 (base) | 0.104 | 0.99 | 0.074 | 0.093 | 0.813 | 0.660 | 0.759 | — |
| 100 | 0.114 / 0.104 | 0.95 / 0.86 | 0.078 / 0.071 | 0.139 / 0.119 | 0.846 / 0.841 | 0.682 / 0.679 | 0.757 / **0.774** | task 58 / 59, p 1.0; P2C 102 / 21, p < 10⁻⁴ |
| 250 | 0.119 / **0.132** | 0.91 / 0.91 | 0.084 / 0.090 | 0.151 / 0.157 | 0.856 / 0.854 | 0.704 / 0.708 | 0.768 / **0.793** | task 67 / 54, p 0.28; P2C 111 / 15, p < 10⁻⁴ |
| 500 | **0.193** / 0.151 | 0.85 / 0.91 | 0.143 / 0.114 | 0.271 / 0.201 | 0.888 / 0.857 | 0.746 / 0.712 | 0.794 / **0.802** | 3 seeds: task p 0.001, −0.038; P2C p < 10⁻⁴, +0.012 |

The two arms tie on the task at 100 and 250 training notes and separate at 500, where vanilla gains
+0.068 from 250 to 500 and Mech +0.018. The 100- and 250-note points are precision-matched (both arms bf16
master weights); the 500-note vanilla row is DT-000's fp32 run, so the one point where the gap opens is the one that
mixes precisions. At 493 notes the precision-matched vanilla (§5.9) scores 0.143 ± 0.007 against Mech's 0.149 ± 0.002
(per note −0.007 [−0.019, +0.005]): at matched precision the arms tie on the task at every size. Mech leads on M1 P2C at every size — by
+0.024, +0.032 and +0.012 — most at 250 and least at 500, where vanilla reaches 0.79 on its own.

**Two extra tier-1 cells, one seed each.** Lowering the Phase-1 weight three-fold (λ_P1 = 0.03,
λ_P2 = 0.1) changes nothing: micro-F1 0.152 vs 0.151, M1 0.860 / 0.714 / 0.804 vs 0.857 / 0.712 / 0.802,
every paired difference non-significant — the Phase-1 term is inert at this dose. §5.8's phase arms locate the rest:
the P2C gain is the Phase-2 supervision's (P2-only keeps ≈ 0.9 of it; P1-only loses most of it), but the task cost is
not tied to it — P1-only pays it too (0.131) — so it comes with attention supervision at either phase's events. A same-seed replicate of seed 2 trained on other hardware
gives 0.155 vs 0.150 (paired 60 / 64, p 0.79) and P2C 0.802 vs 0.804: the one-seed noise floors at this
size are ≈ 0.005 on micro-F1, ≈ 0.003 on M1 P2C and ≈ 0.02 on LAS.

**The cross-family row, one more cell.** To test whether SmolLM3's failure came from the interaction
term's cross-tokenizer offset (its Phase-2 interaction loss sits at ≈ 1.5 throughout training where
Qwen's falls 0.88 → 0.65), the arm was re-run with the attention term only, same two epochs, same λ:
micro-F1 **0.036**, valid 0.30, cap 0.70, 1.7 codes per note — no better than the both-terms seed-0 run (0.060;
paired 25 / 32, p 0.43) and its M1 identical to the third decimal (0.844 / 0.535 / 0.736 vs 0.845 / 0.538 /
0.741), LAS 0.082 vs 0.081, all below vanilla (seeds 0 / 1: 0.880 / 0.592 / 0.789 and 0.879 / 0.591 / 0.786; LAS 0.237 / 0.214). The offset is not the
cause; the attention term alone reproduces the failure while training well by its own measure (its
Phase-2 attention loss 0.99 → 0.24). The cross-family row is therefore a negative in both forms.

**The write term, at tier-1 size, is not re-run**: it was measured harmful in both forms at pilot size
(§5.6) and reported there. The mechanism-recovery reads on these checkpoints' own heads are §5.4 and §5.5.

### 5.8 Ablations: which part of the objective carries the mechanism, and where it lands (DT-001 §7)

§5.4 left three findings, each with a caveat its controls could not close: the teacher's decision positions are
necessary (one control seed per student); where the base lacks the mechanism, random heads at the true positions
install only a fraction of what Mech installs (was that the heads' ranking, or their number?); and Mech's seeds agree
where vanilla's do not (a property of the heads Mech supervises, or of supervising positions at all?). The ablations
were built to close those caveats and were **pre-registered on 2026-09-23 at 04:15, before any result**
(`PLAN/DT-001-MISTILL.md` §7.1, unchanged since); tier A′ (SmolLM3-3B) was added by the user at 15:50 the same day.
Every arm is one flag away from Mech (§2), trained at tier-1 size — 493 notes, 2 epochs, λ = 0.1 unless the arm varies
it, seed 0 unless stated — and read on §5.4 / §5.5's instruments on the same 150 test notes: M4 knock-in at the arm's
**own** ranked heads (HD-S on the trained checkpoint, 100 val traces), M2 and the prefix share at P2C, and the task.
The reading rule was fixed in advance: an arm whose P2C effect is inside the Mech seed band (0.004 on Qwen3-4B) and
whose task effect is inside the tier-1 noise band is reported as "no effect"; every P2C comparison is paired per note
against **each** Mech seed. The seed band itself (0.870–0.874 in medians on Qwen3-4B) is narrower than the
instrument's own spread — the same checkpoint measured twice differs by 0.006 in median (below) — so the rule is
applied through the paired tests, uniformly and as an operational reading rather than a pre-registered one: a
difference is read as an effect only when it holds against all three Mech seeds. Every number below is printed by `STUDENT=<student> bash scripts/read_ablations.sh` (§7).

| tier | arm (flag) | question | pre-registered expectation | outcome |
|---|---|---|---|---|
| A — positions, not heads | RandBoth (`--heads random --positions random`) | is RandPos's collapse the positions, or the combination? | ≈ RandPos, below the base | **= Mech** ✗ |
| A | bottom-40 (`--heads bottom`) | the worst-ranked heads at the right events | ≈ Mech / RandHeads; if it falls, head identity has a floor | **below the base** — the floor branch |
| A | P1-only / P2-only (λ_P2 = 0 / λ_P1 = 0) | which events carry the P2C gain | P2-only keeps the gain and most of the cost; P1-only neither | P2-only ✓; P1-only loses the gain ✓ but keeps the cost ✗ |
| B — the trade-off | λ 0.03 / 0.03 | does a lighter dose cost less task and keep the gain? | the gain shrinks with the cost — or not | **not**: neither moves |
| B | attention-only / interaction-only (`--terms attn` / `inter`, both phases) | which term carries the gain, which the cost | attention carries both; interaction adds the P2C margin | attention carries the cost; interaction alone keeps ≈ 4/5 of the gain at no measurable cost ✗ |
| C — reproducibility | RandHeads seed 1 | is the seed-stability the positions' or Mech's heads'? | within 0.01 of RandHeads seed 0 | **fails** (−0.033 at P2C, −0.089 at P2) |
| D — sensitivity | k = 8, k = 100 | pool size | within seed noise of Mech | ✓ at P2C |
| A′ — heads where the mechanism must be installed (SmolLM3-3B) | bottom-40 (two seeds); k = 8 | which heads, and how many, on the student where head identity is live | bottom-40 ≤ RandHeads (0.585); k = 8 near Mech if the top of the ranking carries it, between RandHeads and Mech if the pool size does | bottom-40 **at or above Mech** ✗; k = 8 **between** ✓ |

**Qwen3-4B** — M4 ki@40 median over notes (random floor); per-note paired median Δ against each Mech seed (sign-test p); M2 P2C lift (random); prefix share at P2C; task micro-F1 (Δ against Mech's seed-averaged notes [95% CI]).

| arm (tier) | supervises | **P2C** (rand) | vs Mech s0 / s1 / s2 (p) | vs base (higher / lower) | P2 | M2 P2C lift (rand) | prefix share | micro-F1 (Δ vs Mech) |
|---|---|---|---|---|---|---|---|---|
| **RandBoth** (A) | random heads, random positions | **0.863** (0.035) | −0.005 / −0.007 / −0.006 (p 0.16 / 0.37 / 0.22) | +0.071 (119 / 31) | 0.738 | 2.69 (1.24) | 0.139 | 0.138 (−0.010 [−0.028, +0.007]) |
| **bottom-40** (A) | the base's 40 most negatively attributed heads, teacher events | **0.717** (0.049) | −0.173 / −0.175 / −0.180 (p 2 × 10⁻²⁴ / 3 × 10⁻²⁶ / 2 × 10⁻²⁴) | −0.088 (37 / 113) | 0.851 | 3.68 (0.80) | 0.146 | 0.114 (−0.036 [−0.054, −0.020]) |
| **P1-only** (A) | Phase-1 events only (λ_P2 = 0) | **0.802** (0.033) | −0.057 / −0.055 / −0.062 (p 7 × 10⁻⁸ / 10⁻¹⁰ / 3 × 10⁻⁹) | +0.028 (89 / 61) | 0.794 | 3.40 (1.59) | 0.189 | 0.131 (−0.022 [−0.040, −0.001]) |
| **P2-only** (A) | Phase-2 events only (λ_P1 = 0) | **0.864** (0.026) | −0.006 / −0.006 / −0.008 (p 8 × 10⁻⁴ / 0.02 / 2 × 10⁻⁴) | +0.073 (121 / 29) | 0.732 | 3.53 (1.42) | 0.283 | 0.154 (+0.004 [−0.011, +0.020]) |
| **λ 0.03 / 0.03** (B) | Mech at a third of the dose (λ 0.03 / 0.03) | **0.880** (0.026) | +0.009 / +0.009 / +0.004 (p 0.22 / 0.03 / 0.81) | +0.091 (130 / 20) | 0.748 | 3.75 (1.43) | 0.233 | 0.150 (−0.002 [−0.021, +0.017]) |
| **attention-only** (B) | attention term only, both phases | **0.861** (0.039) | −0.008 / −0.009 / −0.012 (p 0.29 / 0.09 / 0.02) | +0.078 (117 / 33) | 0.766 | 3.67 (1.71) | 0.219 | 0.130 (−0.019 [−0.038, −0.002]) |
| **interaction-only** (B) | interaction term only, both phases | **0.866** (0.023) | −0.010 / −0.010 / −0.015 (p 10⁻⁵ / 8 × 10⁻⁴ / 5 × 10⁻⁵) | +0.064 (119 / 31) | 0.712 | 3.24 (1.18) | 0.285 | 0.157 (+0.010 [−0.008, +0.027]) |
| **RandHeads seed 1** (C) | random heads, teacher events (second seed) | **0.838** (0.040) | −0.031 / −0.027 / −0.028 (p 0.001 / 10⁻⁵ / 10⁻⁶) | +0.051 (110 / 40) | 0.791 | 4.10 (1.82) | 0.244 | 0.117; both seeds 0.125 ± 0.011 (−0.023 [−0.037, −0.010]) |
| **k = 8** (D) | the base's top-8 (k = 8) | **0.881** (0.029) | +0.007 / +0.008 / +0.007 (p 0.12 / 0.01 / 0.29) | +0.086 (124 / 26) | 0.753 | 3.35 (1.65) | 0.248 | 0.153 (+0.005 [−0.013, +0.023]) |
| **k = 100** (D) | the base's top-100 (k = 100) | **0.875** (0.030) | +0.006 / +0.006 / +0.001 (p 0.37 / 0.09 / 0.81) | +0.083 (121 / 29) | 0.861 | 3.31 (1.76) | 0.268 | 0.141 (−0.008 [−0.025, +0.009]) |

**SmolLM3-3B** — M4 ki@40 median over notes (random floor); per-note paired median Δ against each Mech seed (sign-test p); M2 P2C lift (random); prefix share at P2C; task micro-F1 (Δ against Mech's seed-averaged notes [95% CI]).

| arm (tier) | supervises | **P2C** (rand) | vs Mech s0 / s1 (p) | vs base (higher / lower) | P2 | M2 P2C lift (rand) | prefix share | micro-F1 (Δ vs Mech) |
|---|---|---|---|---|---|---|---|---|
| **bottom-40** (A′) | the base's 40 most negatively attributed heads, teacher events | **0.841** (0.098) | +0.034 / +0.070 (p 0.04 / 0.002) | +0.409 (141 / 9) | 0.857 | 2.45 (1.93) | 0.279 | 0.048 ± 0.005 over both seeds (−0.004 [−0.018, +0.009]) |
| **bottom-40 seed 1** (A′) | the same, seed 1 | **0.835** (0.096) | +0.010 / +0.026 (p 0.81 / 0.29) | +0.407 (137 / 13) | 0.862 | 2.46 (1.70) | 0.277 | (with seed 0) |
| **k = 8** (A′) | the base's top-8 (k = 8) | **0.671** (0.115) | −0.085 / −0.089 (p 3 × 10⁻¹² / 10⁻¹⁰) | +0.298 (130 / 20) | 0.860 | 3.11 (1.29) | 0.388 | 0.047 (−0.004 [−0.020, +0.012]) |

Reference rows (base, vanilla, Mech, RandHeads seed 0, RandPos) are §5.4's; P1 recovery is at ceiling in every arm
(0.938–0.967 on Qwen3-4B, 0.997–1.006 on SmolLM3-3B), as there.

**Tier A — the positions, and whose heads.** Both head-side expectations failed, and together they sharpen §5.4's
reading rather than overturn it. *RandBoth = Mech:* random heads at random positions restore 0.863 — no paired
difference from any Mech seed (−0.005 to −0.007, p ≥ 0.16) or from RandHeads (p 0.46), and +0.221 above RandPos (140 of
150 notes). So RandPos's collapse (0.631) is not "wrong positions" as such but **the student's own top-ranked heads
pointed at the wrong positions**; random heads at random positions are inert. *Bottom-40 falls below the untrained
base:* the base's 40 most negatively attributed heads, supervised at the teacher's events, restore 0.717 — below the
base on 113 of 150 notes and below every Mech seed on 134–136 — so head identity has a floor even on the student where
random heads are interchangeable. *Phases:* the P2C gain is Phase 2's — P2-only restores 0.864, P1-only 0.802 (P2-only
− P1-only +0.046, higher on 109 of 150) — but the task cost is not tied to it: P1-only pays it too (micro-F1 0.131
against Mech's 0.149 and vanilla's 0.187), so the cost comes with attention supervision at either phase's events.
P2-only sits 0.006–0.008 below Mech per note (p ≤ 0.02) — outside Mech's seed band, so "keeps the gain" means about
nine-tenths of it (P2-only − base +0.073 against Mech's +0.075 to +0.083).

**Tier B — the trade-off.** *Dose:* at a third of the weight neither the gain (0.880; +0.004 to +0.009 against Mech)
nor the cost (0.150 against 0.149) moves — λ = 0.1 sits on a plateau, and "a lighter dose buys the task back" is not
available in this range. *Terms* (`--terms` is global, so each arm drops the other term at both phases): attention-only
restores 0.861 and interaction-only 0.866, no different from each other per note (p 0.37). Attention-only keeps Mech's
gain over the base (+0.078; below Mech only against seed 2, −0.012, p 0.02) and carries the task cost (0.130, Δ −0.019
[−0.038, −0.002]); interaction-only sits below every Mech seed per note (−0.010 to −0.015, p ≤ 10⁻³), keeping about
four-fifths of the gain (+0.064 over the base) at no measurable task cost (0.157, Δ +0.010 [−0.008, +0.027]).

**Tier C — reproducibility.** The pre-registered test fails: RandHeads' two seeds differ at P2C (seed 1 − seed 0
−0.033, lower on 111 of 150, p 3 × 10⁻⁹), at P2 (−0.089, lower on 147 of 150) and on the task (0.133 / 0.117), where
Mech's three seeds are identical per note (seed 1 − seed 0 +0.000, 75 / 75). The seed-stability of §5.4 belongs to
Mech's heads — the student's own ranked pool — not to position supervision as such.

**Tier D — pool size (Qwen3-4B).** Eight, forty or a hundred supervised heads give the same P2C (0.881 / 0.873 /
0.875; k = 8 − Mech +0.007 to +0.008, k = 100 − Mech +0.001 to +0.006, p ≥ 0.01). Only the widest pool lifts P2 (0.861,
above every Mech seed on 150 of 150 notes), as RandHeads (0.880) and bottom-40 (0.851) do; Mech's own P2 (0.736) sits
below the base's 0.815. The τ and window cells were not run (time).

**Tier A′ — which heads, and how many, where the mechanism must be installed.** On the student whose base lacks the
mechanism, both matter. The base's 40 most negatively attributed heads install at least as much as its top-40 — 0.841 and
0.835 on two seeds: seed 0 above both Mech seeds per note (+0.034 / +0.070, p 0.04 / 0.002), seed 1 level with them
(+0.010 / +0.026, p 0.81 / 0.29), both far above RandHeads (+0.278 / +0.262); its top-40 next (Mech 0.789 / 0.774); its
top-8 less (0.671: −0.085 / −0.089 against Mech, lower on 117 / 114 of 150; +0.114 over RandHeads; −0.127 / −0.111
against bottom-40's seeds); random heads least (0.585). P2 does not separate the structured pools (bottom-40 0.857 / 0.862, k = 8 0.860, Mech
0.866 / 0.868; k = 8 − bottom-40 +0.008, p 0.57). Bottom-40's two seeds agree at P2 (+0.002, p 0.57), on the read side and
in their carriers, but differ at P2C (seed 1 − seed 0 −0.023, lower on 93 of 150, p 0.004), where Mech's do not (p 0.93)
— the same pattern as tier C's RandHeads seeds on Qwen3-4B. On Qwen3-4B, where the base already restores 93% of the teacher, the same choices
come out differently (tiers A and D): the pool size does not matter, random heads equal the top ones, and the most
negatively attributed heads damage the circuit. Against the pre-registration, bottom-40 was expected at or below
RandHeads; on two seeds it is level with or above Mech — the highest cells on this student; k = 8 lands between
RandHeads and Mech — the "pool size matters" branch.

**What "bottom-40" is.** `--heads bottom` gives the pool's weights to the 40 heads the base's contrast ranking puts
last. The attribution is signed, so these are not inert heads but the most *negatively* attributed ones — heads whose
contribution works against the decision: at P2C on SmolLM3-3B their importances run −0.035 to −0.334 (sum −3.66)
against +0.048 to +0.319 (sum +4.49) for the top-40, the median head at zero; on Qwen3-4B −2.66 against +3.71. The
pre-registration called them "the worst-ranked heads"; the results are read with what they are.

**Where the installed mechanism lives.** In every arm, on both students, the causal carriers after training are the
base's own top-ranked heads, whichever heads were supervised. Bottom-40's own top-40 holds none of its 40 supervised
heads at P1 or P2 and one at P2C on SmolLM3-3B seed 0 (none at any phase on seed 1 or on Qwen3-4B), and shares 38 / 28 / 30 heads with the
base's top-40 at P1 / P2 / P2C — as many as Mech seed 0's (37 / 30 / 32), whose supervised heads *are* the base's
top-40 (Qwen3-4B: 35 / 29 / 32 against Mech's 36 / 32 / 31). Its own top-8 at P2C on SmolLM3-3B are the base's ranks
0–4, 6, 9 and 18 — the same eight on both seeds. SmolLM3-3B k = 8's own top-40 holds all 8 of its supervised heads — they are the base's top-8 — and 38 / 31 /
33 of the base's top-40. Every one of the 29 arms read this way (10 SmolLM3-3B, 19 Qwen3-4B, controls and vanilla at both
precisions included; the four bf16 vanilla arms share 30–38) shares 27–38 of its own top-40 with the base's at every phase. How strongly the installed mechanism
concentrates in those heads follows the amount installed, on both students: knock-in at the arm's own top-8 restores a
mean 0.342 / 0.334 for SmolLM3 bottom-40's two seeds (recovery 0.841 / 0.835) against Mech's 0.232 / 0.228 and k = 8's
0.170, and 0.165 for Qwen
bottom-40 (recovery 0.717) against Mech's 0.605 (lower on all 150 notes). The supervised heads are therefore an
injection point, not the carriers (`PLAN` §6.5, finding (2)).

**The read side across the ablations.** Across §5.4's arms, M2 at P2C agreed with M4 on Qwen3-4B and the prefix share
followed recovery on both students (§5.5); the ablations break both. On Qwen3-4B, RandBoth restores 0.863 with an M2
lift of 2.69 (the base 2.56, Mech 3.57–3.67) and a prefix share of 0.139, below the base's 0.185, and bottom-40 restores
0.717 with Mech's lift (3.68). On SmolLM3-3B, M2 runs opposite to recovery across the three structured pools (k = 8
3.11, Mech 2.65, bottom-40 2.45 at 0.671 / 0.789 / 0.841), and the prefix share puts bottom-40 (0.279) at RandHeads'
level (0.284), below k = 8 (0.388) and Mech (0.439). M4 at P2C is the readout the ablations' conclusions rest on. M3
stays flat on Qwen3-4B (0.040–0.082 across all twenty arms) and falls with distillation on SmolLM3-3B (bottom-40 0.042,
k = 8 0.037, Mech 0.025, vanilla 0.058 / 0.061).

**The instrument's floor.** SmolLM3 k = 8's own-heads cell was computed twice from the same checkpoint — on AICR's RTX
PRO 6000 (the cell of record) and on the rented H200 that raced it (kept as `_race_h200pod.*` on both clusters). HD-S's
top-40 is identical at every phase, the top-8 in the same order, and M4 differs per note by +0.002 / +0.000 / +0.001 at
P2C / P2 / P1 (p 0.57 / 0.93 / 0.16). Every per-note difference this section reads as an effect is at least 0.006
(P2-only against Mech), three times that floor.

**How it ran, and what the numbers do not control for.** The Qwen3-4B arms trained on two rented 4× H100 SXM5 nodes,
one arm per GPU (≈ 10–12 h each with four arms sharing a node; the step is largely CPU-bound), except k = 8 (a GH200)
and k = 100 (an AICR B200); their own-heads chains ran on the same GPUs or on AICR; SmolLM3's A′ cells trained on
rented RTX PRO 6000 / H200 pods. Evaluations ran on AICR `rtx-devel` except P1-only, P2-only and attention-only (a
rented evaluation pod) and SmolLM3 k = 8 (its H200, with a different vLLM wheel); generation is stochastic in any case,
and the M4 instrument's cross-hardware floor is measured above. **P1-only and P2-only are λ-zero arms** (λ_P2 = 0 /
λ_P1 = 0): the literal `--phases p1|p2` path took two to three times the memory of the two-phase objective (162 GiB by
step 15), and a zero weight contributes exactly zero gradient; the literal P2-only run meant as a cross-check was
stopped at step 45, so the equivalence rests on that argument, not on a run. **The term arms act on both phases**
(`--terms` is global); per-phase term arms, τ × 0.5 / × 2, the no-window and symmetric-window cells, SmolLM3 P1-only /
P2-only and a SmolLM3 attention-only λ = 0.03 cell were planned and not run. One seed per cell except Qwen3-4B
RandHeads and SmolLM3 bottom-40 (seeds 0 and 1). **Every cell here, like Mech, trained bf16 master weights** — so every
comparison in this section is precision-matched; only the comparisons against DT-000's vanilla and feature-KD rows
(fp32) are not, and §5.9 controls them. Three faults are disclosed rather than
diagnosed: the HD passes' host memory grew to ≈ 100 GB on a B200 against 5–11 GB on `rtx-devel` (resumed per note with
nothing lost); the single-phase path's memory growth; and Qwen bottom-40's first evaluation skipped LAS and M1 while
exiting cleanly (resubmitted; `dt_eval.sbatch` now runs a node-local copy of its body). Where each cell ran, the job
IDs and the costs: `PLAN/DT-001-MISTILL.md` §7.5 and §8; LOGBOOK 2026-09-23 04:15 → 2026-09-24.

### 5.9 Precision control: vanilla at Mech's master-weight precision (DT-001 §7.6)

**Why.** Every Mech-family arm in §5.3–§5.8 trained with `--bf16-params`: the model's weights held in bf16 with no
fp32 master copy and updated by plain AdamW at lr 1e-5. Of the DT-000 baselines in the main table, vanilla, feature-KD
and DistiLLM-2 trained fp32 master weights under bf16 autocast; OPD and GOLD (TRL, the model loaded in bf16) trained
bf16 weights with no fp32 master copy, as Mech did. With plain AdamW an update smaller than about half of bf16's
spacing at the weight's magnitude rounds away (bf16 keeps 8 significant bits, so at |w| = 0.02 the spacing is
2⁻¹³ ≈ 1.2 × 10⁻⁴ and updates below ≈ 6 × 10⁻⁵ are lost), so a bf16 run can learn less from the same data. A
natural pair measures it: DT-000's vanilla pilot (fp32) and DT-001's vanilla-100 seed 0 (bf16) share their 100 notes,
recipe, seed and 25 steps, and their training CE falls 0.536 → 0.419 and 0.532 → 0.478. The confound touches every
Mech-vs-vanilla comparison at tier-1 size — the task cost (§5.3), finding (3)'s vanilla side (§5.4), the 500-note
point of the learning curve (§5.7), and SmolLM3-3B's Mech-vs-vanilla (its vanilla configs lack `--thinking`, but the
flag is nominal: the template's default renders the identical thinking-mode prompt, so precision is the one real
difference) — and
none of the comparisons inside the Mech family (§5.4's controls, §5.8) or against the untrained base. It was found on
2026-09-24 by diffing the dumped configs of compared arms (the documents had mentioned the precision only in passing).

**Design.** The DT-000 vanilla recipe (all 493 notes, 2 epochs, lr 1e-5, global batch 8, thinking) with
`--bf16-params`: `Qwen3-4B__vanilla_bf16__s{0,1,2}` (top-k KL, YaRN 2.0) and `SmolLM3-3B__vanilla_bf16__s0` (ULD, YaRN
1.0, thinking, as Mech's SmolLM3 runs). The dumped configs differ from Mech's in the arm and the mechanism flags only.
Each control is evaluated on the 150 test notes and read on its own heads with §5.4–§5.5's instruments. Qwen seeds 0
and 1 ran on AICR; Qwen seed 2 and SmolLM3 seed 0 on two rented RTX PRO 6000 pods (evaluation and own-heads chain on
the pod, results pulled back and verified). **The reading was fixed before the result** (`PLAN` §7.6): bf16 vanilla at
Mech's task level (≈ 0.149 on Qwen3-4B) means the tier-1 task cost is the precision's; at fp32 vanilla's (≈ 0.187), the
objective's; between, both — read per note against the three-seed bands on each side.
**fp32 MISTILL** (kept under the branch the task answer selected): `Qwen3-4B__mech_fp32__s0`, Mech seed 0's recipe
without `--bf16-params`, the student split over the two H100s of a rented box (`--student-devices 2`; ≈ 97 GiB on one
GPU otherwise); task only. Its evaluation lands ≈ 04:00 UTC 2026-09-25 (pending).

**Training loss** (`metrics.jsonl`; CE on the trace tokens at steps 5 / 20 / 60 / 120). bf16 vanilla's loss tracks
Mech's step for step; fp32 vanilla's falls below both from step ≈ 20:

| student | run | parameters | step 5 | 20 | 60 | 120 |
|---|---|---|---|---|---|---|
| Qwen3-4B | vanilla s0 / s1 / s2 | fp32 | 0.553 / 0.543 / 0.548 | 0.461 / 0.469 / 0.466 | 0.439 / 0.431 / 0.430 | 0.376 / 0.384 / 0.387 |
| Qwen3-4B | vanilla s0 / s1 / s2 | bf16 | 0.560 / 0.550 / 0.554 | 0.477 / 0.487 / 0.483 | 0.469 / 0.463 / 0.460 | 0.446 / 0.454 / 0.456 |
| Qwen3-4B | Mech s0 | bf16 | 0.560 | 0.484 | 0.475 | 0.453 |
| SmolLM3-3B | vanilla s0 / s1 | fp32 | 0.660 / 0.645 | 0.541 / 0.555 | 0.506 / 0.501 | 0.424 / 0.431 |
| SmolLM3-3B | vanilla s0 | bf16 | 0.667 | 0.561 | 0.545 | 0.517 |
| SmolLM3-3B | Mech s0 | bf16 | 0.668 | 0.565 | 0.548 | 0.516 |

**Task** (150 test notes; mean ± sd over seeds; Δ micro-F1 paired per note against the seed-averaged notes of the
reference arm, 95% bootstrap CI):

| student | arm | seeds | micro-F1 | LAS | valid | M1 P2C | Δ vs Mech | Δ vs fp32 vanilla |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | vanilla (fp32) | 3 | 0.187 ± 0.007 | 0.267 ± 0.004 | 0.824 | 0.791 | +0.034 [+0.018, +0.050] | — |
| Qwen3-4B | **vanilla (bf16)** | 3 | **0.143 ± 0.007** | 0.183 ± 0.008 | 0.898 | 0.773 | **−0.007 [−0.019, +0.005]**, p 0.27 | **−0.041 [−0.056, −0.026]** |
| Qwen3-4B | Mech (bf16) | 3 | 0.149 ± 0.002 | 0.192 ± 0.008 | 0.893 | 0.803 | — | −0.034 [−0.050, −0.018] |
| SmolLM3-3B | vanilla (fp32) | 2 | 0.130 ± 0.025 | 0.226 ± 0.016 | 0.547 | 0.787 | +0.071 [+0.053, +0.089] | — |
| SmolLM3-3B | **vanilla (bf16)** | 1 | **0.055** | 0.081 | 0.380 | 0.756 | **+0.002 [−0.016, +0.019]**, p 0.94 | **−0.069 [−0.092, −0.047]** |
| SmolLM3-3B | Mech (bf16) | 2 | 0.051 ± 0.013 | 0.080 | 0.297 | 0.741 | — | −0.071 [−0.089, −0.053] |

**Reading, against the rule fixed before the result: the tier-1 task cost is the precision's, not the objective's —
on both students, with bf16 weights** (fp32 MISTILL, below, qualifies it: with fp32 master weights the objective does cost task accuracy). Vanilla trained at Mech's precision lands at Mech's task level, not at fp32 vanilla's; Qwen3-4B's
three bf16 seeds (0.136 / 0.148 / 0.147) all sit far below fp32 vanilla's 0.187 ± 0.007 and around Mech's
0.149 ± 0.002. Paired per note and pooled over the three Qwen3-4B seed pairs (`scripts/pilot_compare.py pooled`, 450
note-pairs), Mech − bf16 vanilla: task 205 higher / 184 lower (61 ties, p 0.31); M1 P2C 348 / 29 (p < 10⁻⁴, mean
+0.035) — the supervised readout's lead holds, and is larger, at matched precision; M1 P1 65 / 131 (mean −0.006); M1
P2 not significant. SmolLM3-3B, one seed pair: task 32 / 26 (p 0.51); M1 P2C 36 / 82 (mean −0.013) — as against fp32
vanilla, SmolLM3's gain is on its own heads (M4), not in M1. What the bf16 training costs against fp32 master weights
is ≈ 0.04 micro-F1 on Qwen3-4B and ≈ 0.07 on SmolLM3-3B, the same for vanilla and Mech; fp32 MISTILL says how much of it
an fp32-trained Mech recovers.

**Mechanism on each arm's own heads** (M4 ki@40 medians; paired per note; seed-matched and pooled over the seed
pairs). *SmolLM3-3B (read 2026-09-24 23:10):* bf16 vanilla restores **0.476** of the contrastive decision on its own
top-40 (random 0.098; P2 0.867, P1 0.985) — below fp32 vanilla's 0.541 / 0.523, far below Mech's 0.789 / 0.774.
Mech − bf16 vanilla on the seed-0 pair: **P2C +0.317, higher on 130 of 150 notes (p 6 × 10⁻²¹)**, against +0.248 over
fp32 vanilla; P2 +0.009 (86 / 64, p 0.09); P1 +0.017 (115 / 35, p 4 × 10⁻¹¹). M2's P2C lift is lower for Mech
(−0.656, 5 / 145), as it is against fp32 vanilla (−1.279): on this student M2 follows the supervised heads, not
recovery (§5.8). So on the student that lacks the mechanism, **the installation is larger at matched precision, not
smaller.** *Qwen3-4B (read 2026-09-25 03:40):* bf16 vanilla restores 0.834 / 0.835 / 0.847 at P2C on its own top-40
(random ≈ 0.037), 0.751 / 0.758 / 0.764 at P2 and 0.952 / 0.951 / 0.952 at P1. Mech − bf16 vanilla, seed-matched and
pooled over the three pairs (450 note-pairs): **P2C +0.032, higher on 304, lower on 146 (p 8 × 10⁻¹⁴)** — three times
the +0.011 against fp32 vanilla, and the same size as the M1 P2C lead at matched precision (+0.035); **P2 −0.019,
lower on 321 (p 6 × 10⁻²⁰)**, where against fp32 vanilla it was +0.011 — the matched gain is at the contrastive
decisions, not at every decision the loss supervises; P1 +0.006 (286 / 164); M2 P2C lift +0.268 (340 / 110). The
bf16 vanilla seeds spread 0.013 at P2C (fp32 vanilla 0.052, Mech 0.004), and two of their three pairs still separate
per note (p 10⁻⁴ and 0.04) where none of Mech's do: bf16 training narrows the spread by itself, and Mech narrows it
further (finding (3), §6).

**fp32 MISTILL (three seeds: seed 0 on a Lambda 2 × H100 box, evaluated 2026-09-25 03:24; seeds 1–2 on one Runpod
B200 each, evaluated 11:15 / 12:06).** Mech's recipe with fp32 master weights (`--bf16-params` off). Task 0.161 / 0.165 /
0.169 micro-F1, mean 0.165 ± 0.004 (macro 0.059, valid 0.824, PSP@15 0.115), LAS 0.228 ± 0.014, M1 P1 / P2 / P2C 0.882 /
0.718 / 0.779. Per note, seed-averaged: **against fp32 vanilla −0.024 [−0.039, −0.009], p 0.001** (LAS −0.039 [−0.058,
−0.021]); against Mech's bf16 seeds +0.010 [−0.005, +0.025], p 0.16 (LAS +0.036 [+0.017, +0.053]); against bf16 vanilla
+0.017 [+0.004, +0.030]. Training CE at step 120 0.385 / 0.394 / 0.396, level with fp32 vanilla's 0.376–0.387. So fp32
lifts vanilla by 0.041 but Mech by only 0.010 on the task (its LAS does rise), and the M1 P2C lead Mech holds with bf16
weights is gone (0.779 against 0.791). **The task cost depends on the precision: none with bf16 weights, ≈ 0.02
micro-F1 with fp32 master weights** (λ was selected in bf16, §5.6, and not re-selected); seeds 1–2 left seed 0's reading
unchanged (−0.026 → −0.024). The paper states the task result by precision.

**What changes.** §5.3's Mech-vs-vanilla task delta (Mech 0.034 below fp32 vanilla on Qwen3-4B, 0.071 below on
SmolLM3-3B) is the precision's: bf16 vanilla − Mech is −0.007 [−0.019, +0.005] and +0.002 [−0.016, +0.019], both
intervals across zero. §5.7's 500-note gap is the one point that mixed precisions; at matched precision the arms tie at every
size. §6 claim 6's task half is revised accordingly, and claim 8 lists the bf16 training as a cost both arms share.
§5.4's Mech − vanilla margins and seed spreads await the own-heads cells.

## 6. What the paper should say

DT-000 and DT-001 are complete — the selection stage, the learning curve, the tier-1 rows, the mechanism-recovery
reads on every arm's own heads (§5.4–§5.5) and the ablations (§5.8) — so these are claims the measured grid supports,
with the caveats they have to be stated alongside. The precision control (§5.9) answers claim 6's task half: with bf16
weights Mech costs nothing on the task; with fp32 master weights (seed 0) it trails vanilla by ≈ 0.03 micro-F1.

1. **The targets are measured where they are used.** The mechanism characterised on the full
   inventory is the mechanism on the retrieved shortlist (§5.1), so distilling against HD-002's
   head sets is not an extrapolation. Retriever recall (0.903 / 0.939) is the ceiling every arm
   shares and is disclosed as such.
2. **Plain CoT-KD is a strong baseline, and the generic feature-KD control is worse.**
   Vanilla recovers ≈ 0.68 of the base→teacher gap on Qwen3-4B (0.104 → 0.187 ± 0.007) and turns
   a cross-family student that could not finish a trace into a working one (0.003 → 0.148 / 0.113 on two seeds).
   Feature-KD — attention + hidden-state matching at every trace position, the review's
   "generic attention KD at matched budget" — lands *below* vanilla on both students
   (−0.035 [−0.049, −0.021] and −0.060 [−0.080, −0.038] against SmolLM3's two vanilla seeds). Attention-matching machinery is not
   where a gain comes from; **whether *which heads* and *which positions* matter is precisely
   the DT-001 question**, and DT-000 has deliberately not answered it.
3. **What the metric set catches that a single tier would miss.** GOLD produces fluent,
   valid-looking output (valid 0.61) that scores exactly 0.000 because it emits ICD *categories*
   rather than billable codes — a failure invisible to every loss curve in the run (§5.3, §0.3a of
   the plan). OPD posts the table's best BLEU-4 (0.200) while scoring significantly *below* fp32
   vanilla on LAS (−0.038, p 0.006), but OPD trains bf16 weights, and against bf16 vanilla it is
   higher on both (BLEU-4 +0.031, LAS +0.046): that dissociation holds against the fp32 reference
   only, and the paper does not rest on it.
4. **The mechanism metrics locate *where* arms differ, and it is not where the task metrics say.** Phase-1 causal
   recovery is saturated in every arm including the undistilled students (§5.4), so chapter selection is not
   what distillation installs — the direct answer to "a modern reasoning student already does this". Phase-2
   contrastive refinement is where arms separate. On the cross-family student, whose base is *causally missing*
   the near-miss mechanism (P2C recovery 0.416 against a 0.107 floor), every distillation installs some of it
   and the feature-matching methods install more than CoT-KD (feature-KD 0.628, Mech 0.789 vs vanilla 0.541)
   while scoring far below it on the task: causal mechanism recovery and task quality come apart. On the
   primary student the arms tie or separate by hundredths at P2C, and only seed-matched pooling resolves them.
5. **Three mechanism metrics that do *not* discriminate, reported as such.** The near-miss loop-back (M3) is
   present before distillation and barely moves — one Qwen3-4B head, L24H21, tops it in 17 of 23 arms — and on the
   cross-family student it *falls* while the task score rises fifty-fold. The locus (M5): every student decides
   the chapter 7–8 tokens before the letter, as the teacher does at 9. And M4 at Phase 1 is at ceiling. Across
   §5.8's ablations neither M2 nor the prefix share follows recovery, so M4 at P2C is the readout the claims rest on.
   Stated because a metric set is only evidence if its failures are reported alongside its successes.
6. **Mechanistic distillation, as measured: it installs the supervised mechanism, at no task cost with bf16 weights and a
   small one with fp32 master weights (§5.3, §5.4, §5.7, §5.9).** With the pre-registered write term removed after it was measured harmful in both of its forms
   (§5.6), the Mech objective — the teacher's attention pattern and its region-mass × margin-contribution
   interaction at the HD-002 heads and events, λ = 0.1 — gives the student the highest contrastive (near-miss)
   recovery of any main-table arm on Qwen3-4B, measured *causally on the student's own ranked heads*: seed-matched
   and pooled over three seed pairs, +0.011 at P2C (250 / 200 of 450 note-pairs, p 0.02) and +0.011 at P1 and P2,
   the same size and direction as tier 1's M1 P2C +0.012 on the supervised heads — so the gain is a property of the
   student's circuit, not of the scoring set, which answers the circularity objection. Its own P2C heads read the
   code's prefix at the teacher's share (0.26) and its three seeds agree within 0.004 where vanilla's spread by
   0.05–0.10 (on SmolLM3 two seeds per arm: Mech's agree to 0.002 against vanilla's 0.022 — neither pair separating per
   note at P2C, vanilla's separating at P2 and, on 139 of 150 notes, on the read side). Against the fp32 baselines it scores lower on every readout the loss does not supervise — task micro-F1 0.149 ± 0.002
   against vanilla's 0.187 ± 0.007 (Δ −0.034 [−0.050, −0.018]), LAS −0.075, P1 / P2 margin recovery below feature-KD —
   but that gap is the bf16 training's, not the objective's: vanilla trained at Mech's precision scores 0.143 ± 0.007
   (per note −0.007 [−0.019, +0.005] against Mech) with LAS 0.183 against Mech's 0.192 (§5.9), and the learning curve's
   500-note divergence is the one point that mixes precisions (§5.7). On the cross-family student the task row is level
   with the precision-matched vanilla (0.051 ± 0.013 over two seeds against 0.055; the attention-only form 0.036) and
   0.07 below the fp32 vanilla's 0.130 ± 0.025,
   and the mechanism row is the largest effect in the campaign: +0.238 / +0.225 P2C recovery over vanilla on two
   seeds, each on 129 of 150 notes (+0.248 seed-matched against two fp32 vanilla seeds, 257 of 300 note-pairs; +0.317
   against the precision-matched bf16 vanilla, 130 of 150, §5.9). **The size of
   the mechanism gain tracks what the base student lacks**: Qwen3-4B's base already restores 93% of the
   teacher's P2C decision, SmolLM3-3B's 49%.
7. **What carries the transfer — and what does not (§5.4, §5.8).** The pre-registered claim was that the HD-001/HD-002
   *pair*, heads and positions, is what transfers; the controls and ablations answer it per student. **The positions
   are necessary everywhere, and what the wrong positions destroy is the student's own ranked heads:** its top-ranked
   heads at random positions destroy the near-miss circuit (P2C 0.631 on Qwen3-4B, 0.304 on SmolLM3-3B, below the
   untrained base on both), while random heads at random positions are inert (RandBoth 0.863 = Mech); the P2C gain is
   the Phase-2 supervision's. **Where the mechanism must be installed, it is installed into the student's own top-ranked
   heads, whichever heads are supervised:** on SmolLM3-3B the supervised set decides how much (the base's 40 most
   negatively attributed heads 0.841 / 0.835 on two seeds, its top-40 0.789 / 0.774, its top-8 0.671, random heads
   0.585), yet in every arm on both students the causal carriers after training are the base's natural top heads (the
   bottom-40 arm's own top-40 holds 0–1 of its 40 supervised heads) — the supervised heads are an injection point, not
   the carriers. On Qwen3-4B, whose base already restores 93% of the teacher, random heads and any top-ranked pool size
   (8, 40, 100) reproduce Mech, and only the most negatively attributed heads damage it (0.717, below the base). A third
   of the dose changes nothing; either term alone keeps most of the gain (interaction-only ≈ 4/5 of it at no measurable
   task cost; attention-only carries the cost). The seed-stability of recovery is Mech's heads', not position
   supervision's (RandHeads' two Qwen3-4B seeds differ, P2C −0.033 and P2 −0.089, where Mech's are identical). The base's
   top-40 is the robust target: within noise of the best pool on one student, level with the best on the other.
8. **What the campaign does not establish.** Single seeds everywhere except the decisive Qwen3-4B comparisons
   (vanilla, feature-KD, Mech at 3 seeds each), SmolLM3-3B Mech and vanilla (2 each), and among the controls and
   ablations Qwen3-4B RandHeads and SmolLM3-3B bottom-40 (2 each). Master-weight precision: every Mech-family arm
   trained bf16 parameters without an fp32 master copy (as did OPD and GOLD, through TRL) and DT-000's vanilla,
   feature-KD and DistiLLM-2 fp32 master weights; §5.9 shows the
   task gap between them is the precision's, the own-heads comparisons at matched precision are pending, and fp32
   MISTILL (task only) is pending. The ablations' reading rule is applied
   through per-note paired tests against all three Mech seeds (the pre-registered seed band is narrower than the
   instrument's own run-to-run spread); the single-phase arms are λ-zero arms, whose equivalence to the literal
   single-phase runs rests on the zero-weight argument; the term arms act on both phases; τ, the window variants and
   per-phase terms were not run. The cross-family
   on-policy cell is unresolved under a rollout cap rather than refuted. The λ range for Mech was extended below
   its pre-registered floor after measurement and is labelled as an extension; the write term's removal is a
   post-hoc change to the pre-registered objective, disclosed as such; the knock-in bins were narrowed to the
   two the table reads before the §6 batch, with the random floors re-drawn once for every arm alike. Each of
   these is labelled where it is quoted.

## 7. Reproducing

**Artefact index — which directory produced which row** (both clusters carry all of these — re-audited two-sided,
directory by directory, on 2026-09-24; paths relative to `artifacts/`):

| row / quantity | directory |
|---|---|
| §5.3 every arm's task, fidelity, validity and M1 numbers | `DT-000/eval/<student>__<arm>__s<seed>/` — `metrics.json`, `las.json`, `mechanism.json`, `predictions.jsonl`, `generations/` |
| §5.3 teacher reference (0.227) | `TR-008/` (test traces), scored by the same pipeline |
| §5.4 M4, one dir per arm (150 notes) | `M6-<arm>/` for the 18 arms — `faithfulness2.json`, `KNOCKIN.log`, 150 per-note `patch2.jsonl` / `meta2.json` / `events.jsonl`; DT-000's 20-note cells remain as `M4-<arm>/` |
| §5.4 the head sets each cell was knocked in at | base students `HD-S-Qwen3-4B/`, `HD-S-SmolLM3-3B/`; trained arms `HD-S-<arm>/` for vanilla s0 / s1 / s2, feature-KD s0, Mech s0 / s1 / s2, RandHeads, RandPos (Qwen3-4B) and vanilla s0 / s1, feature-KD s0, Mech s0 / s1, RandHeads, RandPos (SmolLM3-3B) — 100 val traces each |
| §5.4 teacher row | `HD-002/faithfulness2.json` |
| §5.5 M2 / M3 / M5, one dir per arm | the same `M6-<arm>/` dirs — `readside.json`, `READSIDE.log`, `read_panel.json`, 150 per-note `read.npz`; for base, vanilla s0 and Mech s0 (Qwen3-4B) also `locus.json`, `LOCUS.log` and per-note `locus.*` |
| §5.5 teacher row | `HD-002/readside.json` (100 val traces) |
| §5.1 shortlist / retriever | `RT-003/`, and the sets `data/mimic4/tr006k`, `data/mimic4/dtk` |
| trained checkpoints behind every row | `DT-000/runs/<student>__<arm>__s<seed>/final/` (GOLD's is `SmolLM3-3B__opd__s0.podcopy/final`, relayed off the rented pod); Mech rows `DT-001/runs/Qwen3-4B__mech__s{0,1,2}/final/`, `DT-001/runs/SmolLM3-3B__mech__s{0,1}/final/`; SmolLM3 vanilla seed 1 `DT-001/runs/SmolLM3-3B__vanilla__s1/final/` (run under DT-001 so DT-000's directories stay frozen); controls `DT-001/runs/{Qwen3-4B,SmolLM3-3B}__mech_{randheads,randpos}_t1__s0/final/` with evals under `DT-001/eval/` |
| §5.3 Mech rows (task, fidelity, validity, M1) | `DT-001/eval/Qwen3-4B__mech__s{0,1,2}/`, `DT-001/eval/SmolLM3-3B__mech__s{0,1}/`, the second SmolLM3 vanilla seed `DT-001/eval/SmolLM3-3B__vanilla__s1/`; linked with the DT-000 rows under `DT-001/eval_main/` for one `read_dt.py` pass |
| §5.4 the controls' task numbers | `DT-001/eval/{Qwen3-4B,SmolLM3-3B}__mech_{randheads,randpos}_t1__s0/` (not main-table rows; read with `read_dt.py --compact`) |
| §5.7 curve and extra cells | `DT-001/eval/Qwen3-4B__{mech,vanilla}_c100__s0/` (the §5.6 pilot checkpoints on the test split), `DT-001/eval/Qwen3-4B__{mech,vanilla}_250__s0/`, `DT-001/eval/Qwen3-4B__mech_l0.03_0.1__s0/`, `DT-001/eval/Qwen3-4B__mech__s2_gh200/` (same-seed replicate), `DT-001/eval/SmolLM3-3B__mech_attn__s0/` (the cross-family attention-only cell); paired numbers via `scripts/pilot_compare.py paired / pooled` |
| §5.6 selection stage (val) | `DT-001/eval/<arm>/` for every pilot arm, `DT-001/M2val-<arm>/readside.json`, `DT-001/eval/Qwen3-14B__teacher__val/` (the M1 anchor); two pilot runs finished on both clusters as racing copies — the reported ones keep the canonical names (`Qwen3-4B__{vanilla_100,mech_znote}__s0`), the others are kept as `_race_aicr.*` |
| §5.8 ablation cells | runs `DT-001/runs/<arm>/final/` (each run's `config.json` records its one differing flag), evaluations `DT-001/eval/<arm>/`, head sets `HD-S-<arm>/`, knock-in and read side `M6-<arm>/` for `Qwen3-4B__mech_{randboth,bottom,p1only_lam0,p2only_lam0,attnonly,interonly,k8,k100}_t1__s0`, `Qwen3-4B__mech_l0.03_0.03__s0`, `Qwen3-4B__mech_randheads_t1__s1` and `SmolLM3-3B__mech_{bottom_t1__s0,bottom_t1__s1,k8_t1__s0}`; the base students' `HD-S-{Qwen3-4B,SmolLM3-3B}/` for the head overlap |
| §5.8 replicates (not rows) | `_race_h200pod.{HD-S-,M6-}SmolLM3-3B__mech_k8_t1__s0` (the instrument's floor: the same checkpoint on an H200); `_race_pod_bs1.*` (a same-seed second training of SmolLM3 bottom-40 seed 1, with its evaluation and own-heads cell) |

`PLAN/DT-000-BASELINES.md` §4 (and `PLAN/DT-001-MISTILL.md` §9) has the file map; LOGBOOK DT-000 / HD-002 / RT-003 have the run
records with job IDs. Grid: `source slurm/site-<aicr|explorer>.sh && bash slurm/dt_grid.sh`
(idempotent), evaluations `slurm/dt_eval.sbatch`, packed runs `slurm/dt_pack.sbatch`, table
`python scripts/read_dt.py --eval-dir artifacts/DT-000/eval --reference base`. The §5.3
tables are regenerated verbatim by
`python scripts/read_dt.py --eval-dir artifacts/DT-001/eval_main --reference vanilla --markdown
--teacher-f1 0.227 --order Qwen3-4B__base,Qwen3-4B__vanilla,Qwen3-4B__mech,Qwen3-4B__distillm2,Qwen3-4B__opd,Qwen3-4B__feature_kd,SmolLM3-3B__base,SmolLM3-3B__vanilla,SmolLM3-3B__mech,SmolLM3-3B__feature_kd,SmolLM3-3B__opd`
(verified 2026-09-21, and again immediately before `SmolLM3-3B__mech__s1` (2026-09-23) and `SmolLM3-3B__vanilla__s1` (2026-09-24) were linked in: it reproduces §5.3
line for line; `eval_main/` is a directory of relative symlinks to the DT-000 and DT-001 eval directories, on Explorer).
The §5.4 table comes from `python scripts/read_m4.py --artifacts artifacts --prefix M6- --teacher artifacts/HD-002
--markdown --only --order <the 18 arms in table order>` (`--only`: without it the reader also prints §5.8's cells, which
share the `M6-` prefix); the §5.5 tables, including the paired comparisons, from
`python scripts/read_mech.py --artifacts artifacts --prefix M6- --teacher artifacts/HD-002 --markdown --paired
--paired-kinds P1,P2C --order <same>` (both verified 2026-09-23 on Explorer: they reproduce §5.4 / §5.5 line
for line). The seed-matched pooled comparisons are `scripts/m4_paired.py --pooled` (per-note dumps carried
between hosts with `--dump / --from-dumps`), the category shares `scripts/read_shares.py`. The passes behind them:
`slurm/dt001_s6_arm.sbatch` (one arm's chain in one Slurm allocation) or `slurm/lambda_dt001_chain.sh` (one
x86 GPU, 3 lanes) — HD-S if missing → `knockin_bins.py --no-attr --bins 8,40` → `read_side.py --no-attr` →
`prose_locus.py --no-attr` for the M5 arms — no pass 1 on the test notes (`scripts/gate_noattr.py` is the
equivalence gate against DT-000's pass-1 cell). Every `M6-*` and `HD-S-*` directory is on both clusters,
verified by file count and bytes (LOGBOOK 2026-09-23; re-audited two-sided 2026-09-24).

**§5.8.** Every table and paired number is printed by `STUDENT=Qwen3-4B bash scripts/read_ablations.sh` and
`STUDENT=SmolLM3-3B bash scripts/read_ablations.sh` (from the repo root, artefacts beside it; on AICR inside
`srun -p cpu`): M4 through `read_m4.py --only`, M2 / M3 through `read_mech.py`, the prefix share through
`read_shares.py`, every per-note paired comparison through `m4_paired.py` (each line tagged with its phase), the task
table through `read_dt.py --compact`, and the head overlap and the base's signed attribution through
`scripts/head_overlap.py`. The instrument's floor: link the two copies of the k = 8 cell side by side (`M6-k8_rtx` →
`M6-SmolLM3-3B__mech_k8_t1__s0`, `M6-k8_h200` → `_race_h200pod.M6-SmolLM3-3B__mech_k8_t1__s0`, likewise `HD-S-`) and run
`read_m4.py` and `m4_paired.py --pairs k8_h200:k8_rtx` over that directory. Training: `dt001_grid.sh MODE=ablations` with
the arm's one flag (`--heads bottom`, `--heads random --positions random`, `--lambda-p1 0 | --lambda-p2 0`, `--terms
attn | inter`, `--lambda-p1 0.03 --lambda-p2 0.03`, `--k 8 | 100`, `--seed 1`); copies trained on rented boxes ran the
same recipe (their `config.json` records it; `--teacher` there names the student, which the vanilla and Mech arms never
load). **§5.9.** `bash scripts/read_precision.sh` (task against Mech and against fp32 vanilla; M4 / M2 on the controls' own
heads; seed-matched and pooled pairs; the bf16 seed spread; training CE); the paired, pooled task / M1 comparison
`python scripts/pilot_compare.py pooled --pairs <Mech s0 eval>:<vanilla_bf16 s0 eval>,…`. Directories:
`DT-001/{runs,eval}/Qwen3-4B__vanilla_bf16__s{0,1,2}` and `SmolLM3-3B__vanilla_bf16__s0` (seed 2 and SmolLM3 trained and
evaluated on rented pods, pulled back and verified), their `HD-S-*` / `M6-*` cells (pending), and
`DT-001/{runs,eval}/Qwen3-4B__mech_fp32__s0` (rented box; pending).
