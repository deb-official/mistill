<!-- Plan for DT-000, the baseline campaign of the DISTILLATION half (preconditions, infrastructure, baseline arms), rewritten to current state after each run and frozen when its last row lands; MISTILL itself and the ablations are PLAN/DT-001-MISTILL.md; the paper-facing account of the whole half is WALKTHROUGH/DISTILLATION.md; run-by-run history in LOGBOOK.md. The characterization half has its own pair (PLAN/CHARACTERIZATION.md / WALKTHROUGH/CHARACTERIZATION.md). -->

# DT-000 — The distillation half's baseline campaign: setup, baseline rows and pre-registered metrics (closed 2026-09-19)

> **Status (closed 2026-09-19; cross-checked against DT-001 on 2026-09-24): the baseline campaign of the distillation
> half.** Every gate in §5 is ✅ for the two students used; Llama-3.2-3B never ran (HF-gated; not in the paper). This
> campaign's rows sit in the one main table with the MISTILL rows (walkthrough §5.3, generated over
> `artifacts/DT-001/eval_main/`). All eleven evaluations are in (including the GOLD null, §0.3a). Changed after closing,
> all under DT-001: SmolLM3-3B vanilla gained a second seed (0.113; the main table reads 0.130 ± 0.025; DT-001 §6.4);
> the six 20-note M4 cells were re-run at 150 notes and two of their readings withdrawn (§5 gate 7); and DT-001's
> Mech-family arms trained bf16 master weights where vanilla, feature-KD and DistiLLM-2 trained fp32 (OPD and GOLD,
> trained through TRL on a model loaded in bf16, have bf16 weights as Mech does) — a confound on Mech's comparison with
> those three that DT-001 §7.6 controls (§0.3a).
> ✅ corpus (500/150) · ✅ RT-003 retriever (K = 1000 + top-200 siblings; recall 0.90 / 0.94) ·
> ✅ shortlist sets `tr006k` / `dtk` · ✅ TR-007 / TR-008 teacher traces (teacher F1 0.199 val,
> 0.227 test) · ✅ tokenizer audit · ✅ fit checks (36k, 52k) · ✅ teacher targets · ✅ **HD-002**
> replicates HD-001 (rankings Spearman 0.55–0.63, top-40 overlap 31–32 / 40, knock-in k=40
> 0.92 / 0.82 / 0.85, locus 9 tokens with the same prose-time heads — the distillation targets)
> · ✅ student-side head sets (w^S) for both base students · ✅ LAS simulator · ✅ evaluation
> protocol (teacher's sampling, 16,384 cap, Qwen3-4B YaRN ×2; vLLM backend) · ✅ pilot gate ·
> **baseline rows (final, 150 test notes; the combined table is walkthrough §5.3):** teacher 0.227 · Qwen3-4B base **0.104** → vanilla ×3
> **0.187 ± 0.007** (Δ +0.081 [+0.063, +0.101], p 3e-11; LAS +0.27 vs +0.09) · SmolLM3-3B base
> **0.003** → vanilla **0.148** (seed 0; with DT-001's seed 1, 0.113, the main table reads 0.130 ± 0.025) · feature-KD
> **below vanilla on both students**: Qwen3-4B
> **0.153 ± 0.010** (Δ −0.035 [−0.049, −0.021] vs vanilla), SmolLM3-3B **0.062** (64% loop to
> the cap) · DistiLLM-2 **0.187** (= vanilla: Δ +0.003 [−0.016, +0.021]; valid 0.88, BLEU-4
> 0.180) · **OPD 0.179** (= vanilla on the answer: Δ −0.005 [−0.025, +0.015], p 0.67; but
> LAS 0.229, Δ −0.038 [−0.065, −0.011], p 0.006, PPL 1.64, M1 0.865 / 0.770 — every
> teacher-referenced measure down — against **valid rate 0.973** vs vanilla's 0.79–0.85 and the
> table's best BLEU-4, 0.200; OPD trains bf16 weights, so this split is against the fp32 reference only —
> against bf16 vanilla OPD is higher on the answer (+0.037 [+0.018, +0.055], p 4e-4), on BLEU-4 (+0.031
> [+0.022, +0.040]) and on LAS (+0.046 [+0.021, +0.073]), and level on M1 (0.865 / 0.770 vs 0.863 / 0.773))
> · **GOLD 0.000 — a measured null, reported with its cause:** the policy is coherent
> (valid 0.61, fluent reasoning) but emits 3-character ICD categories instead of billable codes,
> so 0 / 150 notes yield a scored code; **M1 localises it to phase 2** (P2 0.355 / median −1.04,
> *below* the base student's 0.379, where vanilla reaches 0.592 / +1.08 (seed 0)), and the cause is the
> pre-registered 6,144-token cap truncating the teacher completion on 200 / 500 traces — the
> answer block sits at the end of the longest traces (teacher p90 ≈ 9.7k). The cell is
> **unresolved under a cap, not refuted**; λ = 1.0 had failed differently (collapse to repeated
> `0`s) · ✅ student-side head sets on the four trained checkpoints and ✅ M4, both on rented
> GH200s · ✗ SmolLM3-3B DistiLLM-2: n/a. Students:
> Qwen3-4B and **SmolLM3-3B**. Compute: AICR `rtx-batch` +
> Explorer `multigpu` (H200) since 2026-09-15, `slurm/dt_pack.sbatch` packs runs per job; since
> 2026-09-17 a **rented Runpod H200** is used as a pre-flight smoke for any
> first-time config (it caught a colocate-only SmolLM3 failure before that arm's Explorer slot)
> and, when the queue became the binding constraint, to run the GOLD arm outright.
> Explorer's idle-GPU bot requires every GPU in a job to show cumulative utilisation, so the
> on-policy arms run **colocate on one card**, never trainer + rollout-server on two.
> **M4 (DT-001 §6, 150 test notes, each arm's own heads; walkthrough §5.4 — supersedes this campaign's 20-note
> cells):** Phase 1 is saturated in every arm including the undistilled students (ki@40 0.946 / 0.985 against the
> teacher's 0.915), so chapter selection is not what distillation installs; P2C is where arms separate — SmolLM3-3B
> base 0.416 against a 0.107 floor (causally near-absent), vanilla 0.541 / 0.523, feature-KD 0.628 (above vanilla, the
> reverse of the task order); Qwen3-4B vanilla s0 0.840 against feature-KD s0 0.844, a tie (+0.001 per note, 76 / 74,
> p 0.93). The 20-note reading "the same ordering as micro-F1 and LAS" is withdrawn. Walkthrough §5.3 carries
> every pre-registered metric as generated tables (`read_dt.py --markdown`), so the paper can be
> written from it without going back to `artifacts/`.
>
> **Changes along the way** (details in LOGBOOK): shortlist prompts are ≈ 30k tokens, not 8k
> (a line is ≈ 20 tokens) → budget ≈ 180 GPU-h; the zero-shot retriever failed the gate →
> supervised first stage (RT-003); SmolLM3-3B replaces the gated Llama-3.2-3B as the
> cross-family student; token losses chunked after an OOM at 7.5k-token traces;
> evaluation generation moved to vLLM (HF generate was 260 s/note); grid reduced to save GPU
> hours (§2 footnote); **evaluation decoding = the teacher's sampling and 16,384 cap, not
> greedy / 6,144** (the pilot looped under greedy; the teacher's own traces are longer than
> 6,144 on half the notes) and **Qwen3-4B runs under static YaRN ×2** so no trace is truncated
> or skipped (§0.1 table); **feature-KD's hidden-state MSE is on RMS-normalised states** (the
> raw MSE against Qwen3's massive activations swamped the loss; one run discarded); the
> **online-teacher arms need their own cards** on the 95 GiB RTX (feature-KD: student split over
> two + teacher on a third; on Explorer's 141 GB H200 everything fits one GPU); **DistiLLM-2 is
> same-tokenizer only** (SmolLM3 cell n/a); **GPU-hour cuts** 2026-09-15 (GOLD 1 epoch; the planned 100–250-note
> ablation size was not used — DT-001 ran every control and ablation at tier-1 size; §2 footnote ²); a **SmolLM3
> template mismatch** at evaluation
> (`/no_think` vs the `/think` it trained under) cost one round of its evaluations, fixed
> (LOGBOOK incident).

> **Storage note (2026-10-24):** the trained weights of every `DT-000/runs/*` directory (the `final/` model shards and other files ≥ 100 MiB) were removed from AICR to free its 1 TB `/work` project quota, after a sha256 match of all 917 AICR files under `DT-000/runs` + `DT-001/runs` against Explorer; Explorer (`${EXPLORER_DURABLE}/artifacts/DT-000/runs/`) holds them; configs, metrics, logs and tokenizer files stay on both clusters; manifests `artifacts/DT-000/runs_weights_on_explorer.sha256` and `artifacts/_storage/` (both clusters); a `WEIGHTS_ON_EXPLORER.txt` in each affected directory. Evaluations and own-heads cells are unchanged on both clusters.

## Context

HD-001 is complete: global per-phase head sets with causal standing (`head_sets_contrast.json`,
top-40 operating point), a prose-time chapter set (`head_sets_locus.json`), and read-side
targets (region readers' mass on the emitted chapter's inventory lines; contrastive heads' mass on
the near-miss). The paper's distillation half now has to be rebuilt on that instrument, to a standard the
earlier draft's distillation section did not meet: numbers traceable to runs, rank orders
measured per metric, the comparison with the best baseline made over seeds with intervals,
metrics with established parents rather than only ones we invented, a generic attention-KD control,
and a stated tokenizer alignment for cross-family students.

Before implementing mechanistic distillation, settle (1) two student models, one cross-family
and one smaller Qwen; (2) the baselines — the paper's four if their code can be obtained, else
contemporary ICML/NeurIPS/ICLR/*ACL work with code; (3) the metrics, since the paper's
Focus/Confusion/CoarseScore/RefineScore are retired by the HD design — variants of established
metrics adapted to our setting, chosen where the mechanism should matter.

**Decisions (2026-09-14, with the user; LOGBOOK §9):** students **Qwen3-4B** and
**Llama-3.2-3B-Instruct** (SmolLM3-3B the ungated fallback; superseded the same day — Llama stayed gated and SmolLM3-3B
became the cross-family student); training on a **retrieved,
category-completed shortlist of ≈ 500 codes** rather than HD-001's full 5,651-code inventory —
K set by measured retriever recall, and HD-001 **replicated on the shortlist setting** so the
distillation targets are measured where they are used (the full-inventory characterization
stays the paper's primary characterization); baselines = **one strongest generic representative
per distillation family** — vanilla sequence-level CoT-KD, DistiLLM-2 (ICML 2025 oral, official
code) for off-policy logit KD, on-policy distillation (OPD; GKD lineage, the 2026 reference
practice, TRL's `DistillationTrainer` / `GOLDTrainer`) for on-policy logit KD, MiniLM/TinyBERT-
style attention + hidden-state KD for feature-level KD. No re-implementation of anyone else's
system: MoRSD (empty repo), CWT/Skip-Thinking (no code), Circuit Distillation (no code), SemCoT
(no textual rationale) and UniCoTT (chain/tree/graph explanations for small NLU students; on our
chain traces it runs degenerately) are dropped with the reason stated in the paper. Teacher stays
Qwen3-14B thinking (LOGBOOK §9, 2026-08-28). Corpus 500 train / 150 test new notes (493 used), val = the
100 characterization notes regenerated at K; the train size was settled by the learning curve (DT-001 §4: the corpus
stayed at 500).

**Scope (DT-000):** everything before MISTILL is implemented — the preconditions (§0, each with a
concrete check), the training/evaluation infrastructure, and the baseline arms run end-to-end
(Base, vanilla CoT-KD and feature-KD on both students; DistiLLM-2 and OPD on Qwen3-4B; GOLD on SmolLM3-3B), into which
MISTILL was later dropped (DT-001 §5). §1 records the objective as pre-registered; the arm as run is DT-001 §1–§2.
Nothing trains a student until §0.0–0.4 have passed.

---

## 0. Preconditions

### 0.0 Shortlist presentation and re-characterization — ✅ RT-003, ✅ shortlist sets, ✅ TR-007, ✅ HD-002

**Why.** Sequence length drives cost: the full inventory is ≈ 106k tokens per note (median 106,627 over the 100 TR-006 prompts). MIMIC on a
retrieved shortlist matches the Wiki design already in the paper (dense retriever → top-K in
context, retriever recall disclosed as the ceiling). The cost to the story: retriever recall
(0.903 / 0.939) is a ceiling every arm shares. The distillation half makes no Phase-1 claim — Phase-1 recovery is at
ceiling in every arm (DT-001 §6.3) — and its claims are at P2C, on the shortlist the targets were re-measured on
(HD-002); the full-inventory characterization (HD-001) remains the primary Phase-1 evidence.

**Retriever (RT-003, done 2026-09-14; LOGBOOK run record).** The zero-shot encoder measured
for TR-005d reaches only 0.45 recall at K = 500, so a bake-off ran: gte-large zero-shot, BM25,
a **supervised multi-label linear head on frozen [max ; mean]-pooled chunk embeddings trained
on the MIMIC-IV train split** (subjects of both corpora excluded; the standard XMC first
stage), and rank fusions. Best: `linear+dense` — 0.80 @500, 0.89 / 0.92 @1000 (characterization
notes / corpus). Completing the categories of only the top-200 retrieved codes preserves the
near-miss structure at a fifth of full completion's cost. **Chosen by the pre-registered rule
(smallest K with completed recall ≥ 0.9 on both sets): K = 1000 + top-200 siblings → recall
0.903 / 0.939 (test split 0.936), ≈ 1,550 lines, 91–93% of gold codes with a sibling present.**
Sets: `data/mimic4/tr006k` (the 100 characterization examples) and `data/mimic4/dtk` (650),
prompt format byte-identical to the full-inventory arm. **Prompts are 27–34k tokens (median
30k)** — the plan's 8k premise assumed 6 tokens per line; a line is ≈ 20. Sequences with the
trace are ≈ 36k: 3.5× cheaper than ≈ 106k, and the fit check shows every configuration still on
one RTX (§0.1). Cheaper fallback, one flag: K = 750 / top-100 (0.87 / 0.91, ≈ 26k tokens).

**Replicate HD-001 on the shortlist (HD-002; ✅ 2026-09-14 — agreement: rankings Spearman 0.55 / 0.63 / 0.55, top-40 overlap 31 / 31 / 32; knock-in k = 40 0.92 / 0.82 / 0.85 vs 0.86 / 0.79 / 0.85; region share 0.14 vs 0.10; locus 9 vs 7 tokens, same prose-time heads; LOGBOOK run record, walkthrough §5.1).** TR-007 regenerated the teacher
traces for the 100 characterization examples on `tr006k` (99/100 valid, ≈ 3.5 min each; teacher
micro-F1 0.199 vs 0.168 on the full inventory, the same notes). Then `attribute_heads.py` → `read_attribution.py --contrast`,
`knockin_bins.py` → `read_knockin.py`, `read_side.py` → `read_readout.py`, `prose_locus.py`
(+ `locus_sets.py`) → readouts, unchanged scripts via `SRC_DATA=tr006k SRC_RUN=TR-007
OUT_NAME=HD-002` (YaRN ×4 as in HD-001, since sequences reach 40k). ≈ 4× cheaper than HD-001
(≈ 6 GPU-h). `scripts/compare_hd.py` reports Spearman of the contrast rankings, top-40
overlap, faithfulness bins, region lift and locus distance side by side. Agreement is the
rank-stability-across-conditions result the review asked for; disagreement makes the shortlist
sets the targets, and the difference is reported. Either way `head_sets_contrast.json` and
`head_sets_locus.json` for distillation come from HD-002.

### 0.1 Students — ✅ fit and tokenization audit (Qwen3-4B and SmolLM3-3B; Llama-3.2-3B planned, never run)

**The reasoning-model objection (SYoP, Dt7d) and how the design answers it.** The objection was
that the *teacher* (prompted LLaMA-70B) was not reasoning-trained while the abstract said
"modern reasoning models"; the fix named was "a Qwen3 thinking variant". The teacher is
Qwen3-14B in native thinking mode, so the framing becomes true. Dt7d's sharper question — if a
modern reasoning-capable small student already reasons in two phases, is mechanistic
distillation still needed? — is answered by the two-role student design, stated explicitly in
the paper: **Qwen3-4B** is reasoning-trained (think mode), so its *base*, undistilled state is a
row in the main table and the student-side HD pass (§0.4) measures whether it already carries
the two-phase mechanism before training. The two roles are now measured rather than assumed: Qwen3-4B already carries
the contrastive mechanism before distillation (P2C recovery 0.788, 93% of the teacher's), and SmolLM3-3B (cross-family,
with a thinking mode) does not (0.416 against a 0.107 floor) — it is the student on which the mechanism must be
installed (DT-001 §6.1–6.2). Phase-1 recovery is at ceiling in both undistilled students. (Llama-3.2-3B-Instruct, not
reasoning-trained, was planned for the second role and never ran: HF-gated.)

| role | checkpoint | mode / decoding |
|---|---|---|
| teacher | `Qwen/Qwen3-14B` | thinking mode; temp 0.6 / top_p 0.95 / top_k 20, seed 0, cap 16,384 (TR-006 settings); static YaRN ×4 (sequences reach 52k) |
| student (same family, reasoning-trained) | `Qwen/Qwen3-4B` | trained and evaluated in thinking mode; static YaRN ×2 (81,920) in training, generation and every teacher-forced metric — the same mechanism as the teacher, one factor for the run |
| student (cross-family, planned; not run) | `meta-llama/Llama-3.2-3B-Instruct` | chat template; 128k native, no YaRN |
| **evaluation decoding, every arm and student** | — | **the teacher's**: temp 0.6 / top_p 0.95 / top_k 20, per-example seed (seed + index), cap 16,384. Changed from greedy / 6,144 on 2026-09-14: the teacher's shortlist traces have median 6.1k tokens (49% above 6,144; 11 of 650 at the 16,384 cap), and Qwen3's model card warns that greedy decoding in thinking mode yields endless repetition — the pilot student looped on 24 / 24 notes under greedy. The decoding is recorded in every `metrics.json` |
| cross-family, as run | `HuggingFaceTB/SmolLM3-3B` | user decision 2026-09-14: the cross-family student (Llama stayed gated); native thinking mode |

| student | family | ctx | heads | why | risk |
|---|---|---|---|---|---|
| **Qwen3-4B** | same as teacher | 32k native | 36 L × 32 H (8 KV) | tokenizer identical to the teacher → teacher-forced positions align exactly (LOGBOOK §9 2026-08-28); memory measured at seq 8192 (106 GiB with full-vocab logits at every position — trace-only logits bring it under an RTX's 95 GiB) | none new |
| **Llama-3.2-3B-Instruct** | cross-family (Meta) | 128k | 28 L × 24 H (8 KV) | conventional cross-family pick; prior draft used Llama students; standard `o_proj` so `HeadTap` applies unchanged | **gated on HF** (needs Meta access on the cluster); tiktoken merges digits (`18` is one token) so P2 events are chunk-level, not character-level |
| **SmolLM3-3B** (as run) | HF, Apache-2.0 | 64k native | 36 L × 16 H (4 KV), NoPE 3:1 | ungated; has a thinking mode | less familiar to reviewers |

**Checks (status):**
1. ✅ `scripts/tokenizer_audit.py` (`artifacts/DT-000/tokenizer_audit.json`): Qwen3-14B and
   Qwen3-4B identical — letter one token 100%, 99.6% of character-level P2 decisions
   single-token, 2,318 token-level trie decisions. SmolLM3-3B (the tiktoken pattern Llama-3
   shares): letter 100%, digit runs merged (`A|02|.|0`), 11% of character-level decisions
   survive, **972 chunk-level decisions** instead. Llama-3.2-3B: not run (HF-gated).
2. ✅ `src/mistill/events.py` token mode — `Inventory(codes, tok, mode="token")` builds the
   prefix trie over each code's own token ids per spacing variant; P1/P2/P2C re-derived for any
   tokenizer, the character path byte-identical for Qwen. `tests/test_events.py` covers a
   digit-merging synthetic tokenizer.
3. ✅ Fit check (`scripts/student_fit_check.py`, RTX Pro 6000, trace-only logits, checkpointing,
   micro-batch 1). Peak GiB / step s at 8k → 16k → **36k**: Qwen3-4B fp32-master 77.5 / 1.7 →
   78.0 / 3.8 → **78.4 / 11.0**; bf16 params 40.1 / 1.4 → 40.5 / 3.3 → **41.0 / 10.2**;
   SmolLM3-3B fp32-master 59.5 / 1.1 → 59.9 / 2.3 → **60.2 / 6.3**; bf16 30.9 / 0.9 → 31.2 / 2.0
   → **32.1 / 5.9**. Memory is flat in length (optimizer state dominates), time linear. fp32
   master on one RTX is the default. Worst case after the protocol change (52.4k = longest
   prompt + the 16,384 cap, chunked CE, YaRN ×2): Qwen3-4B fp32-master **81.4 GiB / 19.3 s**
   — fits; a typical 36k note remains ≈ 11 s.
4. ✅ Base-student evaluation on the test split with the same pipeline as every arm
   (`scripts/eval_student.py`): Qwen3-4B micro-F1 0.104 (valid 0.987), SmolLM3-3B 0.003 (the base
   cross-family student opens a reasoning block on every note but closes it on 23 / 150). These
   are the floors every gain in walkthrough §5.3 is measured from.

### 0.2 Baselines — ✅ complete: every arm trained and evaluated (vanilla ×4, feature-KD ×4, DistiLLM-2, OPD, GOLD; + SmolLM3 vanilla seed 1 under DT-001 §6.4)

**Rules (user, 2026-09-14):** (a) a third-party method is included only if its official code
can be used directly — no re-implementing someone else's system; (b) the set must be generic,
so it cannot be read as hand-picked weak out-of-domain baselines. The defence is coverage: one
strongest representative per distillation family. MISTILL differs from feature-KD in which heads are pooled, at which
positions the loss acts, and in having an interaction term where feature-KD has a hidden-state term; as measured, the
two tie on the task (0.149 vs 0.153) and MISTILL is ahead on the mechanism (M1 P2C +0.037; own-heads P2C recovery on
both students) — read with §0.3a's precision caveat.

| family | baseline | venue / code | how we run it |
|---|---|---|---|
| sequence-level KD | Vanilla CoT-KD | ours (a few lines) | CE on trace tokens + KL to teacher (paper App. `appendix:cot_distill`) |
| off-policy logit KD | **DistiLLM-2** (Ko et al.) | ICML 2025 oral; `github.com/jongwooko/distillm-2` | its contrastive loss used as-is (upstream commit pinned); its own paper beats MiniLLM / GKD / DistiLLM off-policy. **Same-tokenizer only: run on Qwen3-4B; the cross-family cell is n/a** (decision 2026-09-15 — undefined across vocabularies, no cross-tokenizer path in the official code; the cross-family on-policy logit-KD row is GOLD) |
| on-policy logit KD (the 2026 baseline) | **OPD** — GKD (Agarwal et al., ICLR 2024) → Thinking Machines on-policy distillation (2025) → 2026 reference practice (surveys arXiv 2604.00626, 2606.22793) | TRL `DistillationTrainer` (stable; chunked generalized JSD on student rollouts) for Qwen3-4B; TRL `GOLDTrainer` (ULD loss with text-span token alignment; `trl.experimental`, disclosed) for the cross-family student, SmolLM3-3B | as-is on the same shortlist prompts, colocated on one GPU (trainer and vLLM rollout engine together; Explorer's idle-GPU bot rules out a two-card server layout); β at the GKD default. Qwen3-4B OPD: completions capped at 12,288 (never reached), 2 epochs. SmolLM3-3B GOLD: 1 epoch, 6,144 cap, λ = 0.5 (deviations in §0.3a). The only arms trained on student-generated text. TRL version pinned |
| feature-level KD | **MiniLM/TinyBERT-style attention + hidden KD** (Jiao et al. 2020; Wang et al. 2020; Zagoruyko & Komodakis 2017) | canonical; ours, a few lines on the same hooks as Mech | KL on bucket-pooled attention over all heads of 4 uniformly mapped layer pairs, at 64 sampled trace positions per note, plus MSE on RMS-normalised hidden states (linear adapter to the teacher's width) at every position; weights 1 / 1; no phase structure, no events. Also the review's P0 "generic attention KD at matched budget" |
| cross-tokenizer token term (SmolLM3-3B) | ULD (`--kl-mode uld`) | — | replaces the top-32 KL in every SmolLM3-3B arm, so the arms differ only in their own terms. DSKD (Zhang et al., EMNLP 2024) was planned for the Llama student and never implemented |

Dropped, with the reason stated in the paper: UniCoTT (ICLR 2025; code exists, but the method
is chain/tree/graph explanation structure for small NLU students — on our chain traces its
generator is unused and its structural loss degenerate), MoRSD (repo `Leon221220/MoRSD` empty),
CWT/Skip-Thinking (no code: arXiv, ACL page, author site checked), Circuit Distillation (no
code), SemCoT (code exists but the student emits implicit tokens, so trace-fidelity and
mechanism metrics are undefined). 2026-venue candidates checked and not taken: ORION (Findings
ACL 2026, `NEUIR/ORION` — data-centric refinement of teacher CoTs from student errors,
math-oriented, extra teacher generation rounds), Self-Distilled Reasoner (ICML 2026,
`siyan-zhao/OPSD` — self-distillation), KD through Residual Learning (ICLR 2026 — no code),
ExOPD/G-OPD (arXiv 2602.12125 — no venue yet). Related work keeps citing them; the table
compares against families.

**Status:** vanilla, feature-KD and DistiLLM-2 are implemented in `scripts/train_student.py`
(one resumable off-policy loop; config dumped at execution; `tests/smoke_train.py` runs all
three end to end on a tiny model, including checkpoint/resume). DistiLLM-2's objective is
vendored verbatim in `src/mistill/distillm2.py` from `jongwooko/distillm-2` @ `fe4cf9b`
(Apache-2.0; `tests/test_distillm2.py`); it needs the teacher online and a base-student
generation per training prompt (`eval_student.py` on the train split). Feature-KD and
DistiLLM-2 run the teacher online (attention rows at every trace position are too large to
store; a teacher forward costs ≈ 3 s at 36k). OPD and GOLD run through TRL in `train_opd.py`
(`slurm/dt_opd.sbatch`); the DSKD term was never written (no Llama student).

### 0.3 Metrics — ✅ implemented and tested (`src/mistill/metrics.py`, `eval_student.py`, `eval_mechanism.py`, `las_simulator.py`)

Three tiers; the headline claim is made on the **external** tier only. Task and fidelity deltas: paired bootstrap CI
over test notes and Wilcoxon on seed-averaged per-note pairs, comparison reference stated (walkthrough §5.3). Mechanism
reads (M2, M4) are medians over notes with the random floor beside them, compared by a per-note sign test within a seed
and pooled over seed pairs (the DT-001 §6 protocol). Seeds as run: 3 on the decisive Qwen3-4B comparison (vanilla,
feature-KD, MISTILL); 2 for SmolLM3-3B vanilla and MISTILL; 2 for Qwen3-4B RandHeads (DT-001 §7, tier C) and SmolLM3-3B
bottom-40 (tier A′); 1 for every other arm — with the seed count printed in every table so a one-seed row is never read
as a three-seed one.

**External task metrics (ICD coding / XMC):** Micro-F1, Macro-F1, P@8, P@15 (CAML lineage;
Edin et al. 2023), **PSP@k / PSnDCG@k** (Jain et al. 2016, propensity-scored — the tail-label
metric the review asked for, and where coarse filtering + contrastive refinement should show),
head/tail Macro-F1 buckets. Reported as absolute and as *gap-to-teacher recovered*
`(student − base) / (teacher − base)`; the teacher scored micro-F1 ≈ 0.17 on the full inventory
(TR-006) and **0.227 on the shortlist test split** (TR-008), which is the denominator actually
used. All of these, plus micro-P/R, R@k, the LAS components and the M1 NULL control, are
emitted by `read_dt.py --markdown` into walkthrough §5.3 — nothing is transcribed by hand.

**Fidelity to the teacher (CoT distillation):** teacher-trace perplexity under the student (Yan
et al. 2025), BLEU-4 teacher vs student trace (Ramesh et al. 2025), **LAS** (Wang et al. 2023)
adapted to multi-label: simulator = one frozen Qwen3-1.7B (no-think) fine-tuned once on teacher
traces to map (note ⊕ rationale) → code set, accuracy → micro-F1, LAS = F1(note ⊕ rationale) −
F1(note). One simulator shared by all arms.

**Mechanism recovery (replacing Focus / Confusion / Sharp / Align / Loop / Help; held-out notes):**

| metric | replaces | definition | established parent |
|---|---|---|---|
| **M1 Decision-margin agreement** | Confusion, Help | at the teacher's P1 / P2 / P2C events under teacher forcing, the student's margin `logit(target) − logsumexp(competitors)` with the same target/competitors (re-derived under the student's tokenizer); P(margin > 0) and median margin per kind | teacher-trace PPL restricted to decision tokens |
| **M2 Region lift** | Focus, Sharp, Align | the student's *own* top-16 P1 heads (ranked by the HD attribution on val, not by the loss): attention mass on the emitted chapter's shortlist lines relative to the block prior (`read_side.py`); all 150 test notes. DT-001 §6 adds the same lift at P2C | attention-transfer diagnostics; HD-001 read side (teacher lift 3.5 vs random 0.9); HD-002 3.04 vs 1.25 |
| **M3 Near-miss loop-back** | Loop | student's top P2C heads' mass on the near-miss's earlier mentions vs the code's own | HD-001 read side (L30H11: 0.33, 19× random); HD-002: L30H11 0.263 vs own-mention 0.088 |
| **M4 Causal recovery** | activation-patching bins | HD-001 necessity + knock-in bins on the student's global top-8/40 against a count-matched random set; **all 150 test notes** (DT-001 §6). DT-000's own cells ran on 20 notes and are superseded (gate 7) | Circuit Distillation's faithfulness evaluation |
| M5 Locus distance | — | forced-suffix locus on all 150 test notes, Qwen3-4B base / vanilla s0 / MISTILL s0 (DT-001 §6.3); median tokens before the letter (teacher HD-002: **9** [2, 60]; HD-001 on the full inventory: 7) | HD-001 §5, HD-002 |

M1 is partly supervised by every arm's CoT term, and for MISTILL directly by the interaction term (its `c` is the M1
margin's contribution), so M1 P2C is the supervised readout. M2–M5 are read on each arm's own ranked heads; of these,
M4 at P2C is the readout that answered the circularity objection (DT-001 §6.5 (4)). M2 tracks the supervised pool on
SmolLM3-3B and across the DT-001 §7 ablations, and M3, M4-P1 and M5 do not discriminate (DT-001 §6.3). The prefix share
used in DT-001 §6–§7 is not one of these pre-registered metrics.

### 0.3a Disclosed deviations per arm, and the one null row

Every arm runs the same corpus, epochs, optimiser, evaluation script and metrics (§2). Where an
arm could **not** be run at the intended setting, the deviation is recorded here before its
number is quoted, so the table is read against what was actually run.

| arm | deviation | why | consequence for the row |
|---|---|---|---|
| Qwen3-4B OPD | none on the rollout budget — cap 12,288, `clipped_ratio` **0** at every logged step | fits one H200 in colocate | carries the on-policy comparison |
| **SmolLM3-3B GOLD** | **1 epoch**; rollouts capped **6,144**; per-device 1; **teacher completion truncated to the same cap on 200 / 500 traces**; λ = 0.5 | 16k then 8,192 OOM'd in the hybrid ULD loss on a 141 GB H200 (138 GiB in use at the failure); λ = 1.0 collapsed the policy | **the null row — see below** |
| Qwen3-4B / SmolLM3-3B feature-KD | hidden MSE on RMS-normalised states | raw MSE against Qwen3's activations swamped the loss | reported as measured |
| Qwen3-4B ×3 / SmolLM3-3B feature-KD | adapter initialisation not controlled by `--seed` (seeding ran after the adapters were built; fixed in `e553f8b`, 2026-09-19) | found after the grid closed | not bit-reproducible; the 0.153 ± 0.010 spread is an upper bound on seed variance; the Δ against vanilla is larger than that spread (0.035 against a 0.010 seed sd) |
| vanilla, feature-KD, DistiLLM-2 vs the DT-001 arms | **master-weight precision differs:** vanilla, feature-KD and DistiLLM-2 (`train_student.py`) trained fp32 parameters under bf16 autocast; OPD and GOLD (`train_opd.py`: TRL with `bf16=True`, the model loaded in bf16) trained bf16 weights with no fp32 master copy, as did MISTILL, its controls and ablations and DT-001's vanilla-100 / 250 and bf16-vanilla runs (`--bf16-params`, plain AdamW); every arm at lr 1e-5 | found 2026-09-24 by diffing the dumped configs (DT-001 §7.6) | the Mech-vs-baseline task and seed-spread comparisons against vanilla, feature-KD and DistiLLM-2 are confounded with precision (a matched 100-note pilot pair: training CE 0.536 → 0.419 fp32 vs 0.532 → 0.478 bf16); Mech vs OPD / GOLD is matched on this axis; DT-001 §7.6's precision-matched vanilla controls decide it |
| SmolLM3-3B DistiLLM-2 | not run | same-tokenizer loss, undefined across vocabularies | cell n/a |

**The GOLD null, and why it is reportable.** GOLD scores **micro-F1 0.000** on 150 / 150 notes.
It is a null with a located cause, not a failed run:

1. *The policy is coherent.* 92 / 150 generations close a well-formed answer block; the prose
   reasoning is fluent and names correct billable codes. PPL 2.13 and BLEU-4 0.116 are finite
   and the worst in the table, not degenerate. (The discarded λ = 1.0 run *was* degenerate:
   repeated `0`s, valid 0.00.)
2. *The failure is a granularity error.* The final JSON emits 3-character ICD **categories**
   (`I48`, `M06`, `J45`) where gold is billable (`I48.91`, `M06.09`, `J45.909`), so every
   prediction fails inventory validation and no note yields a scored code.
3. *M1 localises it to phase 2, as pre-registered.* P1 0.832 (up from base 0.731), P2C 0.732
   (base 0.721), but **P2 0.355 / median −1.04 nats — below the base student**, where vanilla
   on the same student reaches 0.592 / +1.08. P2 events are the "which full code within this
   category" decisions. Task metric and mechanism metric fail together and at the same phase.
4. *The cause is deviation 2 in the table above.* The teacher's median trace is ≈ 6k tokens with
   p90 ≈ 9.7k, so a 6,144 cap removes the **end** of the longest traces — where the answer block
   and its full-code emissions are. The arm trained with phase-1 reasoning intact and phase-2
   emission amputated on 40% of its data, and learned that.

So the claim the paper can defend is **"ULD-based on-policy distillation under a 6,144-token
rollout cap"**, not "GOLD fails on this task": the cross-family on-policy cell is *unresolved*
for want of a rollout budget the hardware did not allow, and is labelled with its cap wherever
quoted.

**What the follow-up actually requires (measured, not assumed).** Peak memory was 89 GB at the
6,144 cap; scaling with sequence length puts 8,192 at ≈ 118 GB, 10,240 at ≈ 148 GB and 12,288 at
≈ 178 GB. An H200 (141 GB) therefore tops out near 8,192 — and since the teacher's p90 trace is
≈ 9.7k, even a successful 8,192 run would only cut truncation from 200 / 500 traces to ≈ 120 / 500,
softening the confound rather than removing it. A clean re-run needs a **B200** (AICR
`b200-devel` proved usable in DT-001; not attempted before the deadline) or genuine memory work (activation checkpointing through the ULD loss,
or sharding the hybrid term), not simply a resubmission at a bigger number. A duplicate Explorer
H200 slot was cancelled on 2026-09-19 for exactly this reason: at the forced 6,144 cap it would
have reproduced the null and told us nothing.

**Method note carried forward.** The ULD training losses were healthy to the final step
(minimum matched 7.43 against a 4.0 collapse floor), so the loss-based collapse monitor that
caught λ = 1.0 reported healthy throughout this run. **Training-loss health does not detect an
answer-format failure.** Any future long run on rented hardware carries a generation-level probe
on a handful of notes at each checkpoint; it is cheap and it is the only thing that would have
caught this before the full spend (implemented in DT-001 as `--probe-every` / `--probe-mode answer`; it never fired).

### 0.4 Corpus and teacher targets — ✅ corpus, ✅ TR-008 traces, ✅ targets, ✅ student-side head sets (`artifacts/HD-S-<student>/`)

- **DT corpus: 500 train / 150 test new notes — every arm trains on 493: the 7 notes whose teacher traces are invalid or
  degenerate are filtered (built, staged, hash-verified 2026-09-14:
  `data/mimic4/dt` → shortlist `dtk`); val = the 100 characterization notes regenerated at K
  (`tr006k`, TR-007).** The test set is what proves the result — paired per-note comparison, 150 notes
  resolves a micro-F1 gain of ≈ 0.025 at 80% power (200 → 0.02, 100 → 0.03); mechanism metrics
  are per-event (≈ 19 P1 + 39 P2C per note → 2,000+ paired events at 100 notes). Macro-F1 is
  secondary (only 1,300–2,000 of 5,651 codes appear). The val notes never enter training (the
  head sets came from them). Train size cannot be power-computed; it was set by the learning
  curve (DT-001 §4): the Mech − vanilla task margin is negative and widening at 500, so the corpus stayed at 500 (493
  used) — read with §0.3a's precision caveat. Notes drawn from the TR-006 eligible pool (14,182 test-split notes after excluding
  TR-006's subjects), same stratification and one-note-per-subject rule as
  `build_mimic_trace_set_v2.py`, presented as shortlist prompts. Teacher traces via
  `pilot_teacher_mimic.py` unchanged (≈ 2 min/trace, decoding-bound → ≈ 22 GPU-h on
  `rtx-batch`, per-note resume).
- **Teacher targets, precomputed once** (`scripts/precompute_targets.py`, ≈ 10 s/trace; ✅ 2026-09-14): events under the
  teacher tokenizer + their text spans; top-32 logits + tail mass at every trace position. Hash-verified staging to both
  clusters. The MISTILL event-level targets (bucket-pooled attention of each phase set over span buckets — one per
  shortlist line, note sentence, trace sentence, tokenizer-invariant — and the `c^T`, `m^T` scalars) were built in
  DT-001 §2.1 (gate 0a, 2026-09-20); feature-KD reads the teacher online.
- **Student-side head sets, base students (✅ 2026-09-14):** `attribute_heads.py` on each *base*
  student, teacher-forced on the 100 val traces → `artifacts/HD-S-Qwen3-4B/`,
  `HD-S-SmolLM3-3B/` (`head_sets_contrast.json`, w^S). Base Qwen3-4B: one late head (L35H25)
  tops every phase; base SmolLM3-3B: flatter mid-layer sets (L22H4 / L19H0 / L29H11). Fixed for
  the run (stationary objective, disclosed); a mid-training re-rank was planned as an ablation and not run (DT-001 §2.1).
- **Student-side head sets, trained checkpoints (✅ 2026-09-19):** the same pass on each
  distilled arm's `final/` → `artifacts/HD-S-{Qwen3-4B,SmolLM3-3B}__{vanilla,feature_kd}__s0/`,
  100 val traces each. **These are a DT-000 requirement, not DT-001 work:** M4 knocks in each
  arm's *own* global top-k, so without them the causal comparison would be run against the base
  student's ranking and would not answer "did this arm install the mechanism". Run on rented
  GH200s (`slurm/hds_trained_chain.sh`, or the Lambda chain) once the AICR queue became the
  binding constraint.

---

## 1. The MISTILL objective as pre-registered (the arm as run is `PLAN/DT-001-MISTILL.md` §1–§2)

**As run (DT-001 §1):** two terms per phase, attention KL and interaction, at λ_P1 = λ_P2 = 0.1 — the write term (ii)
below was measured harmful in both of its forms at pilot size and removed (reported as a negative, DT-001 §2.3); the
student's window rows use its P1 emission set (a disclosed asymmetry); the pooled layers' attention is re-computed from
their checkpoint-boundary hidden states rather than captured with `HeadTap`; every DT-001 arm trained bf16 master
weights (§0.3a). The pre-registered text follows unchanged.

`L = L_CoT + λ_P1 L_P1 + λ_P2 L_P2`, on `z^T(x) = [prompt ; teacher trace]`, both models
teacher-forced.

- **L_CoT**: CE on trace tokens + KL to the stored teacher top-32 distribution (Qwen3-4B); ULD for SmolLM3-3B (DSKD was
  planned for Llama). Identical in every arm.
- **L_P1** at each P1 event q and at the 8 positions before it (HD-001's median locus
  distance, re-measured in HD-002; the exact locus probe is only run at evaluation):
  (i) **attention**: KL between teacher and student pooled attention over span buckets, pooled
  with w^T (HD-002's P1 top-40 at q; the prose-time set on the window) and w^S; (ii) **write**:
  match the pooled set's normalised contribution to the chapter margin
  (`Σ_h w_h (W_O z_h)·(u_target − u_comp) / margin`, a scalar — dimension- and tokenizer-free);
  (iii) **interaction**: the paper's product term (pooled region mass × set contribution), as a
  scalar.
- **L_P2** at P2 / P2C events: the same three terms with buckets = code-prefix tokens, the
  shortlist (S) and near-miss (N) mention spans; write term on the P2/P2C margin.
- The feature-KD baseline and the DT-001 controls (RandPos, RandHeads, RandBoth, bottom-40) re-use the same hooks.

Implementation: `HeadTap` in capture mode (the intact-graph hook, commit 002b491) exposes
per-head outputs with gradient; attention rows for the pooled sets come from `AttentionCapture`
restricted to the event positions.

---

## 2. Arms (reduced grid, decided with the user 2026-09-14)

| tier | arms | students | seeds | runs | plan |
|---|---|---|---|---|---|
| 1 (main table) | **Base (undistilled)** | both | eval only | 2 | DT-000 |
| 1 | Vanilla, feature-KD | Qwen3-4B | **3** | 6 | DT-000 |
| 1 | DistiLLM-2, OPD | Qwen3-4B | **1** | 2 | DT-000 |
| 1 | Vanilla, feature-KD, OPD (GOLD, **1 epoch**²) | SmolLM3-3B | **1** (vanilla: +1 under DT-001 §6.4) | 3 (DistiLLM-2 n/a: same-tokenizer loss, decision 2026-09-15) | DT-000 |
| — | **MISTILL, its controls and ablations** — as run | both | as in DT-001 | DT-001 §5 (tier 1), §6 (controls), §7 (tiers A–D, A′, §7.6 precision control) | DT-001; all at tier-1 size (493 notes) |

Seeds go where the decisive comparison is: vanilla vs feature-KD vs MISTILL on the primary student (the review's
"generic attention KD at matched budget"), three each; SmolLM3-3B vanilla and MISTILL have two (DT-001); every other
cell one. Single-seed cells are marked as such in the table and carry the paired bootstrap over notes only, not a
between-seed interval; the ≥ 3-seed convention (LOGBOOK §9 2026-08-24) is met for the headline comparison only.¹

**Ablations: superseded by DT-001 §7.1** (pre-registered 2026-09-23; its tier letters differ from the groups first
written here — what ran and what did not is DT-001 §7.2–§7.6). *As first planned here:* phases (P1-only, P2-only);
positions × heads (RandPos, RandHeads, RandBoth); loss terms per phase; no-window; sensitivity (k ∈ {8, 100}, τ × 0.5 /
× 2, w^S re-ranked mid-training); bottom-40 in the appendix. **Fixed across arms:** corpus (493 notes), epochs (2),
optimiser (AdamW, cosine, warmup), global batch 8, teacher targets, evaluation script. **Not matched:** wall-clock
(MISTILL 6 h 50 m per tier-1 run against vanilla's 3.0 h, on different hardware — indicative only), master-weight
precision (§0.3a) and hyper-parameter tuning — MISTILL's λ was selected on val (the range extended below the
pre-registered floor, disclosed); the baselines run at their published defaults (feature-KD weights 1 / 1; DistiLLM-2 β
as published).

¹ **Full configuration (not run before the deadline; same configs, more seeds):** every tier-1
arm × both students × 3 seeds (30 + 6 runs), tier 2 × 3 seeds (45), tier 3 × 3 seeds (12) —
the grid as first planned. `slurm/dt_grid.sh` is idempotent, so extra seeds are added by
re-running it with `SEEDS="1 2"` on the same configs; nothing already run is repeated.

² **GPU-hour cuts decided with the user 2026-09-15** (the measured costs — 30k-token prompts,
3-GPU feature-level arms, ≈ 100 s per on-policy rollout — put the plan at ≈ 520 GPU-h): the
SmolLM3-3B OPD (GOLD) arm runs **1 epoch** (500 rollouts; disclosed as a half-budget row, its
Qwen3-4B counterpart stays at 2); tiers 2–3 were to run at **100–250 training notes**. The learning
curve (DT-001 §4) found no size at which MISTILL beats vanilla on the task beyond the seed spread, and DT-001 ran every
control and ablation at tier-1 size (493 notes) instead. ≈ 300 GPU-h as planned; DT-001 §8 has the measured spend.

## 3. Budget (measured where ✅; 30k-token prompts; RTX Pro 6000 on AICR, H200 on Explorer)

| item | GPU-h | status |
|---|---|---|
| RT-003 bake-off + shortlist builds | 0.4 | ✅ |
| teacher traces: TR-007 (100) + TR-008 (650), ≈ 3 min/example | ≈ 37 | ✅ |
| HD-002 (attribution, faithfulness, read side, locus A+B) | ≈ 6 | ✅ |
| teacher targets, 750 traces | ≈ 3 | ✅ |
| base-student evaluations (test) + train-split generations (DistiLLM-2 responses), 2 students | ≈ 14 | ✅ (SmolLM3 rows redone once after the template fix) |
| student-side head sets (2 × 100 val traces) | ≈ 3 | ✅ |
| fit checks (36k, 52k) + tokenizer audit + vLLM checks | < 1 | ✅ |
| pilot: Vanilla, Qwen3-4B, 100 notes (+ re-run under the revised protocol) | ≈ 2 | ✅ |
| LAS simulator (Qwen3-1.7B, 2 epochs) + scoring sweep | ≈ 1 | ✅ |
| vanilla: Qwen3-4B ×3 (3.0 h each) + SmolLM3-3B ×1 (1.5 h) | ≈ 11 | ✅ |
| feature-KD: Qwen3-4B ×3 (AICR: 4.5 h × 3 GPUs; Explorer: ≈ 3.5 h × 1 H200) + SmolLM3-3B ×1 (2.9 h × 2 GPUs) | ≈ 13 + 7 + 6 ≈ 26 | ✅ all four trained (Qwen s0 AICR, s1/s2 Explorer, SmolLM3 AICR) |
| DistiLLM-2: Qwen3-4B ×1 (2 GPUs; SmolLM3 n/a) | ≈ 12 | ✅ (7.9 h × 2 GPUs + eval; 0.187) |
| OPD: Qwen3-4B 2 epochs (Explorer, **1** H200 colocate after the idle-bot cancellation) | ≈ 20 | ✅ 19.4 h × 1 H200, 124 steps, train loss 0.141, `clipped_ratio` 0 throughout; 0.179 |
| SmolLM3-3B GOLD 1 epoch² — λ = 1.0 (collapsed, discarded) then λ = 0.5, both on a rented H200 | ≈ 22 rented | ✅ trained (62 steps, 4 h 44) and evaluated; **micro-F1 0.000, a reported null** (§0.3a). **Not cluster GPU-h** — a rented Runpod H200 (2026-09-18/19) |
| evaluations of the trained arms: 11 × ≈ 1.2 h (vLLM generation + M1 + LAS) | ≈ 12 | ✅ all 11 (vanilla ×4, feature-KD ×4, DistiLLM-2, OPD, GOLD); GOLD's ran on the pod in 20 min on an H200 |
| student-side head sets on the **trained** checkpoints (4 arms × 100 val traces) — M4 reads each arm's own top-8/40, so this is on DT-000's critical path, not DT-001's | ≈ 8 | ✅ all four, on rented GH200s |
| M4 causal recovery on Base / Vanilla / feature-KD × 2 students, 20 notes (pass 1 on the test notes **then** knock-in in the same dir) | ≈ 6 | ✅ (20 notes; superseded by DT-001 §6 at 150 notes — do not cite) |
| rented GH200s for the two rows above: 4 × `gpu_1x_gh200`, 3 lanes each (these passes are Python-bound, not GPU-bound — one lane leaves the GPU ~80% idle) | ≈ 26 rented | ✅ on rented Lambda boxes; part of it was idle time after the chains finished (LOGBOOK incident) |
| incidents (greedy evaluations, OOM restarts of the online-teacher arms, raw-MSE run, SmolLM3 template mismatch) | ≈ 30 | spent |
| **DT-000 total** | **≈ 245 cluster GPU-h, complete**, plus rented H200 time (GOLD) and rented GH200 time (M4 + trained head sets). The ≈ 130 first written assumed single-GPU arms and 4k rollouts | ✅ |
| **DT-001** (measured; `PLAN/DT-001-MISTILL.md` §8) | **≈ 570 GPU-h** + rented Lambda and Runpod GPUs | ✅ (§7.6 precision control running) |
| full configuration (footnotes ¹ ²) | ≈ +300 | not run before the deadline |

## 4. Files

New: `scripts/build_mimic_shortlist_set.py` (extended: recall sweep, category completion,
corpus emission), `scripts/build_dt_corpus.py`, `slurm/hd002_*.sbatch`, `scripts/compare_hd.py`,
`scripts/tokenizer_audit.py`, `src/mistill/events.py` (token mode), `src/mistill/buckets.py`,
`src/mistill/losses.py` (L_CoT, feature-KD terms, vendored DistiLLM-2; L_P1 / L_P2 live in `src/mistill/mech.py` and
`src/mistill/targets.py` was created in DT-001 §2.1 — DT-001 §9), `scripts/precompute_targets.py`, `scripts/train_student.py`
(checkpoint/resume with optimiser + RNG + dataloader state, config dump), `scripts/train_opd.py`
(+ `slurm/dt_opd.sbatch`), `scripts/eval_student.py`, `scripts/eval_mechanism.py`,
`scripts/las_simulator.py`, `scripts/read_dt.py`, `slurm/dt_*.sbatch`, `tests/test_buckets.py`,
`tests/test_losses.py`, `tests/test_metrics.py`.

Reused: `pilot_teacher_mimic.py`, `build_mimic_trace_set_v2.py`, `attribute_heads.py`,
`read_attribution.py`, `knockin_bins.py`, `read_side.py`, `prose_locus.py`, `HeadTap`,
`AttentionCapture`, `fit_check.py`, hash-verified staging.

## 5. Verification (gates, in order)

0. ✅ Shortlist gate (RT-003): every arm's recall@K measured; K = 1000 + top-200 by the §0.0
   rule; sizes and prompt token counts recorded. ✅ HD-002 complete with the HD-001 comparison
   written up (`artifacts/HD-002/compare.json`; walkthrough §5.1) before any distillation target is read.
1. ✅ Tokenizer audit for Qwen3-4B and SmolLM3-3B; ✗ Llama-3.2-3B not run (HF-gated; out of scope).
2. ✅ Fit check at 36k on one RTX: Qwen3-4B 11.0 s/step fp32-master (the ≤ 3 s target was the
   8k premise; the revised budget uses the measured value); 52k worst case 81 GiB / 19 s.
   ✅ OPD smoke: TRL `DistillationTrainer` (Qwen3-4B) trained 2 steps against a vLLM server
   under YaRN ×2 (completions 4.1–4.3k tokens, ≈ 100 s per rollout at one prompt per
   micro-step; 2 and 4 per micro-step OOM the 95 GiB trainer card, 4 fits an H200). ✅ GOLD ran,
   at a cost: its first GPU attempts OOM'd in the hybrid ULD loss (16k → 8,192 → **6,144** cap,
   per-device 1) and the first completed run **collapsed at λ = 1.0** (micro-F1 0.000). The
   arm's settings are therefore pre-registered as a deviation: 1 epoch, rollouts capped at
   6,144, per-device 1, **λ = 0.5** (a teacher-trace off-policy half anchors the policy), and
   the teacher completion truncated to the same cap. LOGBOOK 2026-09-18.
3. ✅ `test_losses`, `test_distillm2`, `test_metrics`, `test_buckets`, `test_events`,
   `test_attn_capture`, `smoke_train` pass in the cluster environment.
4. ✅ Corpus staged to AICR (sha256-verified) and, with traces, targets, head sets and the
   simulator, to Explorer `${EXPLORER_DURABLE}` (push converged 2026-09-15). **Re-verified
   2026-09-19 after the campaign closed:** both clusters hold all 13 evaluation dirs, all 6 M4
   cells, all 6 head-set dirs and every trained checkpoint, compared by file count and file
   bytes rather than `du` (which counts directory entries differently across the two
   filesystems and produced two phantom mismatches). MIMIC data left DUA-approved storage only
   for the two DUA-cleared rented providers (Runpod, Lambda), and nothing was left on either —
   both were torn down after their artefacts were pulled back and verified.
5. ✅ Pilot (Vanilla, Qwen3-4B, 100 notes, revised protocol): loss 0.77 → 0.56 in 26 steps, no
   NaN, 37 min; evaluation end-to-end on it (micro-F1 0.145, valid 0.83, PPL 1.57 — on 100 of the 150 test notes, checkpoint not kept;
   not the learning curve's 100-note point, which DT-001 §4 re-made: 0.114 on all 150) and on the
   base student (0.101, valid 0.98, M1 0.81 / 0.66 / 0.77 vs null 0.02); teacher 0.227. 17 / 100
   pilot generations loop to the cap (reported as invalid; watched at 500 notes).
6. ✅ Baseline grid read with the pre-registered metrics into the main-table skeleton
   (`read_dt.py` → `dt_table.json`, walkthrough §5.3; since DT-001 regenerated over `DT-001/eval_main/`, which links these
   rows with the MISTILL rows), with CIs; rank inversions left standing;
   every number traces to a run ID and a dumped config. **Done:** base rows (both students),
   vanilla ×3 + ×1, feature-KD ×3 + ×1 (both students), DistiLLM-2 ×1, **OPD ×1**, LAS and M1
   on all of them; §5.3 now emits every pre-registered metric (including P@8, R@k, PSnDCG@k,
   micro-P/R, head macro-F1, the LAS components, validity, and the M1 P2 and NULL rows) from
   `read_dt.py --markdown`. **GOLD ×1 (1 epoch, λ = 0.5) — micro-F1 0.000, a reported null with its cause
   located at phase 2 (§0.3a)**. **n/a:** SmolLM3-3B DistiLLM-2. Three results are left standing
   as measured rather than tidied away: feature-KD below vanilla on both students; OPD
   best-in-table on BLEU-4 while significantly below vanilla on LAS; and the GOLD null, which is
   labelled with the rollout cap that caused it wherever it is quoted.
7. ✅ **M4 causal recovery**, all six arms on 20 held-out test notes at each arm's own global
   top-k, with the random-set floor beside every number (walkthrough §5.4, `read_m4.py`).
   Phase 1 is saturated in every arm *including the undistilled students*, so it does not
   discriminate and is not presented as if it does; Phase 2 does, and agrees with M1 and the task
   metrics on which arm installs the contrastive mechanism. Reported as descriptive: 20 notes,
   one seed, no CIs. **Superseded by DT-001 §6 (2026-09-22), which re-ran all six cells on 150 notes:** P1
   saturation holds; two 20-note readings do not — SmolLM3 vanilla P2C 0.685 → 0.541 with feature-KD above it
   (0.628), and Qwen3-4B vanilla 0.881 > feature-KD 0.814 → a tie at 150 notes (vanilla s0 0.840 vs feature-KD s0 0.844;
   per note +0.001, 76 / 74, p 0.93; SmolLM3 base 0.416 / floor 0.107). The "agrees with the task
   metrics" reading is withdrawn; see `PLAN/DT-001-MISTILL.md` §6 and walkthrough §5.4.

**This file is closed.** Its numbers stand as the baseline-campaign record; new work belongs in
`PLAN/DT-001-MISTILL.md`.

## 6. Hand-over to DT-001 (closed)

DT-001 implemented MISTILL and measured it through §7 (2026-09-24): the λ selection, the learning curve, the tier-1
rows, M2–M5 and M4 at 150 notes on every arm — including this campaign's six baseline cells, which it supersedes —
the RandHeads / RandPos controls on both students, the §7 ablations and a precision-matched vanilla control (§7.6),
≈ 570 GPU-h (DT-001 §8). This file's numbers stand as the baseline record, read with §0.3a's precision caveat.
