# DT-013-MCD: Meta Circuit Distillation, from its official code, as a baseline

Status: **PRE-REGISTERED, locked 2026-12-16** (`artifacts/DT-013/LOCK.json` on AICR, written by `scripts/dt013/lock_dt013.sh` from
the clone the cells run, before stage 1's first output; the commit and every hash are in the lock). Written after the author's go
(2026-12-16); the GPU smoke (§6.1) and the coordinator's review came before the lock, and α is set by the §5.3 rule on the smoke's
numbers. Changes after the lock are dated, numbered amendments, made before the outputs they affect.

## 1. Why

MCD ("Circuit-Level Knowledge Distillation for Large Language Models", Luo, Wang, He, Wei, NeurIPS 2026) is the closest new prior work
(stamp `icml2027/reviews/round0/MCD_notes.md`). It also adds a mechanism-level term to a KD objective, but it aligns MLP feature
pathways, not attention, and it supervises no particular positions. A reviewer will ask two things: does MCD do what MISTILL does on our
instrument, and does MISTILL still add anything next to it? DT-013 runs MCD from its released code on our task, our students and our
recipe, and reads every cell with the own-heads instrument unchanged.

## 2. What MCD is, as its code computes it

Source: github.com/luoyashuo/meta_circuit_distillation, commit `2fcdac0` (Apache-2.0), read in full: `transcoder_model.py`,
`transcoder_trainer.py`, `losses.py`, `models.py`, `trainer.py`, `train.py`, `config.py`, `data.py`, `qwen3_modeling.py`, the configs and
scripts. The paper itself was not re-read for this plan; where the notes (from its review system forum) and the code differ, the code is what
we run and the difference is listed in §2.2.

### 2.1 The method in plain terms

1. **Stage 1: four transcoders.** For each of teacher and student, one transcoder at the first MLP (layer 0) and one at the last
   (layer L−1). A transcoder maps the MLP's input to its output through a dictionary of 4,096 features. It is trained on every token's MLP
   input/output pair of one sequence per step, for one pass over the training data.
2. **A fixed "graph" per model.** C = W_dec(first) · W_enc(last), a 4,096 × 4,096 matrix: how much each first-layer feature writes into
   each last-layer feature directly, skipping everything in between.
3. **The loss, per answer token.** Teacher edge weights A_T = z_T(t)ᵢ · C_T[i, j], with z_T the teacher's first-layer features at that
   token. Keep the teacher's top 64 edges. Read the student's A_S at the same 64 (i, j) indices. Softmax both 64-vectors and compare them
   with the sliced Wasserstein distance (8 projections × 4 repeats).
4. **Which tokens.** Every response token, but only the first 512 per sequence. The per-token values are averaged, then divided again by
   the sequence's full response length, and weighted by α = 10⁵ with a 100-step linear warm-up.
5. **Stage 2.** The loss is added to the KD objective. Teacher transcoders stay fixed. Student transcoders are frozen, and retrained every
   500 micro-batches for 256 sequences of the upcoming data. The released pipeline trains on preference-format data: "chosen" = the
   teacher's response, "rejected" = the SFT'd student's own response. The circuit loss is the mean over the two; CE is on chosen only.

### 2.2 Where the code differs from the paper notes (for the reviewers' file, and for how we describe MCD)

- **The transcoders are not sparse.** `TranscoderSAE.encode` has its nonlinearity commented out, and the MCD config sets
  `l1_coefficient: 0`. Each transcoder is a dense linear map of rank ≤ 4,096. For Qwen3-14B (d = 5,120) it is under-complete.
- **The "graph" ignores every layer between the first and last MLP.** The edge weight is first-layer activation × a fixed
  weight-space product. The last layer's actual features are computed in `AttributionLoss.forward` and never used.
- **The sliced Wasserstein distance is applied to one sample per side.** It is computed on two (1, 64) tensors, so the sort along the
  sample axis does nothing. The "OT" term reduces to the mean of |θ·(p_T − p_S)| over 32 random unit directions: a random-projection L1
  distance between two 64-vectors. POT is imported but never called.
- **Feature correspondence is assumed literally.** The student's edges are read at the teacher's flat indices, though the two
  transcoders are trained independently (the reviewers' criticism, confirmed in code).
- **The gradient reaches the student only through layer 0.** C_S is a detached buffer and the student's last-layer features never enter
  the loss. The gradient therefore reaches only the embeddings (tied to the LM head if the checkpoint's `tie_word_embeddings` is set, as we believe it is for Qwen3-4B; checked in the smoke) and layer 0's attention and norms
  (`tests/test_dt013_mcd.py::test_loss_finite_backprops_and_reaches_only_layer0`).
  - So "attention is not supervised" is true for every layer but layer 0, whose attention is in the path.
  - The bound on the first-to-last MLP discrepancy constrains a quantity that only layer 0 can change.
- **Only the first 512 response tokens count** (`max_answer_len = 512`, hard-coded). The per-sequence mean is then divided by the
  full response length, a double normalisation that α = 10⁵ offsets at their lengths (≤ 1,536 tokens per sequence).
- **Failures are silent.** `AttributionLoss.forward` and `_compute_sample_attribution` catch every exception and return 0. Our trainer
  logs `mcd_none` per step so that a silent zero is seen.
- **The released MCD config disables output KD** (`kd.enable: false`): SFT + MCD. The paper's KD + MCD rows use the same loss with `kd`
  switched on.
- **The ≈ 5× cost** comes from the harness: the teacher run twice per step, the student twice, four full passes for stage 1, and a
  retrain every 500 steps. The loss itself is cheap. With the teacher side precomputed (§3) we estimate +20–40% over CoT-KD (§7).

## 3. How the official code is used

### 3.1 What runs, and from where

| Upstream piece | DT-013 | Where |
|---|---|---|
| `TranscoderSAE` (model + `compute_loss`), `TranscoderSAEConfig`, `TranscoderTrainStepInput` | **numerical code unmodified; one public docstring redaction** | `third_party/mcd/transcoder_model.py` |
| `sliced_wasserstein_distance`, `AttributionLoss` (incl. `_compute_sample_attribution`) | **numerical code unmodified; one public docstring redaction** | `third_party/mcd/losses.py` |
| `train_transcoder_streaming` (one sequence per step, grad-accum 4, clip 1.0, AdamW, constant LR, leftover grads dropped) | re-expressed, same arithmetic | `mcd_adapter.StreamingTranscoderTrainer` |
| `return_mlp_io` in the modified `qwen3_modeling.py` | forward hooks on the stock `layers[l].mlp` (same tensors; tested) | `mcd_adapter.tap_mlp` |
| `update_cross_layer_contrib_cache` | same product, detached | `mcd_adapter.cross_layer_contrib` |
| `_compute_attribution_loss` → `AttributionLoss.forward` (batch 1) | the vendored per-sample function on the masked rows, ÷ answer count (equal to `forward`'s value; tested) | `mcd_adapter.CircuitLoss` |
| chosen/rejected mean, warm-up, retrain schedule (trainer.py) | same rules | `mcd_adapter.combine` / `warmup_factor`, `train_mcd.MCD` |
| HF/accelerate Trainer, DPO data module, SFT stage, KD losses, vLLM win-rate eval | **not used**: our loop, data, CoT-KD and evaluation | `scripts/dt013/train_mcd.py` (imports `train_student.py`) |

`train_student.py` and `src/mistill/` are unchanged: they are in DT-012's lock. `train_mcd.py` imports their functions (`load_corpus`,
`encode_sequence`, `MechArm`, `l_cot`, `uld_chunked`, …) and repeats only the main loop, line for line for the two arms, plus the MCD
term. The vendored files' sha256 are checked at start and written to each run's `config.json`.

### 3.2 Stage 1 (once per student; shared by every arm and seed)

`scripts/dt013/mcd_stage1.py`, two independent processes, which can run in parallel on two GPUs:

- **Teacher side** (Qwen3-14B, YaRN ×4, the condition its traces and targets were made under):
  - one forward per training sequence (chosen, plus rejected when present);
  - trains the teacher's layer-0 and layer-39 transcoders from the same forward;
  - stores the teacher's layer-0 MLP inputs at the rows stage 2 reads (`teacher_rows/<id>.pt`, bf16; not in the repo):
    - the first 512 trace tokens;
    - the P1 / P2 / P2C event tokens, from `DT-001/targets_mech_dtk`;
    - the rejected sequence's first 512 response tokens.
- **Student side** (the base student, which every arm starts from): trains its layer-0 and layer-35 transcoders.
- **Data.**
  - The 493 training notes, read exactly as the vanilla arm reads them: `load_corpus` with the logit targets, then the student-window
    length guard.
  - The rejected half: `DT-000/eval/Qwen3-4B__base_traingen/generations/<id>.txt`, the base student's own generations, which DistiLLM-2
    used in DT-000.
- **Size.** n_features 4,096; lr 2e-3; grad-accum 4; one pass ("1ep"); l1 0; AdamW (0.9, 0.999, 1e-8, wd 0.01); clip 1.0; transcoders
  in the model dtype (bf16); seed 307 (MCD's). With 493 sequences this is 123 transcoder updates per transcoder.
- **Why stage 1 is shared.** Every released MCD config fixes seed 307, so all of MCD's own runs share their stage 1 too.

### 3.3 Stage 2 (each cell)

`scripts/dt013/train_mcd.py`, launched by `scripts/dt013/box_cell.sh`; output `artifacts/DT-001/runs/<run>/` in our format (`final/`,
`config.json`, `done`, `metrics.jsonl`, plus `mcd_student_transcoders.pt` outside `final/`):

`L = L_arm + α · w(step) · L_MCD`, with:

- α = 10⁵;
- w = MCD's linear warm-up (§4.2, D9);
- L_MCD = the mean of the chosen and rejected values, each = Σ over ≤ 512 rows of SWD ÷ n_answer.

The student's layer-0 MLP input is read by a hook during the forward pass that L_CoT already makes. The rejected half runs the student up
to layer 0's MLP only.

### 3.4 MCD's hyperparameters (all kept)

From `configs/sft_mcd/mcd_qwen3_1_7b_qwen3_8b.yaml` (the only released MCD config):

- transcoder: n_features 4,096, l1 0, lr 2e-3, grad-accum 4, stage-1 "1ep";
- attribution: top_k 64, temperature 1.0, α 1e5, 8 projections × 4 iterations;
- training: attribution_warmup_steps 100, seed 307.

Code defaults the yaml leaves unset (`config.py`, `trainer.py`):

- student-transcoder retrain every 500 micro-batches for 256 samples, lookahead data;
- transcoder AdamW β (0.9, 0.999), ε 1e-8, weight decay 0.01, clip 1.0, constant LR.

Hard-coded: first layer 0 and last layer L−1; the first 512 answer tokens. `attribution.p` (0.95) is read but unused by the loss.
`scripts/dt013/mcd_adapter.MCD_HPARAMS` records each value with its source, and every run's `config.json` carries it.

## 4. The arms

### 4.1 Cells (Qwen3-4B first)

| Arm | Run name | Recipe = reference cell's dumped config + | Reference(s) |
|---|---|---|---|
| 1. CoT-KD + MCD | `Qwen3-4B__cotkd_mcd__s{0,1,2}` | `vanilla_bf16__s0` + MCD as released (first 512 response rows, chosen + rejected) | bf16 CoT-KD `Qwen3-4B__vanilla_bf16__s{0,1,2}`; MISTILL `Qwen3-4B__mech__s{0,1,2}` |
| 1b. §5.3 sensitivity | `Qwen3-4B__cotkd_mcd_lenmatched__s0` | arm 1 with α × n_trace / 500 per note (`--mcd-alpha-lenmatch 500`): MCD at its own effective weight | bf16 CoT-KD; arm 1 |
| 2. MCD at our events | `Qwen3-4B__mcd_events__s0` (s1, s2 if §5.2 is detected) | `vanilla_bf16__s0` + MCD with the answer mask = the teacher's P1 / P2 / P2C event tokens (chosen only) | bf16 CoT-KD; arm 1 |
| 3. MISTILL + MCD | `Qwen3-4B__mech_mcd__s0` (s1, s2 if §5.3 is detected) | `mech__s0` (L_CoT + 0.1 (L_attn + L_inter), znote) + MCD as in arm 1 | MISTILL; arm 1 |

- **Recipe for all cells:** 493 notes, 2 epochs, global batch 8, lr 1e-5, cosine with 5% warm-up, bf16 parameters (MCD trains bf16, as
  do our MISTILL arms; the CoT-KD reference is therefore bf16 vanilla), `--thinking`, top-k KL on `DT-000/targets_dtk`, YaRN 2.0.
- **Arm 2 is a natural restriction of MCD's loss.** Upstream masks the same per-token computation by `labels != -100`. Arm 2 only
  replaces that mask: the same loss at the tokens where MISTILL acts, which tests "where" separately from "what". Its denominator is the
  masked count (upstream's rule), so each row weighs about n_trace / n_events times more than in arm 1 (see §5.3).
- **SmolLM3-3B (second priority, only if Qwen3-4B's arms run cleanly and the budget allows).**
  - The code path exists: rows pair by trace character offset (D14). There is no rejected half (no base-student generations exist for
    it).
  - It needs its own stage 1: teacher transcoders over its length-guarded corpus, and SmolLM3 transcoders.
  - It needs its own smoke.
  - Cells: arm 1 on s0–s2 against `SmolLM3-3B__vanilla_bf16__s{0,1,2}`.

### 4.2 Deviations from MCD as released (each with its reason)

- **D1 Harness.** HF/accelerate Trainer and the DPO data module are replaced by our trainer loop. Every baseline in the paper runs in this
  loop (DistiLLM-2's precedent: `src/mistill/distillm2.py`).
- **D2 KD objective and optimiser.** MCD is added to our CoT-KD (CE + top-32 KL against precomputed targets) at our recipe: lr 1e-5,
  batch 8, 2 epochs, AdamW (0.9, 0.95), wd 0, clip 1.0, cosine with 5% warm-up. MCD's student optimiser (lr 2e-5, wd 0.01, 100 warm-up
  steps, cosine) is not used. The comparison is budget-matched with the reference cells, and the paper states this. MCD's paper adds the
  term to any KD objective, and ours is one.
- **D3 Starting point.** The base student, as every arm here starts (MCD starts from an SFT'd student).
- **D4 Teacher side precomputed.** In stage 2 the teacher and its transcoders are frozen and the teacher runs in eval mode, so its
  layer-0 inputs are fixed numbers. They are stored once in stage 1: the same values, and no 14B forward per micro-batch. (Our CoT-KD
  does not run the teacher either.)
- **D5 One student forward.** The layer-0 input comes from a hook on the CoT-KD forward, not from a second forward. Same values: no
  dropout, and the hooked tensor's gradient is identical with and without checkpointing (tested).
- **D6 One stage-1 pass per model.** It feeds both of that model's transcoders, instead of one pass per transcoder. The transcoders never
  interact, so the result is the same.
- **D7 Stock modeling files + hooks.** The hooks replace upstream's modified `qwen3_modeling.py`. They read the identical tensors
  (tested); this is needed for YaRN, transformers 5 and SmolLM3.
- **D8 Rejected half.**
  - It is the base student's own generations, not an SFT'd student's.
  - Where a note has none, or it exceeds the student window, the note uses chosen only (upstream's single-sequence branch).
  - Arm 2 has no rejected half: the events are the teacher's, on its trace.
  - Consequence: in arms 1 and 3, the circuit term sees inputs that L_CoT does not. That is MCD's design, kept.
- **D9 Circuit-term warm-up = this run's LR warm-up** (6 optimizer steps of 124), not a literal 100. MCD's config sets the two equal
  (100 = 100). A literal 100 would ramp the term over 81% of our 124 steps.
- **D10 Sequence length.**
  - Theirs: ≤ 1,536 tokens per sequence. Ours: prompts up to 36k tokens and traces up to 16,384, up to ≈ 52k in all (`mistill.rope`
    docstring).
  - Nothing in MCD is impossible at these lengths. The loss reads ≤ 512 rows per sequence by its own rule. The transcoders train on every
    token, which fits (§7).
  - Two consequences are kept and disclosed, not "fixed":
    - (a) the 512 rows are the opening of the reasoning, before most decision events; arm 2 exists for this;
    - (b) n_answer is 10–30× larger than MCD's, so α = 10⁵ gives arm 1 a smaller effective weight than in MCD's runs (§5.3).
- **D11 Transcoder data per update.** "1ep" over 493 long sequences gives 123 updates per transcoder, each on ≈ 4 × 30–90k tokens. MCD's
  runs make more updates on short sequences. Kept literally; the stage-1 MSE curves are reported.
- **D12 (pre-registered fallback, §5.3) α rescaled** if the smoke shows the term outside MCD's own effective range. Off by default.
- **D13 Seeds.** Stage-1 transcoder init is seeded from 307. The training seeds are 0–2, matched to the reference cells.
- **D14 Cross-tokenizer pairing (SmolLM3-3B only).** Upstream needs identical input ids for teacher and student. Rows are taken in
  teacher tokens and paired with the student token that contains each one's first character (the ULD path's rule).
- **D15 Lookahead.** The retrain reads the next 256 notes of our data stream (upstream reads the next 500 steps' data and trains on the
  first 256 samples).

## 5. Readings (fixed now)

The chain for every cell is the DT-001 §6 chain, unchanged:

- HD-S on the 100 validation traces;
- M4 own-heads knock-in at k 8 and 40 on the 150 test notes (`slurm/lambda_dt001_chain.sh`, STAGES "hds m4");
- the test evaluation (`eval_student.py`, vLLM).

The statistic is DT-012's: own-heads normalised P2C recovery, by `m4_paired.py --cluster-notes` over seed-matched pairs. Task
non-inferiority means the lower 95% bound of the per-note bootstrap of micro-F1 is above −0.02.

### 5.1 Arm 1 (PRIMARY)

- **Comparisons** (three seed-matched pairs each, k 40):
  - (a) CoT-KD + MCD − bf16 CoT-KD;
  - (b) MISTILL − (CoT-KD + MCD).
- **MCD installs the mechanism on our instrument** = (a) has its interval above 0.
- **MISTILL ahead of MCD** = (b) has its interval above 0, and every seed pair's point is > 0.
- **Task:** CoT-KD + MCD − bf16 CoT-KD, non-inferior at −0.02; valid-answer rate reported.
- **Secondaries:** k 8; P2 at k 40; M1 P2C.

### 5.2 Arm 2 (events)

- **Comparison:** `mcd_events__s0` − `vanilla_bf16__s0`, P2C k 40, one pair, note-clustered.
- **Detected** (interval above 0) → seeds 1 and 2 are trained, and the three-pair contrasts against CoT-KD, arm 1 and MISTILL are read
  as in §5.1.
- **Not detected** → reported as one seed.

### 5.3 Effective weight (measured in the smoke, before the lock)

- **The quantity:** ρ = median over smoke notes of α · L_MCD / L_CoT, at w = 1.
- **The yardstick:** MCD's own ρ, computed from the same code on responses of MCD's length (≤ 1,536 tokens, n_answer ≈ 500): the same
  per-token SWD values, ÷ 500 instead of ÷ n_trace.
- **Rule:**
  - If arm 1's ρ is within 10× of the yardstick, α stays 10⁵ (default; D12 off).
  - If it is lower by more than 10×, the primary arm 1 still runs at α = 10⁵ (MCD as released), and one extra seed-0 cell
    `cotkd_mcd_lenmatched` runs with α scaled by n_trace / 500 per note. This is the "MCD at its own effective weight" sensitivity,
    reported as such.
  - For arm 2: if its ρ exceeds 1 (the circuit term outweighs L_CoT), it runs with the denominator of arm 1 (n_trace) instead. That is
    recorded as an amendment before training.
- **Decision (fixed by the rule above on the smoke's numbers, §6.1; no author choice involved):**
  - **Arm 1: α = 10⁵ (MCD as released) plus the seed-0 cell `cotkd_mcd_lenmatched`.** For the chosen half the yardstick-to-ρ ratio is
    n_trace / 500 by construction (512-row cap, ÷ n_trace vs ÷ 500): median 17× over the smoke notes (ρ_chosen 0.0007 vs 0.0122), 12×
    over the 493-note corpus (median n_trace 6,000). Both exceed 10×. The lenmatched cell multiplies the whole per-note term (both halves)
    by the chosen trace's n_trace / 500.
  - **Arm 2: the event-row denominator stays** (upstream's masked-count rule): ρ median 0.0148 < 1.
  - **Disclosed remark (the ρ reading).** ρ as defined above includes the rejected half (median 0.0012). Set against the chosen-only
    yardstick that ratio is 10.2×, at the threshold; the like-for-like reading (both halves ÷ 500, per note) gives 12–29×. The rule is
    read like-for-like; the outcome (> 10×) is the same under either reading.
  - **Disclosed remark (the size of the term).** At α = 10⁵ the circuit term's share of the layer-0 gradient norm is 0.15 % in arm 1,
    0.10 % in arm 3 and 2.3 % in arm 2 (smoke, §6.1); the lenmatched cell raises arm 1's by about the n_trace / 500 factor. Arms 1 and 3
    may therefore read as their references; that is reported as a property of MCD at our sequence lengths, not as a failed run.
  - **Disclosed remark (hardware; amendment 1, 2026-12-16, before any stage-2 output).** The six training cells run on Lambda
    A100-SXM4-80GB GPUs (one cell per GPU), not on AICR B200s: the b200-batch queue had not started them an hour after stage 1 finished
    (routing rule: wait > 45 min → Lambda). Stage 1 ran on AICR B200s and is copied unchanged. The references' training hardware is
    not the same either (`vanilla_bf16__s0` on AICR, `mech__s0` on Explorer H200); recipe, precision (bf16 parameters), seeds and data
    are identical and audited per cell (§5.5), so the departure is in kernels and floating-point order only. Evaluations and chains run
    on AICR as planned.

### 5.4 Arm 3 (MISTILL + MCD)

- **Comparisons:** `mech_mcd__s0` − `mech__s0` and − `cotkd_mcd__s0`, P2C k 40.
- **MCD adds to MISTILL** = interval above 0 against MISTILL. Then seeds 1–2 are trained, and the three-pair read decides.
- **Does not interfere** = point ≥ −0.02 against MISTILL.
- **Task** non-inferiority against MISTILL.

### 5.5 Guards

- `mcd_none` = 0 on every note that has rows.
- The stage-1 transcoders' final normalised MSE is below their first-step value.
- **Config audit (before training; a refusal stops the cell):** `scripts/dt013/config_diff.py` diffs the cell's `config.json`
  (`train_mcd.py --config-only`) against its reference's: `vanilla_bf16__s0` for arms 1, 1b and 2, `mech__s0` for arm 3. Allowed to
  differ: the seed, the `mcd_*` keys and `dt013`, machine paths (equal after the site root `.../mistill/`), run metadata (`out`,
  `started`, `torch`, `stop_after`), and the head-pool records train_student added after the references ran (`pools`, ...). A key on
  one side only is allowed only at its parser default. Everything else, `example_ids` included, must be equal (playbook rule 41).

## 6. GPU smoke (next; one 80 GB GPU, ≈ 3–4 GPU-h)

1. **Stage 1 on the 5 longest training notes** (by file size of the targets, no text opened), teacher and student sides:
   - peak memory with the rejected half;
   - s/note;
   - normalised-MSE trajectory;
   - dead features;
   - teacher-vs-student sequence identity (the `ids_sha` assertion; the chat templates must match);
   - whether the student's config ties the embeddings to the LM head (§2.2).
2. **Stage 2, arm 1, `--only` those 5 notes plus 3 median ones, `--mcd-warmup 0`:**
   - peak memory and s/note against `vanilla_bf16`'s measured step;
   - ρ (§5.3);
   - the MCD share of the layer-0 gradient norm;
   - `mcd_none`;
   - the checkpointing assertion under YaRN on transformers 5.16.
3. **Arm 2:** the same read, and the number of event rows per note.
4. **Arm 3:** peak memory on the longest note (MISTILL measured 50–64 GiB on 80 GB H100s, DT-012 §7).
5. **The retrain:** forced once (`--mcd-retrain-interval 2 --mcd-retrain-samples 4`), timed.
6. **Coverage of the rejected half:** how many of the 493 ids have a base-student generation (a file listing).

### 6.1 Smoke results (2026-12-16; AICR, one B200, jobs 2206654 and 2207757; not yet reviewed)

Source of every number: `summary_2206654.json` / `summary_2207757.json` (summarize.py over the jobs' jsonl; aggregates only).
The first job ranked all 639 `targets_dtk` files (every split), so 3 of its 8 picks were not training notes: stage 1 and arms 1-2
ran the 5 trainable ones (n_trace 6,022-14,505) and arm 3's pick was untrainable. Fixed in 7e7939d (`check_only`, `smoke_pick.py`);
arm 3 reran on the longest trainable note with mech targets (n_trace 14,505, the corpus maximum).

| item | measured | verdict |
|---|---|---|
| 1. stage 1 | teacher 4.6 s/note median (first note 33.9 s), peak 42.4 GiB; student 2.9 s/note, 18.1 GiB; normalised MSE first layer 0.0026 (teacher) / 0.0066 (student), last layer 0.14-0.18; 0 dead features; ids_sha assertion held in every stage-2 run; Qwen3-4B ties its embeddings (config), Qwen3-14B does not | pass |
| 2. arm 1 | peak 39.4 GiB; 16.1 s/note incl. one 10.7 s retrain vs 7.2 s/note for `train_student.py` vanilla bf16 on the same notes and card; rho median 0.0012 (chosen half 0.0007; the same with ÷500: 0.0122); MCD share of the layer-0 gradient norm 0.15 % (embedding 0.02 %); mcd_none 0; graph (checkpointing) assertion held | pass |
| 3. arm 2 | peak 39.4 GiB; 8.2 s/note; 213-431 event rows per note (median 278); rho median 0.0148; layer-0 gradient share 2.3 % | pass |
| 4. arm 3 | peak 37.7 GiB on the longest note; 31.5 s for it; rho 0.0008; layer-0 gradient share 0.10 %; P1/P2 terms present | pass (rerun) |
| 5. retrain | 4 lookahead notes in 10.7 s (≈ 2.7 s/note) | pass |
| 6. rejected half | 493 of the 493 training notes have a base-student generation | pass |

Corpus n_trace (493 training notes, job 2207757): median 6,000, p10 3,619, p90 9,443; 69 % above 5,000. For the chosen half
the yardstick-to-rho ratio is n_trace / 500 by construction (512-row cap, ÷ n_trace vs ÷ 500): median 12 over the corpus, 17
over the smoke notes.

## 7. Compute (estimates unless a source is named)

| Item | H100-80GB | A100-80GB | Basis |
|---|---|---|---|
| Stage 1, teacher (493 chosen + ≤ 493 rejected forwards of Qwen3-14B; transcoder steps ≈ 0.1 s) | 1.5–2.8 GPU-h | ×≈2 | estimate from the measured ≈ 10 s per trace for a Qwen3-14B teacher-forced pass (`precompute_targets.py`, PLAN/DT-000 §"Teacher targets") |
| Stage 1, student (Qwen3-4B, same sequences) | 0.5–1 | ×≈2 | estimate (≈ ⅓ of the teacher's FLOPs) |
| Arm 1 training, 124 steps | 5–6 | 10–12 | bf16 CoT-KD ≈ 4 h (DT-001 §8, §7.6, AICR) + per-note circuit loop ≈ 1–3 s × 986 + rejected layer-0 pass + one retrain (256 × 2 forwards) ≈ 0.5 h: estimate |
| Arm 2 training | 4.5–5 | 9–10 | as arm 1 without the rejected half; ≤ a few hundred rows: estimate |
| Arm 3 training | 8.5–9.5 | 17–19 | MISTILL alone 3.7–3.9 min/step on one H100 SXM5 = 7.6–8 h (DT-001 §8) + ≈ 1 h: estimate |
| Evaluation (150 test notes) | ≈ 1–2 | ≈ 2–3 | DT-001 §8 (≈ 1.05 h on an H200, 1–2 h on an RTX) |
| Own-heads chain (HD-S + M4) | ≈ 5 | ≈ 7–10 | DT-001 §8 (≈ 5 h on an RTX PRO 6000; HD-S ≈ 3.2 h, M4 ≈ 1.5 h) |
| GPU smoke | 3–4 | 5–6 | estimate |

- **Per cell (training + evaluation + chain), H100:**
  - arm 1 ≈ 12 GPU-h;
  - arm 2 ≈ 11;
  - arm 3 ≈ 16.
- **Pre-registered minimum** (stage 1 + smoke + arm 1 × 3 + arm 2 × 1 + arm 3 × 1): ≈ 70 H100 GPU-h, ≈ 120–140 A100 GPU-h.
- **Conditional seeds** (arm 2 or 3 detected): +22 to +32 H100 GPU-h each.
- **SmolLM3-3B arm 1 × 3 with its stage 1 and smoke:** ≈ +35 (estimate).
- The training step is CPU-bound, as MISTILL's is (DT-001 §8), and MCD adds a per-token Python loop. Before staging, check `lscpu` and a
  one-core loop on the host.
- **MCD's paper reports ≈ 5× SFT compute.** Our estimate for arm 1 is ≈ 1.3× CoT-KD, because the teacher side is precomputed (D4), the
  student is not run twice (D5), and the per-token loop is capped at 512 rows.
- **Memory (estimate):** MCD adds < 3 GB to a cell, as follows. Nothing here is near the 80 GB limit at 52k tokens.
  - the 512 × d slice of the layer-0 input, with the full input freed after the forward;
  - the rejected half's un-checkpointed layer 0 on a ≤ 37k-token prefix, ≈ 1.5–2 GB until backward;
  - four 4,096-feature transcoders and two 4,096² buffers, ≈ 0.3 GB;
  - the per-token 4,096² products, transient.
  - The stage-1 teacher pass holds Qwen3-14B (≈ 30 GB), two layers' MLP I/O for chosen + rejected (≈ 4 GB at 52k + 45k tokens) and a
    transcoder step on ≈ 100k tokens (≈ 5–10 GB).
- **Timeline against 5 Jan:**
  - smoke and lock by 19 Dec;
  - stage 1 and the six minimum cells on one 8-GPU box in ≈ 2 days of wall time (cells in parallel, one GPU each, chains 3 lanes per
    GPU);
  - conditional seeds by 23–27 Dec.

## 8. What each outcome does for the paper (written before any result)

| Result | Meaning | Paper |
|---|---|---|
| Arm 1 not detected over CoT-KD, and MISTILL ahead of it | A pathway-alignment objective from the closest prior work does not install the decision mechanism our instrument reads; MISTILL does | Main-text row next to CoT-KD and MISTILL, plus one sentence. The §2.2 code reading goes to the appendix (what MCD's gradient can reach: layer 0) |
| Arm 1 detected, MISTILL still ahead | MCD moves the mechanism somewhat; supervising the decision heads at the events moves it more | Main-text row; the claim stays "more than", not "only" |
| Arm 1 detected and level with MISTILL (interval of (b) spans 0) | Our instrument does not separate the two objectives on Qwen3-4B | The claim narrows to what MISTILL does that MCD does not (where and which heads: arms 2–3, ablations); stated plainly in the main text |
| Arm 1 task not non-inferior | MCD costs task at our lengths and recipe | Reported, with the effective-weight read (§5.3) so it is not misread as a tuning failure |
| Arm 2 detected | Placing a generic circuit loss at our events already helps: the events carry part of the effect | Supports the "where" half of the claim; appendix with the head-to-head |
| Arm 2 not detected | The events alone do not make a generic loss work | Supports "which heads at the events" |
| Arm 3 adds to MISTILL | The two are complementary | A sentence and a row; future work |
| Arm 3 does not interfere | MISTILL composes with a recent KD add-on | A sentence |
| Arm 3 hurts MISTILL | They conflict (layer-0 embedding pressure) | Appendix |

Every result goes to a fresh reviewer panel before it enters the paper (stamp `icml2027/`, memory: fresh reviewers each round).

## 9. Files

- `third_party/mcd/`: `transcoder_model.py`, `losses.py` (upstream numerical code; one documented public docstring redaction, upstream and derivative sha256 checked at run time),
  upstream `LICENSE` and `NOTICE`. The top-level `NOTICE` names it. `pyproject.toml` excludes `losses.py` from ruff's F821: there is an
  unreachable upstream block after a `return`.
- `scripts/dt013/mcd_adapter.py`: the glue (taps, the streaming transcoder trainer, the cross-layer cache, the per-sequence loss,
  positions, warm-up), each piece with the upstream code it mirrors.
- `scripts/dt013/mcd_stage1.py`: stage 1 (`--side teacher|student`, resumable, `--dry-run`).
- `scripts/dt013/train_mcd.py`: stage 2 (arms vanilla / mech + MCD, resumable, `--dry-run`).
- `scripts/dt013/box_cell.sh`: one KIND per call (stage1_teacher, stage1_student, cotkd_mcd, mcd_events, mech_mcd), then its evaluation
  and chain, on a rented box.
- `scripts/dt013/aicr_cell.sbatch`, `scripts/dt013/aicr_launch.sh`: the same cells on AICR (§10): lock check, config audit, training
  on scratch (resubmits itself at the wall), the finished run dir copied to `artifacts/DT-001/runs/<run>`, then its test evaluation and
  own-heads chain submitted.
- `scripts/dt013/lock_dt013.sh`: the lock (DT-012's pattern, `scripts/dt007/lock.py`). `scripts/dt013/config_diff.py`: the audit (§5.5).
- `scripts/dt013/lambda_cell.sh`, `scripts/dt013/lambda_pullback.sh`: the cells on Lambda boxes and their verified pull-back to AICR
  (amendment 1).
- `scripts/dt013/smoke_pick.py`: the smoke's note choice among trainable notes.
- `tests/test_dt013_mcd.py` (CPU, tiny random-init Qwen3 models, 17 tests) checks:
  - the vendored hashes;
  - that the tap equals upstream's MLP input (recomputed by hand);
  - equality with `AttributionLoss.forward`, including the 512 cap and the denominator;
  - a finite loss and its gradient path (layer 0 only), with and without checkpointing;
  - the short-circuit pass under checkpointing;
  - the transcoder trainer's accumulation;
  - the end-to-end dry run of both position modes, with the retrain;
  - an exact resume;
  - `--only` refusing untrainable ids, and the smoke's note choice;
  - the config audit's allowed and refused differences;
  - the lenmatched scaling and `--config-only`.

## 10. Run log

- 2026-12-16: draft, code and CPU tests (branch `dt013-mcd` of the code repo, based on `dt011-dt012`; not pushed). No GPU work.
- 2026-12-16: GPU smoke on AICR (jobs 2206654, 2207757; ≈ 0.18 B200 GPU-h), results §6.1; the first job's note choice ranked files of
  every split (fixed: `check_only`, `smoke_pick.py`). α by the §5.3 rule (above). Coordinator review of the smoke, D1–D15 and two code
  claims; approved for lock.
- 2026-12-16: lock and launch on AICR, from a bundle clone of the locked commit (`MISTILL_ROOT=/scratch/$USER/dt013_run`, its `repo`
  linking the clone; `MISTILL_DURABLE` = the /work tree): stage 1 (both sides, 493 notes) on b200-batch / b200-devel; arm 1 s0–s2, 1b s0,
  arm 2 s0 and arm 3 s0 on b200-batch after stage 1. Training checkpoints on scratch; finished run dirs (no checkpoint) copied to
  `artifacts/DT-001/runs/<run>`, except the weights: /work was 94 % full (69 GB free), so `final/` and stage 1
  (`artifacts/DT-013/mcd_stage1`) stay on scratch behind symlinks and must be copied to /work or touched within 30 days. Test evaluations on rtx-devel, as the reference cells' (vLLM on a B200 falls back to HF generate,
  `slurm/vllm_env.sh`); own-heads chains (STAGES "hds m4", LANES 3) on b200-batch. Job ids in the code repo's run notes.
- 2026-12-16, amendment 1: AICR stage 1 done (jobs 2208020 / 2208021, 493 notes each side); the stage-2 jobs had not started an hour
  later, so the six training cells moved to Lambda A100-80GB GPUs (`scripts/dt013/lambda_cell.sh`, each box in its own tree
  `~/dt013/mistill` with a box lock written by `lock_dt013.sh`; Qwen3-14B staged as config + tokenizer only, which is all stage 2
  reads of it). Finished run dirs come back to AICR verified by sha256 (`scripts/dt013/lambda_pullback.sh`), which then submits the
  evaluations and chains as above. The matching AICR jobs are cancelled once the Lambda cells are verified training.

- 2026-12-19: READ (AICR cpu job 2262063). Reader `scripts/dt013/read_dt013.py` @ 0b1cd96 (committed before the read); read lock
  `$A/DT-013/READ_LOCK.json` sha256 3d2415f1… (8 code, 11,525 inputs); output `$A/DT-013/RESULT.{json,md}`. Guards (§5.5) all pass.
  Arm 1: CoT-KD + MCD − CoT-KD −0.0034 [−0.0061, −0.0009] (not installed); MISTILL − (CoT-KD + MCD) +0.0349 [0.0224, 0.0476], every
  pair > 0 (MISTILL ahead); task non-inferior (+0.0075 [−0.0042, 0.0189]). Lenmatched s0 −0.0066 [−0.0106, −0.0028]. Arm 2: −0.0060
  [−0.0104, −0.0020], not detected (seed 0 only). Arm 3: MISTILL + MCD − MISTILL −0.0466 [−0.0532, −0.0396]: does not add and interferes
  (point < −0.02); task vs MISTILL +0.0044 [−0.0199, 0.0268].
