# Programming pilot lock — written 2026-10-28T08:14:38-0400 (code `332216a`), before any comparative training

**Objective as implemented.** CoT-KD: cross-entropy on the teacher's KodCode traces plus the top-32 KL to the teacher. MISTILL: the same
plus λ = 0.01 × (attention + interaction terms; `--terms attn,inter --write-norm znote`) at the teacher's **first-mention events of the
P2 phase, which comprises both P2 and P2C events** (`phase_of`: P2 → P2, P2C → P2; `--phases p2`); each event uses its kind's pool
(`pool_of`: P2 → the P2 pool, P2C → the P2C pool). It is not P2C-only supervision. Teacher targets: the teacher's r1 first-mention top-40 per
kind (gate 1's `bigcodebench_tci_r1/HD-rank-b02`), softmax weights τ = 1.0. Student pools: the untrained Qwen3-4B's own r1 first-mention
ranking (`pilot/eval/base/HD-rank-b02`), top-40 per kind, the same weighting (`pools/mistill_hd.json`). Random-head arm: the same targets and
flags; its pool is the MISTILL pool's weight profile on heads drawn once (seed 0) from the student's whole ranking, frozen across seeds
(`pools/randheads_pool0.json`); **overlap with the MISTILL pool: {'P2': 0, 'P2C': 2}** (heads per kind). One random pool: a configuration comparison, not
superiority over random pools in general.

**Data.** `kodcode/train2k` (2,000 items; KodCode-V1 revision 97d81f06, CC BY-NC; the declared eligibility rule, Stage A overlap < 0.5;
seed 20261029; manifest sha256 `5b377e53d844…`), the shared teacher traces
`TR-train2k`; actual r1 first-mention yield: P2C in 1095 items, P2 in 1759; **233 of 1991 usable items carry no
first-mention event and train on L_CoT only, in every arm** (`no_events.json`); targets 1991 logit and 1760 mech files.

**Recipe.** Full fine-tune of Qwen3-4B, bf16 params, AdamW, lr 1e-5, warmup 0.05 then cosine, global batch 8, 2 epochs = 500 updates,
weight decay 0, clip 1.0, thinking on; `final/` is the model of record. Arms CoT-KD / MISTILL / random-head × seeds 0 / 1; a seed fixes
the data order in every arm (paired). Exact-resume segments where the attention arms' in-process memory growth requires them.

**Evaluation.** Each model (6 trained + the untrained base): its own r1 first-mention ranking on the `b0` + `b2` view (inputs without a
NULL baseline left out, counted), knock-in / necessity on `b1` at k = 40 (primary) and 29 (sensitivity) against count-matched random and
bottom heads; M1 margins on `b1`; native generations on `b0` + `b1` + `b2` (180 tasks), pass@1 in the AICR sandbox.

**Analysis (frozen; one route).** Primary contrast: MISTILL − CoT-KD own-heads P2C recovery at k = 40 — per input the mean over its
evaluable events; per input the average over the two seed pairs of the MISTILL − CoT-KD difference; the median over inputs. **The sign
test is the primary test**, the Wilcoxon signed-rank supporting, the bootstrap mean [95%] a separate summary. Common support: inputs
evaluable in both arms of both seed pairs (its size reported); each seed pair's paired comparison reported separately. Random-head vs
CoT-KD and MISTILL vs random-head on their declared supports, with a three-arm intersection sensitivity; resampling keeps arms and seed
pairs together and respects near-duplicate groups; with two seeds the intervals are conditional on these runs. Coverage, raw margins and
seed-specific results beside the normalised recovery; pass@1 as paired changes with intervals, no non-inferiority claim. The route is
code: `scripts/dt005/pilot_compare.py`, hashed here with the evaluation pipeline (19 files in `code_sha256`); it refuses to run if any
differs from this lock or before the author's `pilot/THRESHOLDS.json` exists.

**Hardware / software.** All six runs on one device type: NVIDIA_H200; torch / transformers as recorded in the runs' `config.json`
({'torch': '2.11.0+cu128'}). **Exact-resume test on this device:**
MISTILL PASS, random-head PASS (`reliability/NVIDIA_H200/RESUME_CHECK_*.md`).

**Decision thresholds (gate 5) — to be fixed by the author before any pilot outcome is read.** Proposed (2026-10-28): meaningful = the
seed-averaged median MISTILL − CoT-KD gain at k = 40 ≥ +0.03 with both seed pairs positive, and MISTILL − random-head ≥ +0.015 with both
seed pairs positive; acceptable = the paired pass@1 change MISTILL − CoT-KD ≥ −0.03 (≈ 5 of 180 tasks). Significance alone does not decide.


**Amendment 1 (2026-10-28T13:43:06-0400, before any pilot outcome was read; decided by the author, applied by the assistant).** `scripts/dt005/pilot_compare.py`: `passed()` counted a run's pass@1 as available once any task had a sandbox result and scored every other task 0, so pending scoring could become failures. It now requires a terminal sandbox outcome (`gold.status` and `gold.passed`) for every expected task of every run; otherwise the pass@1 gate is not computed and the output names the pending runs. An invalid answer is executed as an empty program and still ends as a failure. Nothing else changed: the other 18 code hashes and the 8 artifact hashes were re-verified. sha256 `f74c920304b1…` → `e9c350668c44…` (commit `a2fd9b2`); the original lock is kept as `ARTIFACTS.lock.v1.json`. The thresholds were fixed by the author at 2026-10-28T13:37:55-0400 (`THRESHOLDS.json`, sha256 `ef2f8f18d867…`), as pilot advancement thresholds, not confirmation of efficacy or noninferiority.
