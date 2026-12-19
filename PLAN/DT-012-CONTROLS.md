# DT-012-CONTROLS: the precision, seed, interaction-only and target controls

Status: **DRAFT pre-registration, 2026-12-15.** Written after the author's go (2026-12-15: all six follow-ups) and before any DT-012
training. Each part becomes binding when its lock is written, before its first output. Changes after a lock are dated, numbered
amendments, made before the outputs they affect.

## 1. Why

The open questions about the distillation half:

- **The SmolLM3-3B headline is bf16 only.** In that regime the student answers validly on a minority of notes, and no fp32 MISTILL run
  exists (Part P).
- **The SmolLM3-3B bf16 CoT-KD reference has one seed** (Part S).
- **The interaction term alone kept most of the Qwen3-4B gain at no detected task cost, on one seed** (Part I).
- **The teacher-pool control (DT-009) changed the target's region mass and its write signal together.** A target that keeps the ranked
  target's coarse statistics but uses no characterization was never tried (Part T; its design is §5, locked separately once the
  target builders exist).

Every training uses the DT-001 recipe unchanged (`slurm/dt_train_body.sh`: 493 notes, 2 epochs, global batch 8, lr 1e-5, the teacher's
top-k targets `DT-000/targets_dtk`, the mech targets `DT-001/targets_mech_dtk`). Every trained cell then runs the DT-001 §6 chain
unchanged:

- HD-S on the 100 validation traces;
- M4 own-heads knock-in at k 8 and 40 on the 150 test notes (`slurm/lambda_dt001_chain.sh`, STAGES "hds m4");
- the test evaluation (`eval_student.py`, vLLM, the eval's decoding).

## 2. Part P: fp32 SmolLM3-3B MISTILL

1. **λ selection.**
   - Grid: λ_P1 = λ_P2 ∈ {0.003, 0.01, 0.03, 0.1}, seed 0, fp32 master weights (no `--bf16-params`).
   - Otherwise SmolLM3-3B MISTILL as in DT-001: `--terms attn,inter --write-norm znote --probe-mode answer`, k 40, τ 1.0,
     `KL_MODE=uld`, `YARN 1.0`, thinking. The locus sets as the bf16 reference cell's dumped config.
   - Each grid cell is evaluated on the 100 validation notes. The rule is W1.2's: the highest validation micro-F1 wins; cells within
     0.004 are tied; a tie goes to the higher M1 P2C fraction positive, then the smaller λ
     (`scripts/select_lambda.py --family mech_fp32 --student SmolLM3-3B`).
   - A winner on the grid's edge is reported as such. It does not extend the grid unless the author decides so.
2. **Cells:**
   - fp32 MISTILL at λ*, seeds 0 (the grid cell), 1 and 2;
   - fp32 CoT-KD seed 2. Seeds 0 and 1 exist: s0 in DT-000, s1 in DT-001.
3. **PRIMARY:** fp32 MISTILL − fp32 CoT-KD, own-heads normalized P2C recovery at k 40.
   - Three seed-matched pairs, by `m4_paired.py` with `--cluster-notes`: the paper's note-clustered statistic and interval.
   - **Detected** = interval above 0.
   - **MEANINGFUL** = detected AND point ≥ +0.10 AND every seed pair's point > 0.
4. **Task, beside the primary:**
   - fp32 MISTILL − fp32 CoT-KD micro-F1, per-note bootstrap.
   - **Non-inferior** = the lower 95% bound above −0.02, the margin used for MuSiQue-Ans.
   - Valid-answer rate reported for both arms.
5. **Secondaries:** k 8; P2 recovery; M1; the own-trace read if the arms close their reasoning on ≥ 50% of notes.

## 3. Part S: SmolLM3-3B bf16 CoT-KD seeds 1 and 2

- The `vanilla_bf16` recipe: the DT-000 vanilla command plus `--bf16-params`, rebuilt from `SmolLM3-3B__vanilla_bf16__s0/config.json`
  with only the seed changed.
- Chain and evaluation as §1.
- **Reported:** the three-seed bf16 MISTILL − bf16 CoT-KD contrast at k 40 and k 8 (seed-matched pairs, note-clustered), replacing the
  single-seed comparison. The paper reports whatever it is.

## 4. Part I: interaction-only MISTILL

- **Cells:**
  - Qwen3-4B bf16 `mech_interonly_t1` seeds 1 and 2 (s0 exists), rebuilt from s0's dumped config with only the seed changed;
  - SmolLM3-3B bf16 interaction-only seeds 0, 1 and 2 (`--terms inter`, λ 0.1 / 0.1, otherwise the SmolLM3-3B MISTILL recipe).
- **Readings (each student; three seeds):**
  - interaction-only − bf16 CoT-KD and interaction-only − MISTILL, own-heads P2C at k 40 and 8, note-clustered over seed pairs;
  - task micro-F1, interaction-only − MISTILL, per-note bootstrap.
- **"Interaction-only keeps the gain without the task cost" is supported** if:
  - interaction-only − CoT-KD has its interval above 0 on that student;
  - interaction-only − MISTILL at k 40 is above −0.02 in point;
  - interaction-only − MISTILL micro-F1 has its lower bound above −0.02.

  Otherwise it is reported as not supported.

## 5. Part T: targets that need no characterization (design here; locked when the builders exist)

- Student: SmolLM3-3B bf16 (the student where head identity matters), the MISTILL recipe with `--mech-targets` replaced; two seeds each.
- **T-even:** a teacher-free target.
  - At each event row, put the ranked target's median region mass (0.457) evenly over the row's region buckets, and spread the rest
    evenly over the other buckets.
  - The interaction term's contribution signal is kept from the ranked target. The cell tests the attention target's source.
- **T-shuffle:** the ranked teacher target, with p, m and c permuted among same-kind event rows within a note. It keeps the teacher's
  statistics and breaks the event ↔ target link; the per-event buckets are recomputed for the receiving row.
- **T-attn:** teacher heads chosen by their attention mass on the decision region at the events (a descriptive ranking, no patching),
  with the ranked weight profile.
- **T-equal:** the ranked top-40 teacher heads with equal weights.
- **RandHeads-L:** layer-matched random student heads (`resample_pool` restricted to the ranked pool's layers; a new mode, so old pools
  still reproduce), on both students.
- **Readings, fixed now, per variant:** the share of MISTILL's gain over bf16 CoT-KD it recovers, on own-heads P2C k 40.
  - ≤ 30% on both seeds and below every MISTILL seed → the characterization's contribution is supported for that ingredient.
  - ≥ 80% → it is not needed for that ingredient.
  - Between → partial.
- Before training, each set passes DT-009's divergence guard against the ranked set (`target_divergence.py`, median KL ≥ 0.05 nats),
  except T-equal, whose divergence is reported.

## 6. What each outcome does for the paper (score tracking)

The round-0 panel's objections are the yardstick (stamp `icml2027/reviews/round0/SYNTHESIS.md`). This table is written before any
result, so no outcome can be reframed after the fact. Each result is then shown to a fresh reviewer panel (Northeastern account) before
it enters the paper.

| Part | Objection it answers (round 0) | If it holds | If it fails |
|---|---|---|---|
| P: fp32 SmolLM3-3B | The headline student is bf16 only and valid on a minority of notes (R1, R2, R4) | The head-identity result holds at full precision on a working student; the main-text claim widens | The SmolLM3-3B claim is stated as a bf16 result; the precision dependence is reported in the appendix, the abstract narrows |
| S: bf16 CoT-KD seeds | A single-seed reference (R4) | The three-seed contrast replaces the one-seed one | The paper reports the three-seed contrast, whatever it is |
| I: interaction-only | Task cost; which term carries the gain (R3's lead) | A cheaper variant with no task cost becomes the recommended recipe and gets a main-text sentence | Reported as not supported in the appendix |
| T: cheap targets | "Any attention prior does this" (R4) | The characterization is shown to be needed, ingredient by ingredient | The ingredient that is not needed is named; the claim narrows to what is |

## 7. Hardware, order, budget

- AICR's queues are saturated, so the cells run on Lambda boxes (the author's standing go, 2026-12-15). Two 8× A100-SXM4-80GB boxes
  (AMD EPYC 7J13, 240 CPUs each); no H100 node had capacity at launch.
  - Box A, the λ grid (Part P): four fp32 SmolLM3-3B MISTILL cells, two GPUs each (`--student-devices 2`; fp32 SmolLM3-3B vanilla peaked
    at 66.7 GiB on one card, and MISTILL adds the capture). Each cell's val evaluation follows its training. Then λ* seeds 1 and 2, the
    winner's test evaluation and the three chains.
  - Box B, one GPU per cell: fp32 SmolLM3-3B CoT-KD s2; bf16 SmolLM3-3B CoT-KD s1 and s2 (38 GiB measured for bf16 MISTILL); Qwen3-4B
    interaction-only s1 and s2 (Qwen3-4B bf16 two-phase arms measured 50–64 GiB on 80 GB H100s); SmolLM3-3B interaction-only s0–s2.
    Each cell runs its test evaluation, then its chain.
  - Chains: 3 lanes on one 80 GB GPU. Evaluations: vLLM 0.29 (`requirements.lock.opd.cu129.txt`), on the box, with `ninja` on the
    PATH. A log line "falling back to HF generate" fails the evaluation (playbook rules 43, 65).
- **Hardware is a disclosed difference.** The reference cells trained and evaluated on H100, B200 and RTX PRO 6000 cards. Every
  comparison in §2–§4 pairs a new cell with references, so the paper reports the hardware per cell. vLLM's decoding can differ across
  cards; the own-heads reads (HF, teacher-forced) carry the primaries.
- **Config audit (before any read):** each new cell's dumped `config.json` is diffed against its reference cell's (named in
  `scripts/dt012/box_cell.sh`). Only the seed, λ, precision, terms and the machine paths may differ (playbook rule 41).
- Every artifact is pulled back to AICR and verified by count and bytes; boxes are torn down after.
- **Order:** P's grid, S and I first (no new code). T after its builders and their smoke.
- **Estimate:** 14 training cells in Parts P, S and I; Part T adds ≈ 12. At A100 speed this is ≈ 2× the H100 time: ≈ 20–30 h of wall
  time per box for P, S and I.

## 8. Run log

- 2026-12-15: draft written. Recipe check against the dumped configs:
  - SmolLM3-3B fp32 CoT-KD s0 / s1 lack `--thinking`. DT-001 recorded on 2026-09-24 that the flag is nominal for this student (the
    rendered prompt is byte-identical), so s2 is trained as s1 was.
  - `--teacher` is read only by the feature-KD and DistiLLM-2 arms; the KL targets are precomputed, so the boxes hold the teacher's
    tokenizer files only.
- 2026-12-15 ≈ 20:10 UTC: boxes A (129.80.79.249) and B (147.224.177.179) launched. Code = `git archive` of the public clone's local
  branch `dt011-dt012` (not pushed); the commit each box runs is in its `SOURCE_REV` and its lock.
- 2026-12-19 ≈ 06:00 UTC: Parts P, S and I read. Reader `scripts/dt012/read_psi.py` committed at 661b877 before the read (its
  message lists the interpretation choices). Config audit first: every arm's dumped config matches its name (precision,
  λ_P1/λ_P2, terms, seed); fp32 CoT-KD has thinking=False (nominal for SmolLM3-3B, entry of 2026-12-15). AICR cpu job 2264067
  (env dt005_cpu, code = `git archive` 661b877 in ~/read_psi_repo); read lock `$A/DT-012/PSI_READ_LOCK.json` (8 code files,
  27,893 inputs; sha256 1df7b12e…); output `$A/DT-012/PSI_RESULT.{json,md}`. Readings, P2C k 40 own heads, note-clustered:
  - **P (fp32, λ* 0.001):** MISTILL − CoT-KD +0.036 [+0.023, +0.049], seed pairs +0.045 / +0.032 / +0.030 → DETECTED, not
    MEANINGFUL (point below +0.10). Task +0.009 [−0.008, +0.024] → non-inferior. k 8 +0.118 [+0.104, +0.132]; P2 +0.008
    [+0.003, +0.012]. Valid-answer rate 0.57–0.63 (MISTILL), 0.50–0.61 (CoT-KD).
  - Beside, λ 0.003 (pre-extension pick): +0.064 [+0.047, +0.081], task +0.008 [−0.007, +0.022]; same labels.
  - **S (bf16, three seeds):** MISTILL − CoT-KD +0.283 [+0.245, +0.322] (pairs +0.288 / +0.286 / +0.274); k 8 +0.007
    [−0.015, +0.030]; task −0.006 [−0.016, +0.004]. Equals Part T's precondition (same cells).
  - **I, SmolLM3-3B: NOT SUPPORTED** (interaction-only − CoT-KD +0.009 [−0.000, +0.018]; − MISTILL −0.274; task − MISTILL
    +0.005 [−0.006, +0.015]). **I, Qwen3-4B: SUPPORTED** (− CoT-KD +0.025 [+0.013, +0.037]; − MISTILL −0.007; task
    −0.002 [−0.015, +0.011]).
  - Not run: M1 and the own-trace read (§2.5 secondaries).
