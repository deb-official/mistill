# DT-012 Part T run notes (NOT locked; `PLAN/DT-012-T.md` is the locked plan, its §8 the pre-lock run log)

## Lock
- `~/dt012t/mistill/artifacts/DT-012/LOCK_T.json` on dt012t-C (Lambda 8× B200, 203.0.113.10, id 847d3a5f882145e998f7f111a73eddf0,
  USD (withheld)/h, launched 2026-12-16 ≈ 17:35 UTC), written 2026-12-16T18:31:59 (box clock, UTC) from code 45f4c91 (git archive; SOURCE_REV):
  101 code files, 28 inputs. **sha256 cc40c6af961c5ad49a9ed0b50ce27d79737d5d860d7c0a7fee7d5550e9cc0d6b.**
- Builders used for the sets: the 21c0c6d archive; `build_t_targets.py`, `t_teacher_pass.py` and `src/` are byte-identical in 45f4c91
  (checked before the lock).
- Set contents (`cd <dir> && ls | sort | xargs sha256sum | sha256sum`; 493 notes each; also `artifacts/DT-012/SETS_SHA256.txt` on
  the box):

```
targets_mech_dtk_teven b64a0a7af31cd4713e36760286dad934dab74603f281f42f780493739d189e7a 493
targets_mech_dtk_tshuf 12366683509d1438483e69f39916944c887455ff17f6101024c5b74b22d9574b 493
targets_mech_dtk_tconst 13baa85bc3c91ab82780f7ec715a93b96526ed1b7cb54e65355de9625177602a 493
targets_mech_dtk_tattn_sp a62ff1ad43cfa34f85c56408400ca240bb9aeab526b5b98372907fced447c9f2 493
targets_mech_dtk_tequal_sp 4dca0a7311ca1123500e6cb47de846baf1bb0e29c87a26584b1bc036c95c8d70 493
targets_mech_dtk_tattn_attn_sp a989738ea66d1dc2e2a08fddb4e7d32e1e917d19b8f62a688c894c6e2c7b39b0 493
targets_mech_dtk_tequal_attn_sp cb42ee000917d318676a248e80c5462065af4f95838f5faf9da48f13a8aa5915 493
```

## Step-5 training smokes (after the lock; `OUT_ROOT_T=DT-012/smoke_train`, killed after step 5; seed 0, B200)
| Cell | GPU sharing | step-5 elapsed (s) | CE | KL | P1_attn | P2_attn | P2_inter | peak GiB |
|---|---|---|---|---|---|---|---|---|
| reference SmolLM3-3B__mech__s0 (H100) | alone | 589 | 0.6676 | 0.2451 | 0.749 | 0.986 | 1.511 | 38.38 |
| T-const SmolLM3-3B | alone | 686 | 0.6706 | 0.2473 | 2.734 | 2.250 | 0.263 | 38.38 |
| T-even SmolLM3-3B | with a Qwen cell | 736 | 0.6709 | 0.2475 | 3.166 | 2.197 | 0.728 | 38.38 |
| reference Qwen3-4B__mech__s0 | alone | 1047 | 0.5600 | 0.2837 | 1.046 | 0.566 | 0.882 | 50.33 |
| RandHeads-L Qwen3-4B (pool file: 13/12/15/13 layers) | alone | 961 | 0.5598 | 0.2831 | 2.110 | 0.692 | 0.950 | 50.29 |
| T-shuffle Qwen3-4B | with a SmolLM3 cell | 1015 | 0.5605 | 0.2841 | 1.317 | 1.518 | 0.932 | 50.29 |

CE / KL equal the references' within 0.003 (hardware and four mech-weighted updates); the attention terms are larger and the
interaction terms differ as each variant predicts. Sharing a B200 between two cells cost ≈ 6 %; the step is CPU-bound (GPU
utilisation mostly 0 %, ≈ 5–7 cores per process), so the 36 cells run as 24 workers, 3 per B200 (≤ 151 GB per card).

## Launch
- 2026-12-16 18:51 UTC: 24 workers (`box_queue_t.sh`, 3 per GPU, queue `queue_C.txt`: seed 0 of every cell, then seed 1,
  then seed 2; Qwen3-4B first within a seed); training only (EVAL=none CHAIN=0).
- AICR pull-back: job 2217344 (`lambda_pullback_t.sh`, MISTILL_ROOT=/scratch/$USER/dt012t_aicr with repo = 45f4c91);
  per cell: sha256-verified copy to scratch, run dir to `/work/.../artifacts/DT-001/runs/<run>` with `final` → scratch, then the
  test evaluation (rtx-devel ×2) and the chain (b200-batch). Scratch purges at 30 days by mtime: the weights pulled on day d
  must be copied to /work or touched before d + 30 (first pulls ≈ 2026-12-17 → by 2027-01-15).
- Step 5 of the 24 packed cells (3 per B200): elapsed SmolLM3-3B 1,070–1,166 s, Qwen3-4B 1,485–1,609 s (≈ 1.6× a cell alone; ≈ 1.9×
  the throughput of one cell per card); peak 38.4–39.2 / 50.3–51.5 GiB per cell, ≤ 159 GB per card; load ≈ 263 on 208 cores.
  Seed-0 CE / KL equal the references' step 5 within 0.003 for every variant.
- B200 pace: alone ≈ 137 s/step (SmolLM3-3B) and ≈ 192 s/step (Qwen3-4B) (step-5 elapsed / 5, start-up included); packed ≈ 220 and
  ≈ 310 s/step. 124 steps per cell: seeds 0–1 finish ≈ 02:30 UTC (SmolLM3-3B) and ≈ 05:40 UTC (Qwen3-4B) on 2026-12-17; seed 2
  starts as SmolLM3-3B workers free and finishes ≈ 08:30–12:00 UTC 2026-12-17. Projected box time ≈ 19 h from launch
  (≈ USD (withheld) at USD (withheld)/h), plus the last pull-back.

## Read (2026-12-19, AICR cpu job 2262063)
- Reader `scripts/dt012/read_t.py` @ b1a860f (committed before the read); read lock `$A/DT-012/T_READ_LOCK.json` sha256 72f7a283… (8 code,
  46,053 inputs); output `$A/DT-012/T_RESULT.{json,md}` (env dt005_cpu). Evaluations: AICR primary, Lambda replicate (mistill 069c8bf).
- Preconditions met on both students (MISTILL − CoT-KD, P2C k40, note-clustered): SmolLM3-3B +0.283 [0.245, 0.322]; Qwen3-4B +0.032 [0.019, 0.044].
- Readings (§3): SmolLM3-3B — T-even, T-const, T-shuffle, T-equal supported; T-attn NOT NEEDED (above MISTILL on all 9 pairs,
  +0.060 [0.027, 0.093]); RandHeads-L partial. Qwen3-4B — T-even, T-const, T-attn, T-equal, RandHeads-L supported; T-shuffle NOT
  NEEDED (level with MISTILL, +0.002 [−0.009, 0.013], none of 9 pairs below).
