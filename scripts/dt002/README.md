# DT-002 (second-teacher distillation, QwQ-32B → Qwen3-4B) launchers and readers

The campaign plan is `PLAN/DT-002-QWQ.md` (readings and decisions D1–D9 fixed 2026-10-12); the paper-facing account is
`WALKTHROUGH/DISTILLATION-QWQ.md`. Each launcher is a copy of its DT-001 counterpart with the teacher-specific sources
set through environment variables (defaults = DT-002's names), so DT-001's launchers are untouched; the few in-place
edits in `slurm/` and `scripts/` are additive with DT-001's defaults. Every script writes under
`$MISTILL_DURABLE/artifacts/` on AICR; CPU steps run under `srun -p cpu`.

Status: 🟡 = written (2026-10-12), ✅ = run end to end, ⬜ = planned. Also here: `smoke_cpu.py` (§6.1 items 1–2, ✅),
`lambda_tr009.sh` (the TR-009 chain on a rented box: smoke → D3 gate → corpus → val; ✅ Lambda 2×H100, 2026-10-12), `tr009_vllm.sbatch`
(the Slurm form), `dt002_smoke_b200.sbatch` (items 3 HF half, 4, 5 on one B200; ✅), `dt002_smoke_eval.sbatch` (item 6; ✅). Every launcher below ran end to end except the `mechS` arm (not submitted: the D1′ gate failed, PLAN §6.3).

- `make_model_dir.sh` — ✅ builds `$DURABLE/models/QwQ-32B-dt002/` (symlinks to every file of `models/QwQ-32B` plus a
  copied `tokenizer_config.json` whose chat template omits the trailing `<think>\n`; PLAN D8); idempotent; verifies the
  14 weight shards resolve.
- `tr009_traces.sh` — 🟡 (superseded in practice by `lambda_tr009.sh` on the box and `tr009_explorer_dp.sbatch`
  / single-GPU jobs on Explorer, which generated TR-009 / TR-009v) Stage 1b: TR-009 (`dtk`) and TR-009v (`tr006k`) through `scripts/vllm_generate.py
  --tensor-parallel N` (paper decoding, YaRN ×4, per-example seed; resume-safe) on `rtx-devel` or a Lambda box; the HF
  shards (`slurm/tr006_mimic_traces.sbatch`, `MODEL_NAME=QwQ-32B`) as the slow path.
- `tr009_pack.py` — ✅ (synthetic run reproduced TR-008's records) generations + `gen_meta.jsonl` → `examples/<ex>/{trace.txt, record.json}` with `answer_valid`,
  `think_closed`, `degenerate`, `pred`, `n_gen_tokens`, `hit_token_cap`, computed by `pilot_teacher_mimic.py`'s parse
  functions.
- `tr009_normalize.py` — ✅ idempotent: prepends `<think>\n` to every `trace.txt` that lacks it (raw kept as
  `trace.raw.txt`); writes `NORMALIZED.json`; downstream launchers gate on it.
- `tr009_read.py` — ✅ the trace readout (`READOUT.json`): closure, cap hits, degenerate, trainable count, length
  p50 / p90 / max, minutes per note, QwQ's test micro-F1 (the `read_dt.py --teacher-f1` value), events per phase vs
  TR-008 (reuses `scripts/rebuttal/s2c_smoke_events.py`); the D3 cap gate on the first 50 corpus notes.
- `dt002_targets.sh` — ✅ (Explorer 11021707/8 + resumes, 2026-10-12/13; D1′ 11067938/9 with `HD_RUN=HD-QWQ-short LOCUS_HD=REBUTTAL/S2-C/HD-QWQ TGT_SUFFIX=_short`) Stage 1c: `slurm/dt_targets.sbatch` and `slurm/dt_targets_mech.sbatch` with
  `MODEL_NAME=QwQ-32B-dt002 SRC_DATA=dtk SRC_RUN=TR-009 OUT_NAME=DT-002 HD_RUN=REBUTTAL/S2-C/HD-QWQ K=40 TAU_SCALE=1.0
  WINDOW=8 EVENT_MODE=char YARN_FACTOR=4.0`; asserts the model dir's template and `NORMALIZED.json`.
- `check_targets_self.py` — ✅ (PASS on 350 mech + 489 logit files, 2026-10-13) loads `DT-002/targets_mech_dtk/*.mech.pt`, asserts the mech loss is < 1e-6 when the
  student's pooled attention equals the teacher's, and `mech_config.json` says 64 layers × 40 heads.
- `dt002_las_train.sbatch` — ✅ (Explorer 11022215, 2026-10-12) the LAS simulator (Qwen3-1.7B) on TR-009 → `DT-002/las_sim` (PLAN D6).
- `dt002_hds_base.sh` — ✅ (AICR 1306047/8 → 1306049, 2026-10-12) the base student's pool on TR-009v → `HD-S-Qwen3-4B-qwq` (copy of `slurm/hds_chain.sh` with
  `SRC_DATA` / `SRC_RUN` / `OUT_NAME` from the environment).
- `dt002_grid.sh` — ✅ (AICR `rtx-devel`, 2026-10-13; the `mechS` arm was never submitted: D1′ gate FAIL) Stage 2: both arms (`mech_qwq`, `vanilla_bf16_qwq`) and the base eval under `DT-002` (copy of
  `slurm/dt001_grid.sh`; `TARGETS_ROOT=DT-002 SRC_RUN=TR-009 KL_MODE=<D7> EVENT_MODE=char`, eval sources TR-009 / `dtk`,
  `LAS_SIM=DT-002/las_sim/final`).
- `dt002_chain.sh` + `dt002_s6_arm.sbatch` — ✅ (AICR `rtx-devel` 1315900–1315902, 2026-10-13) Stage 3: HD-S on TR-009v, `M6q-` knock-in on TR-009's test traces,
  M2 / M3 (copies of `slurm/lambda_dt001_chain.sh` / `slurm/dt001_s6_arm.sbatch`: base → `HD-S-Qwen3-4B-qwq`,
  checkpoints under `DT-002/runs`, prefix `M6q-`); one script serves a rented box and a Slurm allocation.
- `lambda_setup.sh` (on a box), `stage_box.sh` / `pull_box.sh` (on AICR, containment-verified, pulls into
  `DT-002/_box/<tag>/`), `lambda_launch_loop.sh` (on the Mac: launch the first type with stock, every 90 s) — 🟡 the
  rented-box kit for student-side jobs; `dt002_grid.sh LOCAL=1` runs the pair on a box with the cluster's env.
- `target_stats.py` — ✅ the mech-target component statistics (region mass, margin contribution, interaction target, attention
  entropy, pool concentration) that diagnosed the seed-0 branch B; `--gate` applies the pre-registered D1′ thresholds.
- `dt002_hdqwq_short.sh` — ✅ (Explorer 11056090–3 → 11056095, 2026-10-13/14) add-on D1′ (PLAN §6.3; closed at its gate, FAIL): QwQ-32B's attribution on TR-009v through
  `QwQ-32B-dt002` as single-H200 shard jobs + the contrast readout → `HD-QWQ-short/`.
- `read_dt002.sh` — ✅ (`DT-002/READ_DT002_stage{2,3_primary,3_readside}.md`) the reads: `read_dt.py` over `DT-002/eval` with `--reference vanilla_bf16_qwq --teacher-f1
  <READOUT>`, `read_m4.py --prefix M6q- --teacher artifacts/REBUTTAL/S2-C/HD-QWQ`, `m4_paired.py --prefix M6q-
  --cluster-notes`.
- `../paper_numbers_dt002.py` — **not planned** (user decision 2026-10-14: DT-002 stays out of the paper and the responses;
  neither this script nor a `paper_numbers.py` hook exists — corrected 2026-10-23 during the DT-004 B0 audit). The records
  stay in `PLAN/DT-002-QWQ.md` (§7, §9), `WALKTHROUGH/DISTILLATION-QWQ.md` and `artifacts/DT-002/` on both clusters.

In-place edits (additive, DT-001 defaults unchanged): `slurm/dt_train_body.sh` (`TARGETS_ROOT`), `slurm/dt_eval_body.sh`
(`LAS_SIM`), `scripts/vllm_generate.py` (`--tensor-parallel`), `scripts/las_simulator.py` (`rationale_of` guard),
`scripts/precompute_targets.py` (`--row-chunk`), `scripts/paper_numbers.py` (`ARM_TOK` entries, `Evals(roots=…)`; no DT-002 hook).
