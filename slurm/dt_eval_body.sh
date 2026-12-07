#!/bin/bash
# One evaluation run (env-driven; see dt_eval.sbatch). Shared by dt_eval.sbatch and dt_pack.sbatch.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true; export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"    # ignored by vLLM 0.29, pins nothing: evaluate on rtx-devel only (slurm/vllm_env.sh)
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID.${CUDA_VISIBLE_DEVICES:-0}" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID.${CUDA_VISIBLE_DEVICES:-0}"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"   # per-job caches: NFS stale-handle race (858543)
cd "$PROJ/repo"
# OUT_ROOT / M1_SPLIT are additive with DT-000 defaults, so a queued job is unaffected.
# DT-001 evaluates the lambda grid on the VAL set (SRC_DATA=tr006k SRC_RUN=TR-007, whose
# manifest rows carry no "split" field and therefore match any --split), and needs M1 there
# because the pre-registered tie-break is M1 P2C -- hence M1 no longer keys off SPLIT=test.
OUT="$DURABLE/artifacts/${OUT_ROOT:-DT-000}/eval/${RUN_NAME:?}"
MP="${MODEL_PATH:?}"; [[ "$MP" = /* ]] || MP="$DURABLE/models/$MP"
python scripts/eval_student.py --model "$MP" --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" \
  --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" --split "${SPLIT:-test}" \
  --csv "$DURABLE/data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv" \
  --out "$OUT" ${THINKING:+--thinking} \
  --max-new-tokens "${MAX_NEW:-16384}" --batch "${BATCH:-4}" --stop-after "${STOP_AFTER:-13500}" ${LIMIT:+--limit "$LIMIT"} \
  --yarn-factor "${YARN_FACTOR:-1.0}" --seed "${EVAL_SEED:-0}" \
  ${NO_VLLM:+} $( [ -z "${NO_VLLM:-}" ] && echo --vllm-python "$DURABLE/envs/opd/bin/python" )
# LAS_SIM (additive; DT-002): the simulator dir, absolute or relative to artifacts/; default = DT-000's simulator
# (trained on Qwen3-14B's traces), which every DT-000 / DT-001 evaluation scored against.
LS="${LAS_SIM:-DT-000/las_sim/final}"; [[ "$LS" = /* ]] || LS="$DURABLE/artifacts/$LS"
if [ "${SPLIT:-test}" = "test" ] && [ -f "$LS/config.json" ] && [ ! -f "$OUT/las.json" ]; then
  python scripts/las_simulator.py score --sim "$LS" --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" \
    --generations "$OUT/generations" --out "$OUT/las.json" ${LIMIT:+--limit "$LIMIT"}
fi
if { [ "${SPLIT:-test}" = "test" ] || [ -n "${FORCE_M1:-}" ]; } && [ -z "${NO_M1:-}" ]; then
  python scripts/eval_mechanism.py --model "$MP" --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" \
    --split "${SPLIT:-test}" --out "$OUT" --event-mode "${EVENT_MODE:-char}" --yarn-factor "${YARN_FACTOR:-1.0}" ${LIMIT:+--limit "$LIMIT"}
fi
