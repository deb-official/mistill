#!/bin/bash
#SBATCH --job-name=dtopdc
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --array=1-2%1
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §2 on-policy distillation, ONE GPU: the vLLM rollout engine runs inside the trainer
# process (TRL colocate mode) and sleeps during the optimizer step, so the card is never idle
# -- the 2-GPU server layout (dt_opd.sbatch) leaves one card idle for minutes at a time and
# Explorer's idle-GPU policy cancelled it (10382099_1, 2026-09-17). Resumable array chain.
#
# Colocate builds the engine from the model DIRECTORY (no hf_overrides), so a student that
# needs YaRN uses a config-carrying copy: STUDENT=Qwen3-4B-yarn2 (scripts/make_yarn_model.sh)
# with YARN_FACTOR=1.0. SmolLM3-3B needs none.
#   env RUN_NAME=Qwen3-4B__opd__s0 STUDENT=Qwen3-4B-yarn2 THINKING=1 YARN_FACTOR=1.0 EXTRA_ARGS="--per-device 1" \
#     sbatch slurm/dt_opd_colocate.sbatch                                  # Explorer (header)
#   ... sbatch -p rtx-batch --gres=gpu:1 --mem=96G -c 8 slurm/dt_opd_colocate.sbatch   # AICR
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$PROJ/repo/slurm/vllm_env.sh"
cd "$PROJ/repo"
YF="${YARN_FACTOR:-1.0}"
OUT="$DURABLE/artifacts/DT-000/runs/${RUN_NAME:?}"; mkdir -p "$OUT"
[ -f "$OUT/done" ] && { echo "$RUN_NAME already done"; exit 0; }
echo "[$(date -Is)] $RUN_NAME student=${STUDENT:?} colocate on $(hostname), commit $(git rev-parse --short HEAD)"
python scripts/train_opd.py --student "$DURABLE/models/$STUDENT" --teacher "$DURABLE/models/${TEACHER:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" --out "$OUT" --epochs "${EPOCHS:-2}" --lr "${LR:-1e-5}" --global-batch "${GLOBAL_BATCH:-8}" \
  --seed "${SEED:-0}" --yarn-factor "$YF" --vllm-gpu-util "${VLLM_GPU_UTIL:-0.35}" \
  ${THINKING:+--thinking} ${ULD:+--uld} ${LIMIT:+--limit "$LIMIT"} $( ls "$OUT/trl"/checkpoint-* >/dev/null 2>&1 && echo --resume ) ${EXTRA_ARGS:-}
echo "[$(date -Is)] exit"
