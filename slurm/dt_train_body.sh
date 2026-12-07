#!/bin/bash
# One training run (env-driven; see dt_train.sbatch). Shared by dt_train.sbatch and dt_pack.sbatch.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
# OUT_ROOT / MECH_* / TARGETS_ROOT are additive with defaults: a queued job keeps the old behaviour, because
# Slurm snapshots the batch script at submission but not this file. TARGETS_ROOT (DT-002: the logit targets of a
# second teacher live under artifacts/DT-002/targets_<SRC_DATA>) defaults to DT-000, every DT-001 arm's source.
OUT="$DURABLE/artifacts/${OUT_ROOT:-DT-000}/runs/${RUN_NAME:?}"; mkdir -p "$OUT"
echo "[$(date -Is)] $RUN_NAME arm=${ARM:-vanilla} student=${STUDENT:?} seed=${SEED:-0} on $(hostname) commit $(git rev-parse --short HEAD)"
python scripts/train_student.py --student "$DURABLE/models/$STUDENT" --teacher "$DURABLE/models/${TEACHER:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" \
  --targets "$DURABLE/artifacts/${TARGETS_ROOT:-DT-000}/targets_${SRC_DATA:-dtk}" --split train \
  --arm "${ARM:-vanilla}" --out "$OUT" --epochs "${EPOCHS:-2}" --lr "${LR:-1e-5}" --global-batch "${GLOBAL_BATCH:-8}" \
  --seed "${SEED:-0}" --kl-mode "${KL_MODE:-topk}" ${THINKING:+--thinking} ${BF16_PARAMS:+--bf16-params} \
  --yarn-factor "${YARN_FACTOR:-1.0}" --teacher-yarn "${TEACHER_YARN:-4.0}" ${TEACHER_DEVICE:+--teacher-device "$TEACHER_DEVICE"} --student-devices "${STUDENT_DEVICES:-1}" \
  ${STUDENT_TRACES:+--student-traces "$STUDENT_TRACES"} ${LIMIT:+--limit "$LIMIT"} \
  ${MECH_TARGETS:+--mech-targets "$MECH_TARGETS"} ${STUDENT_HEAD_SETS:+--student-head-sets "$STUDENT_HEAD_SETS"} \
  ${STUDENT_LOCUS_SETS:+--student-locus-sets "$STUDENT_LOCUS_SETS"} \
  --stop-after "${STOP_AFTER:-27000}" ${EXTRA_ARGS:-}
echo "[$(date -Is)] exit"
