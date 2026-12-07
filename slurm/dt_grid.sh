#!/bin/bash
# DT-000 baseline grid on AICR: for each student x arm x seed, one resumable training job
# (slurm/dt_train.sbatch, array chain) followed by its evaluation (slurm/dt_eval.sbatch:
# generation + task metrics + fidelity) and the M1 pass. Base rows are evaluation only.
# Everything is idempotent: a finished run (runs/<name>/done) is skipped, an unfinished one
# resumes from its checkpoint.
#
#   source slurm/site-aicr.sh && bash slurm/dt_grid.sh                 # full grid
#   STUDENTS="Qwen3-4B" ARMS="vanilla" SEEDS="0" LIMIT=100 RUN_TAG=_pilot bash slurm/dt_grid.sh   # the pilot
#   SEEDS_<arm> overrides SEEDS for one arm (the reduced grid: SEEDS="0 1 2" SEEDS_distillm2="0").
#   SKIP_BASE=1 [BASE_TRAIN_GEN_ID=<job>] resubmits arms without touching running base rows.
#
# Per-student settings: Qwen3-4B trains/evaluates in thinking mode with the top-k KL;
# SmolLM3-3B (cross-tokenizer) uses the ULD term, token events, and its own thinking mode.
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh}"
D=$MISTILL_DURABLE
STUDENTS="${STUDENTS:-Qwen3-4B SmolLM3-3B}"; ARMS="${ARMS:-vanilla feature_kd distillm2}"; SEEDS="${SEEDS:-0 1 2}"
SRC_DATA="${SRC_DATA:-dtk}"; SRC_RUN="${SRC_RUN:-TR-008}"; TAG="${RUN_TAG:-}"
P_TRAIN="${P_TRAIN:-${MISTILL_PART:-rtx-batch}}"; P_EVAL="${P_EVAL:-${MISTILL_PART:-rtx-batch}}"
GR="${MISTILL_GRES:-gpu}"; G1="--gres=$GR:1"                                   # gpu:h200 on Explorer, gpu on AICR
EX="${EXCLUDE-${MISTILL_EXCLUDE-a0009}}"; X="${EX:+--exclude=$EX}"           # a0009 returned cudaErrorDevicesUnavailable to every job on 2026-09-14
export MISTILL_COMMIT=$(git rev-parse --short HEAD) SRC_DATA SRC_RUN
dep() { [ -n "${1:-}" ] && echo "--dependency=afterany:$1" || echo ""; }   # afterany: the train-gen job's generations are on disk even if its scoring step fails; trainers check their inputs

student_flags() {  # sets THINKING / KL_MODE / EVENT_MODE / YARN_FACTOR for a student (mistill.rope for the YaRN)
  case "$1" in
    Qwen3*) THINKING=1; KL_MODE=topk; EVENT_MODE=char; YARN_FACTOR=2.0 ;;
    *)      THINKING=1;  KL_MODE=uld; EVENT_MODE=token; YARN_FACTOR=1.0 ;;   # SmolLM3-3B: its native thinking mode (enable_thinking=True == its template default)
  esac
}

# 1. targets (idempotent: shards skip finished examples and exit in seconds when nothing is left).
#    Skipped when every trace already has its target file (Explorer's multigpu QOS counts 4 jobs).
D_TGT="$D/artifacts/DT-000/targets_${SRC_DATA}"; n_tr=$(ls "$D/artifacts/$SRC_RUN"/examples/*/trace.txt 2>/dev/null | wc -l); n_tg=$(ls "$D_TGT"/*.pt 2>/dev/null | wc -l)
if [ -n "${SKIP_TARGETS:-}" ] || { [ "$n_tg" -gt 0 ] && [ "$n_tg" -ge $((n_tr - 12)) ]; }; then TGT_DEP=""; echo "targets: $n_tg present for $n_tr traces (skipped)"; else
ids=""
for i in 0 1 2 3; do
  j=$(env SHARD=$i/4 sbatch --parsable $X $G1 -p "$P_EVAL" -J dttgt slurm/dt_targets.sbatch | cut -d';' -f1); ids="$ids:$j"
done
TGT_DEP=${ids#:}; echo "targets: $TGT_DEP"; fi

for S in $STUDENTS; do
  student_flags "$S"
  # 2. base row: evaluation on test (+ train-split generations, which DistiLLM-2 needs as the rejected responses)
  if [ -n "${SKIP_BASE:-}" ]; then BASE_EVAL=""; BASE_TRAIN_GEN="${BASE_TRAIN_GEN_ID:-}"; echo "$S base rows skipped (train-gen dependency: '${BASE_TRAIN_GEN}')"; else
  BASE_EVAL=$(env RUN_NAME="${S}__base__s0${TAG}" MODEL_PATH="$S" SPLIT=test THINKING=$THINKING EVENT_MODE=$EVENT_MODE YARN_FACTOR=$YARN_FACTOR ${LIMIT:+LIMIT=$LIMIT} sbatch --parsable $X $G1 -p "$P_EVAL" -J dteval slurm/dt_eval.sbatch | cut -d';' -f1)
  BASE_TRAIN_GEN=$(env RUN_NAME="${S}__base_traingen${TAG}" MODEL_PATH="$S" SPLIT=train THINKING=$THINKING YARN_FACTOR=$YARN_FACTOR ${LIMIT:+LIMIT=$LIMIT} sbatch --parsable $X $G1 -p "$P_EVAL" -J dtgen slurm/dt_eval.sbatch | cut -d';' -f1)
  echo "$S base eval $BASE_EVAL, train generations $BASE_TRAIN_GEN"; fi
  for A in $ARMS; do
    v="SEEDS_$A"; for SEED in ${!v:-$SEEDS}; do
      NAME="${S}__${A}__s${SEED}${TAG}"
      if [ -f "$D/artifacts/DT-000/runs/$NAME/done" ]; then echo "skip $NAME (done)"; continue; fi
      deps="$TGT_DEP"; extra=""; gres=""
      if [ "$A" = "distillm2" ]; then [ -n "$BASE_TRAIN_GEN" ] && deps="${deps:+$deps:}$BASE_TRAIN_GEN"; extra="STUDENT_TRACES=$D/artifacts/DT-000/eval/${S}__base_traingen${TAG}/generations"; fi
      if [ "${MISTILL_SITE:-aicr}" != "explorer" ]; then                        # 95 GiB RTX Pro 6000: the online teacher (and Qwen3-4B feature-KD's student) need their own cards
        case "$A:$S" in
          feature_kd:Qwen3*) gres="--gres=$GR:3"; extra="$extra STUDENT_DEVICES=2 TEACHER_DEVICE=cuda:2" ;;   # student over 2 cards (OOM at 92 GiB on one), teacher on a third
          feature_kd:*|distillm2:*) gres="--gres=$GR:2"; extra="$extra TEACHER_DEVICE=cuda:1" ;;              # online 14B teacher on its own card
        esac
      fi                                                                           # 141 GB H200: everything on one card
      T=$(env RUN_NAME="$NAME" STUDENT="$S" ARM="$A" SEED="$SEED" THINKING=$THINKING KL_MODE=$KL_MODE YARN_FACTOR=$YARN_FACTOR ${LIMIT:+LIMIT=$LIMIT} $extra \
          sbatch --parsable $X ${gres:-$G1} -p "$P_TRAIN" --time="${T_TRAIN:-08:00:00}" $(dep "$deps") -J "dt_${A}" slurm/dt_train.sbatch | cut -d';' -f1)
      E=$(env RUN_NAME="$NAME" MODEL_PATH="$D/artifacts/DT-000/runs/$NAME/final" SPLIT=test THINKING=$THINKING EVENT_MODE=$EVENT_MODE YARN_FACTOR=$YARN_FACTOR ${LIMIT:+LIMIT=$LIMIT} \
          sbatch --parsable $X $G1 -p "$P_EVAL" --dependency=afterok:$T -J dteval slurm/dt_eval.sbatch | cut -d';' -f1)
      echo "$NAME: train $T -> eval $E"
    done
  done
done
echo "grid submitted (tag '${TAG}'); read with: python scripts/read_dt.py --eval-dir $D/artifacts/DT-000/eval"
