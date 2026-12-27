#!/bin/bash
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}" "${ARM:?}" "${LAMBDA:?}" "${SEED:?}"
D=$MISTILL_DURABLE
cd "$MISTILL_ROOT/repo"
[ -n "${DT018_LOCK:-}" ] && "$D/envs/mistill/bin/python" scripts/dt007/lock.py check --lock "$DT018_LOCK" --repo .
NAME=${RUN_NAME:-SmolLM3-3B__dt018_${ARM}_fp32_l${LAMBDA}__s${SEED}}
if [ -n "${SMOKE_RUN_NAME:-}" ]; then
  NAME=$SMOKE_RUN_NAME
elif [ -n "${SMOKE:-}" ]; then
  NAME="SmolLM3-3B__dt018_smoke_${ARM}_l${LAMBDA}_w${EVENT_WEIGHT:-0}__s${SEED}"
fi
export OUT_ROOT=DT-018 RUN_NAME="$NAME" STUDENT=SmolLM3-3B SEED THINKING= KL_MODE=uld YARN_FACTOR=1.0
export EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS= STOP_AFTER=0 STUDENT_DEVICES=1
export MECH_TARGETS="$D/artifacts/DT-001/targets_mech_dtk"
export STUDENT_HEAD_SETS="$D/artifacts/HD-S-SmolLM3-3B/head_sets_contrast.json"
COMMON="--write-norm znote --probe-mode answer --lambda-p1 $LAMBDA --lambda-p2 $LAMBDA --target-key nearmiss --k 40"
case "$ARM" in
  full)
    export ARM=mech
    EXTRA="$COMMON --terms attn,inter" ;;
  attn_only)
    export ARM=mech
    EXTRA="$COMMON --terms attn" ;;
  aattn)
    export ARM=mech MECH_TARGETS="${AATTN_TARGETS:-$D/artifacts/DT-018/targets_aattn}" STUDENT_HEAD_SETS=
    EXTRA="$COMMON --terms attn --heads attn_mass --pool-file ${AATTN_POOL:-$D/artifacts/DT-018/pools_student.json}" ;;
  event_weight)
    : "${EVENT_WEIGHT:?}"
    export ARM=vanilla
    EXTRA="--event-weight $EVENT_WEIGHT --target-key nearmiss --event-mode token" ;;
  *) echo "unknown DT-018 arm $ARM"; exit 2 ;;
esac
if [ -n "${SMOKE:-}" ]; then
  export LIMIT=8 EPOCHS=1
  EXTRA="$EXTRA --log-every 1 --ckpt-every 8"
else
  export LIMIT=
fi
export SRC_DATA=dtk SRC_RUN=TR-008 TARGETS_ROOT=DT-000 EXTRA_ARGS="$EXTRA${ONLY:+ --only $ONLY}"
START=$(date +%s)
bash slurm/dt_train_body.sh
END=$(date +%s)
echo "DT018_TRAIN_OK arm=$ARM lambda=$LAMBDA seed=$SEED seconds=$((END - START))"
