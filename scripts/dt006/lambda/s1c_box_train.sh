#!/bin/bash
# DT-006 Stage 1c, lock amendment 11: train C3 cells on a rented Lambda box (no Slurm), one cell per GPU, with
# stage1c_explorer_train.sh's trainer env verbatim (slurm/dt_train_body.sh -> scripts/train_student.py: lr 1e-5, global batch 8,
# two epochs = 124 steps, bf16 params, thinking, KL_MODE=uld, token events, YaRN 1.0, STUDENT_DEVICES 1, the same EXTRA flags per arm)
# except the host: exact-resume segments of SEG seconds (default 13200, AICR's) looped here until the run's done marker.
# CELLS = "<arm>:<gpu> ...", arm = vanilla (CoT-KD, __vanilla_bf16__) or a λ value (MISTILL, __mech_l<λ>__). DRY=1 prints the
# commands without running them. Pre-registration: stamp reviews/results/DT-006-8B-otherfamily.md; lock amendment 11.
#   source slurm/site-lambda.sh && CAND=DeepSeek-R1-Distill-Llama-8B CELLS="0.1:0" setsid nohup bash scripts/dt006/lambda/s1c_box_train.sh > ~/mistill/train.log 2>&1 < /dev/null &
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-lambda.sh}"; cd "${MISTILL_ROOT:?}/repo"; source scripts/dt006/stage1c_cands.sh
: "${CAND:?set CAND}"; s1c_flags "$CAND" || exit 2
[ -f "$D/models/$CAND/config.json" ] && [ -f "$D/models/$CAND/.download_ok" ] || { echo "model $CAND not staged"; exit 1; }
MECH_TARGETS=$D/artifacts/DT-001/targets_mech_dtk; HEAD_SETS=$D/artifacts/HD-S-$CAND/head_sets_contrast.json
[ "$(ls "$MECH_TARGETS"/*.mech.pt 2>/dev/null | wc -l)" -ge 400 ] || { echo "mech targets missing"; exit 1; }
export MISTILL_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null || echo unknown)
SEED="${SEED:-0}"; SEG="${SEG:-13200}"; LOGD="$D/slurmlogs"; mkdir -p "$LOGD"
cell () {  # cell <arm> <gpu>
  local X="$1" G="$2" NAME ARMV HS EXTRA RUN n=0 rc
  if [ "$X" = vanilla ]; then NAME="${CAND}__vanilla_bf16__s${SEED}"; ARMV=vanilla; HS=""; EXTRA="--probe-mode answer"
  else NAME="${CAND}__mech_l${X}__s${SEED}"; ARMV=mech; HS="$HEAD_SETS"
       EXTRA="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $X --lambda-p2 $X"
       [ -f "$HEAD_SETS" ] || { echo "$NAME: no head sets at $HEAD_SETS -- skipped"; return 1; }
  fi
  RUN="$D/artifacts/DT-001/runs/$NAME"
  while [ ! -f "$RUN/done" ]; do
    n=$((n + 1)); [ $n -gt 8 ] && { echo "[$(date -Is)] $NAME: 8 segments without a done marker -- stopping"; return 1; }
    echo "[$(date -Is)] $NAME: segment $n on GPU $G (commit $MISTILL_COMMIT, SEG $SEG)"
    set -- env CUDA_VISIBLE_DEVICES=$G OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$CAND" ARM="$ARMV" SEED="$SEED" THINKING=$THK KL_MODE=$KLM \
      YARN_FACTOR=$YF LIMIT="" MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HS" EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER=$SEG \
      STUDENT_DEVICES=1 EXTRA_ARGS="$EXTRA" bash slurm/dt_train_body.sh
    if [ -n "${DRY:-}" ]; then printf '  DRY:'; printf ' %q' "$@"; echo; return 0; fi
    "$@" >> "$LOGD/s1c_${NAME}.seg$n.log" 2>&1; rc=$?
    echo "[$(date -Is)] $NAME: segment $n rc=$rc"
    [ $rc -eq 0 ] || { echo "[$(date -Is)] CELL_FAILED $NAME (see $LOGD/s1c_${NAME}.seg$n.log)"; return $rc; }
  done
  echo "[$(date -Is)] CELL_DONE $NAME"
}
for e in ${CELLS:?set CELLS=\"<arm>:<gpu> ...\"}; do cell "${e%%:*}" "${e##*:}" & done
wait; echo "[$(date -Is)] BOX_TRAIN_EXIT"
