#!/bin/bash
# DT-006 Stage 1c on Explorer (lock amendment 7): the training cells of a candidate that passed the gate on Explorer (C3 DeepSeek-R1-
# Distill-Llama-8B; C2 Falcon3 failed it). stage1c_aicr_train.sh's trainer env verbatim (slurm/dt_train.sbatch -> dt_train_body.sh ->
# scripts/train_student.py; lr 1e-5, global batch 8, warmup 0.05, two epochs = 124 steps, bf16 params, thinking, KL_MODE=uld, token
# events, the candidate's YaRN, --mem 184G, the same EXTRA flags per arm) except the host: one Explorer H200 per cell (gres
# gpu:h200:1, multigpu or gpu, whichever starts first) in 8-h exact-resume segments (STOP_AFTER 7 h 30, --array=1-3%1; leftover
# tasks exit on the done marker). Every cell of a candidate trains on this host (hardware parity CoT-KD vs MISTILL). Seed 0 unless
# SEED. ARMS entries as stage1c_aicr_train.sh: vanilla (= CoT-KD, run name __vanilla_bf16__) or a λ value (MISTILL, __mech_l<λ>__;
# the rule's grid 0.03 0.1 0.3; boundary cells only when the rule calls them). Pre-registration: stamp
# reviews/results/DT-006-8B-otherfamily.md; lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json.
#   source slurm/site-explorer.sh && CAND=DeepSeek-R1-Distill-Llama-8B ARMS="vanilla 0.03 0.1 0.3" bash scripts/dt006/stage1c_explorer_train.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-explorer.sh}"; cd "$D/repo"; source scripts/dt006/stage1c_cands.sh
: "${CAND:?set CAND}"; s1c_flags "$CAND"
[ -f "$D/models/$CAND/config.json" ] && [ -f "$D/models/$CAND/.download_ok" ] || { echo "model $CAND not downloaded"; exit 1; }
MECH_TARGETS=$D/artifacts/DT-001/targets_mech_dtk; HEAD_SETS=$D/artifacts/HD-S-$CAND/head_sets_contrast.json
[ "$(ls "$MECH_TARGETS"/*.mech.pt | wc -l)" -ge 400 ] || { echo "mech targets missing"; exit 1; }
SCR=/scratch/$USER/mistill/DT-006-runs; mkdir -p "$SCR"
export MISTILL_COMMIT=$(git rev-parse --short HEAD); SEED="${SEED:-0}"; P="${PART:-multigpu,gpu}"
for X in ${ARMS:-vanilla 0.03 0.1 0.3}; do
  if [ "$X" = vanilla ]; then NAME="${CAND}__vanilla_bf16__s${SEED}"; ARMV=vanilla; HS=""; EXTRA="--probe-mode answer"
  else NAME="${CAND}__mech_l${X}__s${SEED}"; ARMV=mech; HS="$HEAD_SETS"
       EXTRA="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $X --lambda-p2 $X"
       [ -f "$HEAD_SETS" ] || { echo "$NAME: no head sets at $HEAD_SETS -- skipped"; continue; }
  fi
  RUN="$D/artifacts/DT-001/runs/$NAME"
  [ -f "$RUN/done" ] && { echo "$NAME: done -- skipped"; continue; }
  if [ ! -e "$RUN" ]; then mkdir -p "$SCR/$NAME"; ln -s "$SCR/$NAME" "$RUN"; fi
  [ -L "$RUN" ] || { echo "$RUN is not a scratch link; refusing"; exit 1; }
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$CAND" ARM="$ARMV" SEED="$SEED" THINKING=$THK KL_MODE=$KLM YARN_FACTOR=$YF LIMIT="" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HS" EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER=27000 STUDENT_DEVICES=1 \
        EXTRA_ARGS="$EXTRA" sbatch --parsable --gres=gpu:h200:1 -p $P --time=08:00:00 --mem=184G --array=1-3%1 -J "s1c_${NAME}" slurm/dt_train.sbatch | cut -d';' -f1)
  echo "$NAME: train $T (array 1-3%1, $P H200, YaRN $YF, KL $KLM; commit $MISTILL_COMMIT; $(date -Is))"
done
