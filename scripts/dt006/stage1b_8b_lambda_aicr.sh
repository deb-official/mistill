#!/bin/bash
# DT-006 Stage 1b-λ, AICR RACING COPIES of the four λ cells (the author, 2026-11-08 ≈ 16:00 EST: Explorer fairshare may be poor,
# so keep an AICR backup). Same cells, same trainer env as stage1b_8b_lambda_explorer.sh / stage1_8b_submit.sh (Stage 1's AICR
# pattern: b200-devel, one B200, 4-h exact-resume segments, STOP_AFTER 3 h 40 min, --array=1-5%1, --mem 184G). Race rule
# (playbook 38 / 40): the first cluster whose cell writes `done` wins; the other cluster's job for that cell is cancelled by the
# watcher and its partial run dir renamed <RUN>_race_<host>. Pre-registration: stamp reviews/results/DT-006-8B-lambda.md; lock
# PLAN/locks/DT-006-8B-LAMBDA.lock.json (amended with this file's hash before submission).
#   bash scripts/dt006/stage1b_8b_lambda_aicr.sh              (on AICR, from the repo; LAMBDAS="0.03 0.3 0.01 1" default)
set -euo pipefail
source ${AICR_DURABLE}/repo/slurm/site-aicr.sh
D=$MISTILL_DURABLE; cd $D/repo
STUDENT=Qwen3-8B; MECH_TARGETS=$D/artifacts/DT-001/targets_mech_dtk; HEAD_SETS=$D/artifacts/HD-S-$STUDENT/head_sets_contrast.json
SCR=/scratch/$USER/mistill/DT-006-runs; mkdir -p "$SCR"
[ -f "$HEAD_SETS" ] || { echo "no head sets"; exit 1; }
[ "$(ls "$MECH_TARGETS"/*.mech.pt | wc -l)" -ge 400 ] || { echo "mech targets missing"; exit 1; }
export MISTILL_COMMIT=$(git rev-parse --short HEAD)
SEED="${SEED:-0}"
for L in ${LAMBDAS:-0.03 0.3 0.01 1}; do
  NAME="${STUDENT}__mech_l${L}__s${SEED}"; RUN="$D/artifacts/DT-001/runs/$NAME"
  [ -f "$RUN/done" ] && { echo "$NAME: done -- skipped"; continue; }
  if [ ! -e "$RUN" ]; then mkdir -p "$SCR/$NAME"; ln -s "$SCR/$NAME" "$RUN"; fi
  [ -L "$RUN" ] || { echo "$RUN is not a scratch link; refusing"; exit 1; }
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$STUDENT" ARM=mech SEED="$SEED" THINKING=1 KL_MODE=topk YARN_FACTOR=2.0 LIMIT="" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HEAD_SETS" EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER=13200 STUDENT_DEVICES=1 \
        EXTRA_ARGS="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $L --lambda-p2 $L" \
        sbatch --parsable --gres=gpu:1 -p b200-devel --time=04:00:00 --mem=184G --array=1-5%1 -J "s1a_${NAME}" slurm/dt_train.sbatch | cut -d';' -f1)
  echo "$NAME: train $T (array 1-5%1, AICR B200, commit $MISTILL_COMMIT)"
done
squeue -u $USER -o "%i %j %P %T %M %r" | grep -v "^JOBID" | sort
