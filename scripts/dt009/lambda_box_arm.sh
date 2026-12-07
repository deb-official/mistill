#!/bin/bash
# ON A LAMBDA BOX: one DT-009 arm on one GPU -- its training (skipped if `done` exists), then its own-heads chain
# (STAGES "hds m4", LANES 3, as the reference cells; slurm/lambda_dt001_chain.sh, the body dt001_s6_arm.sbatch runs on
# the clusters). The training's environment is the one slurm/dt001_grid.sh gives MODE=tier1 SmolLM3-3B (EXTRA_ARGS as
# its DRY line prints) with STOP_AFTER 0: a box has no wall, so the run is one segment (no resume).
#
#   CUDA_VISIBLE_DEVICES=<g> MISTILL_COMMIT=<archived commit> setsid nohup bash scripts/dt009/lambda_box_arm.sh \
#       <run name> <target set suffix> <seed> > ~/mistill/logs/arm_<run>.log 2>&1 < /dev/null &
#
# Progress lines for the watcher: TRAIN_DONE / TRAIN_FAILED, BOX_ARM_DONE / CHAIN_FAILED. The target set is checked
# against DT-009's guard on AICR before it is pushed, and the push is verified by file count and bytes.
set -uo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"; D=$MISTILL_DURABLE; cd "$D/repo"
RUN="${1:?run name}" SET="${2:?target set suffix, e.g. trand1_sp}" SEED="${3:?seed}"
L="$D/logs"; mkdir -p "$L"; R="$D/artifacts/DT-001/runs/$RUN"
export MISTILL_COMMIT="${MISTILL_COMMIT:?set MISTILL_COMMIT to the archived commit}"
stamp() { date -u +%H:%M:%S; }
echo "[$(stamp)] $RUN on GPU ${CUDA_VISIBLE_DEVICES:-?} ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}" 2>/dev/null)), targets $SET, seed $SEED, commit $MISTILL_COMMIT"
[ "$(ls "$D/artifacts/DT-009/targets_mech_dtk_$SET"/*.mech.pt 2>/dev/null | wc -l)" -eq 493 ] || { echo "TRAIN_FAILED $RUN (not 493 targets in $SET)"; exit 1; }
if [ ! -f "$R/done" ]; then
  env OUT_ROOT=DT-001 RUN_NAME="$RUN" STUDENT=SmolLM3-3B ARM=mech SEED="$SEED" THINKING=1 KL_MODE=uld YARN_FACTOR=1.0 LIMIT="" \
      MECH_TARGETS="$D/artifacts/DT-009/targets_mech_dtk_$SET" STUDENT_HEAD_SETS="$D/artifacts/HD-S-SmolLM3-3B/head_sets_contrast.json" \
      EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER=0 \
      EXTRA_ARGS="--terms attn,inter --write-norm znote --probe-mode answer --lambda-p1 0.1 --lambda-p2 0.1" \
      bash slurm/dt_train_body.sh > "$L/train_$RUN.log" 2>&1
  [ -f "$R/done" ] || { echo "[$(stamp)] TRAIN_FAILED $RUN (no done; tail of $L/train_$RUN.log:)"; tail -5 "$L/train_$RUN.log"; exit 1; }
fi
echo "[$(stamp)] TRAIN_DONE $RUN"
ARMS="$RUN" STAGES="hds m4" LANES=3 bash slurm/lambda_dt001_chain.sh > "$L/chain_$RUN.log" 2>&1
if grep -q "ARM_DONE $RUN" "$L/chain_$RUN.log" && grep -q "STAGE_DONE $RUN M4" "$L/chain_$RUN.log"; then
  echo "[$(stamp)] BOX_ARM_DONE $RUN"
else
  echo "[$(stamp)] CHAIN_FAILED $RUN"; grep -E "FAILED|INCOMPLETE|SKIP" "$L/chain_$RUN.log" | tail -5
fi
