#!/bin/bash
# DT-006 Stage 1b-λ: re-select λ for the Qwen3-8B student by the paper's rule (App. M.2 / DT-001 §3): the bf16 line, seed 0,
# grid λ_P1 = λ_P2 ∈ {0.03, 0.1, 0.3} (0.1 = Stage 1's Qwen3-8B__mech_l0.1__s0), selection by validation micro-F1 on the 100 val
# notes, 0.004 tie band broken by M1 P2C, one boundary cell one step outward when the pick sits on the edge. For time, the two
# boundary cells (0.01, 1) train now in parallel; they enter the selection only if the rule calls for them. Pre-registration:
# stamp reviews/results/DT-006-8B-lambda.md; lock PLAN/locks/DT-006-8B-LAMBDA.lock.json (the author's go 2026-11-08 ≈ 14:30 EST).
# Trainer env = stage1_8b_s1_explorer.sh verbatim except SEED=0, the λ values and ONE 10-h job per cell (STOP_AFTER 9 h 30 min;
# exact resume: re-run this script if a job dies -- a run dir without `done` is resubmitted, the checkpoint picked up).
#   bash scripts/dt006/stage1b_8b_lambda_explorer.sh              (on Explorer, from the repo; LAMBDAS="0.03 0.3 0.01 1" default)
set -euo pipefail
source ${EXPLORER_DURABLE}/repo/slurm/site-explorer.sh
D=$MISTILL_DURABLE; cd $D/repo
STUDENT=Qwen3-8B; MECH_TARGETS=$D/artifacts/DT-001/targets_mech_dtk; HEAD_SETS=$D/artifacts/HD-S-$STUDENT/head_sets_contrast.json
SCR=/scratch/$USER/mistill/DT-006-runs; mkdir -p "$SCR"
[ -f "$HEAD_SETS" ] || { echo "no head sets"; exit 1; }
[ "$(ls "$MECH_TARGETS"/*.mech.pt | wc -l)" -ge 400 ] || { echo "mech targets missing"; exit 1; }
export MISTILL_COMMIT=$(git rev-parse --short HEAD)
SEED="${SEED:-0}"; WALL="${WALL:-10:00:00}"; STOP="${STOP_AFTER:-34200}"; MEM="${MEM:-184G}"
for L in ${LAMBDAS:-0.03 0.3 0.01 1}; do
  NAME="${STUDENT}__mech_l${L}__s${SEED}"; RUN="$D/artifacts/DT-001/runs/$NAME"
  [ -f "$RUN/done" ] && { echo "$NAME: done -- skipped"; continue; }
  [ -e "$RUN" ] || { mkdir -p "$SCR/$NAME"; ln -s "$SCR/$NAME" "$RUN"; }
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$STUDENT" ARM=mech SEED="$SEED" THINKING=1 KL_MODE=topk YARN_FACTOR=2.0 LIMIT="" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HEAD_SETS" EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER="$STOP" STUDENT_DEVICES=1 \
        EXTRA_ARGS="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $L --lambda-p2 $L" \
        sbatch --parsable -p "$MISTILL_PART" --gres="$MISTILL_GRES:1" --time="$WALL" --mem="$MEM" --array=1 -J "s1l_${NAME}" \
        slurm/dt_train.sbatch | cut -d';' -f1)
  echo "$NAME: train $T (1 x $WALL, Explorer H200, STOP_AFTER $STOP s, commit $MISTILL_COMMIT)"
done
squeue -u $USER -o "%i %j %P %T %M %r" | grep -v "^JOBID" | sort
