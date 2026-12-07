#!/bin/bash
# DT-006 step 3 Stage 1, the three SEED-1 cells on Explorer H200 (the author's choice 2026-10-30 ≈ 15:50 EDT; PLAN/DT-006-EVIDENCE.md
# log entry 16:05: b200-devel's queue gave the seed-1 cells no start estimate). AICR's ~/stage1_8b_submit.sh verbatim -- the same
# trainer env (recipe, flags, inputs; the inputs verified by sha256 digest against AICR before this runs), exact-resume array chains of
# STOP_AFTER 3 h 40 min segments -- except the site (site-explorer.sh: multigpu, ONE H200 141 GB per cell; the GPU type is recorded per
# run) and no chained evaluation: the evaluations and evidence-flip generations run on AICR rtx-batch after the final/ dirs are pulled
# back (sha256 two-sided). Seed 0 stays on AICR B200, so each seed pair is matched on hardware. Refuses an existing run dir.
#   bash scripts/dt006/stage1_8b_s1_explorer.sh      (on Explorer, from the repo)
set -euo pipefail
source ${EXPLORER_DURABLE}/repo/slurm/site-explorer.sh
D=$MISTILL_DURABLE; cd $D/repo
STUDENT=Qwen3-8B; MECH_TARGETS=$D/artifacts/DT-001/targets_mech_dtk; HEAD_SETS=$D/artifacts/HD-S-$STUDENT/head_sets_contrast.json
SCR=/scratch/$USER/mistill/DT-006-runs; mkdir -p "$SCR"
[ -f "$HEAD_SETS" ] || { echo "no head sets"; exit 1; }
[ "$(ls "$MECH_TARGETS"/*.mech.pt | wc -l)" -ge 400 ] || { echo "mech targets missing"; exit 1; }
export MISTILL_COMMIT=$(git rev-parse --short HEAD)
MECH_COMMON="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 0.1 --lambda-p2 0.1"
SEED=1
submit () {   # submit <NAME> <ARM> <EXTRA_ARGS> <SEGMENTS>
  local NAME="$1" ARMV="$2" EXTRA="$3" NSEG="$4" RUN T
  RUN="$D/artifacts/DT-001/runs/$NAME"
  [ -e "$RUN" ] && { echo "$RUN exists; refusing"; return 1; }
  mkdir -p "$SCR/$NAME"; ln -s "$SCR/$NAME" "$RUN"
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$STUDENT" ARM="$ARMV" SEED="$SEED" THINKING=1 KL_MODE=topk YARN_FACTOR=2.0 LIMIT="" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HEAD_SETS" EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER=13200 STUDENT_DEVICES=1 \
        EXTRA_ARGS="$EXTRA" \
        sbatch --parsable -p "$MISTILL_PART" --gres="$MISTILL_GRES:1" --time=04:00:00 --mem=184G --array=1-${NSEG}%1 -J "s1x_${NAME}" \
        slurm/dt_train.sbatch | cut -d';' -f1)
  echo "$NAME: train $T (array 1-${NSEG}%1, Explorer H200)"
}
submit "${STUDENT}__mech_l0.1__s${SEED}"                  mech    "$MECH_COMMON" 3
submit "${STUDENT}__vanilla_bf16__s${SEED}"               vanilla "--probe-mode answer" 2
submit "${STUDENT}__mech_randheads_pool0_l0.1__s${SEED}"  mech    "$MECH_COMMON --heads random --pool-seed 0" 3
squeue -u $USER -o "%i %j %P %T %M %r" | grep -v "^JOBID" | sort
