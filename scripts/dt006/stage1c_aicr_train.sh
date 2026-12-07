#!/bin/bash
# DT-006 Stage 1c on AICR: the training cells of a candidate, Stage 1's 8B trainer env verbatim (slurm/dt_train.sbatch ->
# dt_train_body.sh -> scripts/train_student.py; lr 1e-5, global batch 8, warmup 0.05, two epochs = 124 steps, bf16 params, thinking,
# 4-h exact-resume segments with STOP_AFTER 3 h 40, --array=1-5%1, --mem 184G) except: the student; the paper's SmolLM3-3B
# cross-tokenizer settings (KL_MODE=uld; the trainer's auto event mode = token for another tokenizer); the candidate's YaRN; B200 on
# b200-devel or b200-batch, whichever starts first. Seed 0 unless SEED. ARMS entries: vanilla (= CoT-KD, run name __vanilla_bf16__)
# or a λ value (MISTILL, run name __mech_l<λ>__; the rule's grid 0.03 0.1 0.3; boundary cells only when the rule calls them).
# The trainer reads head sets only for --arm mech (train_student.py: "--arm mech needs --mech-targets and --student-head-sets"),
# so CoT-KD starts at once and a mech cell waits on DEP (afterok:<HD-S readout>) while the candidate's head sets do not exist.
#   source slurm/site-aicr.sh && CAND=Llama-3.1-8B-Instruct ARMS="vanilla 0.03 0.1 0.3" DEP=afterok:<jid> bash scripts/dt006/stage1c_aicr_train.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; cd "$D/repo"; source scripts/dt006/stage1c_cands.sh
: "${CAND:?set CAND}"; s1c_flags "$CAND"
[ -f "$D/models/$CAND/config.json" ] && [ -f "$D/models/$CAND/.download_ok" ] || { echo "model $CAND not downloaded"; exit 1; }
MECH_TARGETS=$D/artifacts/DT-001/targets_mech_dtk; HEAD_SETS=$D/artifacts/HD-S-$CAND/head_sets_contrast.json
[ "$(ls "$MECH_TARGETS"/*.mech.pt | wc -l)" -ge 400 ] || { echo "mech targets missing"; exit 1; }
SCR=/scratch/$USER/mistill/DT-006-runs; mkdir -p "$SCR"
export MISTILL_COMMIT=$(git rev-parse --short HEAD); SEED="${SEED:-0}"; P="${PART:-b200-devel,b200-batch}"
for X in ${ARMS:-vanilla 0.03 0.1 0.3}; do
  if [ "$X" = vanilla ]; then NAME="${CAND}__vanilla_bf16__s${SEED}"; ARMV=vanilla; HS=""; dep=""; EXTRA="--probe-mode answer"
  else NAME="${CAND}__mech_l${X}__s${SEED}"; ARMV=mech; HS="$HEAD_SETS"
       EXTRA="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $X --lambda-p2 $X"
       if [ -f "$HEAD_SETS" ]; then dep=""; else dep="--dependency=${DEP:?no head sets yet: set DEP=afterok:<HD-S readout jid>}"; fi
  fi
  RUN="$D/artifacts/DT-001/runs/$NAME"
  [ -f "$RUN/done" ] && { echo "$NAME: done -- skipped"; continue; }
  if [ ! -e "$RUN" ]; then mkdir -p "$SCR/$NAME"; ln -s "$SCR/$NAME" "$RUN"; fi
  [ -L "$RUN" ] || { echo "$RUN is not a scratch link; refusing"; exit 1; }
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$CAND" ARM="$ARMV" SEED="$SEED" THINKING=$THK KL_MODE=$KLM YARN_FACTOR=$YF LIMIT="" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HS" EPOCHS=2 GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER=13200 STUDENT_DEVICES=1 \
        EXTRA_ARGS="$EXTRA" sbatch --parsable --gres=gpu:1 -p $P --time=04:00:00 --mem=184G --array=1-5%1 $dep -J "s1c_${NAME}" slurm/dt_train.sbatch | cut -d';' -f1)
  echo "$NAME: train $T (array 1-5%1, $P, YaRN $YF, KL $KLM${dep:+, $dep}; commit $MISTILL_COMMIT; $(date -Is))"
done
