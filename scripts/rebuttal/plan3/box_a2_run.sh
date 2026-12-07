#!/bin/bash
# box_a2_run.sh <arm> <lambda> -- ON a Lambda 1x H100 box: one DT-003 A2 sweep cell = the tier-1 line at lambda L (bf16,
# 493 notes x 2 epochs, global batch 8) via slurm/dt_train_body.sh, then its VALIDATION eval (tr006k / TR-007, M1 forced,
# vLLM) via slurm/dt_eval_body.sh. Markers in ~/mistill/logs: <arm>.train_done, <arm>.eval_done, <arm>.failed. Idempotent.
set -uo pipefail
A="${1:?arm}"; L="${2:?lambda}"; R=$HOME/mistill; LOGS=$R/logs; mkdir -p "$LOGS"
SEED="${SEED:-0}"; EVAL_SPLIT="${EVAL_SPLIT:-val}"      # picks stage: SEED=1|2 with EVAL_SPLIT=test (the seeds' test evals are unsuffixed, as A3's)
case "$EVAL_SPLIT" in val) EV_DATA=tr006k; EV_RUN=TR-007; EV_FORCE=1 ;; test) EV_DATA=dtk; EV_RUN=TR-008; EV_FORCE="" ;; *) echo "EVAL_SPLIT must be val or test"; exit 2 ;; esac
EVNAME="$A"; [ "$EVAL_SPLIT" = test ] && [ "$SEED" = 0 ] && EVNAME="${A}_test"   # seed 0's unsuffixed dir holds its VAL eval
export MISTILL_DURABLE=$R MISTILL_ROOT=$R SLURM_JOB_ID=box USER=${USER:-ubuntu} TMPDIR=/tmp
cd "$R/repo"
case "$A" in *"__s$SEED") ;; *) echo "arm $A does not end in __s$SEED"; echo "SEED_MISMATCH" > "$LOGS/$A.failed"; exit 2 ;; esac
case "$A" in
  Qwen3-4B__mech_l*)                 EXTRA="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $L --lambda-p2 $L" ;;
  Qwen3-4B__mech_randheads_pool0_l*) EXTRA="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --heads random --pool-seed 0 --lambda-p1 $L --lambda-p2 $L" ;;
  *) echo "unknown arm $A"; echo "UNKNOWN_ARM" > "$LOGS/$A.failed"; exit 2 ;;
esac
echo "[$(date -Is)] box run $A lambda $L seed $SEED eval $EVAL_SPLIT -> $EVNAME on $(hostname); $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
if [ ! -f "$R/artifacts/DT-001/runs/$A/done" ]; then
  env OUT_ROOT=DT-001 RUN_NAME="$A" STUDENT=Qwen3-4B ARM=mech SEED="$SEED" THINKING=1 KL_MODE=topk YARN_FACTOR=2.0 EPOCHS=2 GLOBAL_BATCH=8 \
      BF16_PARAMS=1 STOP_AFTER=86400 MECH_TARGETS="$R/artifacts/DT-001/targets_mech_dtk" \
      STUDENT_HEAD_SETS="$R/artifacts/HD-S-Qwen3-4B/head_sets_contrast.json" EXTRA_ARGS="$EXTRA" \
      bash slurm/dt_train_body.sh > "$LOGS/$A.train.log" 2>&1
  [ -f "$R/artifacts/DT-001/runs/$A/done" ] || { echo "TRAIN_FAILED $(date -Is)" > "$LOGS/$A.failed"; exit 1; }
fi
touch "$LOGS/$A.train_done"
if [ ! -f "$R/artifacts/DT-001/eval/$EVNAME/mechanism.json" ]; then
  env OUT_ROOT=DT-001 RUN_NAME="$EVNAME" MODEL_PATH="$R/artifacts/DT-001/runs/$A/final" SRC_DATA=$EV_DATA SRC_RUN=$EV_RUN SPLIT=$EVAL_SPLIT \
      ${EV_FORCE:+FORCE_M1=1} THINKING=1 EVENT_MODE=char YARN_FACTOR=2.0 bash slurm/dt_eval_body.sh > "$LOGS/$A.eval.log" 2>&1
fi
if [ "$EVAL_SPLIT" = test ] && [ ! -f "$R/artifacts/DT-001/eval/$EVNAME/las.json" ]; then echo "EVAL_INCOMPLETE (no las.json) $(date -Is)" > "$LOGS/$A.failed"; exit 1; fi
if [ -f "$R/artifacts/DT-001/eval/$EVNAME/mechanism.json" ] && [ -f "$R/artifacts/DT-001/eval/$EVNAME/metrics.json" ]; then
  touch "$LOGS/$A.eval_done"; echo "[$(date -Is)] BOX_DONE $A"
else
  echo "EVAL_INCOMPLETE $(date -Is)" > "$LOGS/$A.failed"; exit 1
fi
