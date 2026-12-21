#!/bin/bash
# DT-014 run A (PLAN/DT-014-R2-RUNS.md §A): one corrected bf16 MISTILL cell = the student's DT-001 seed-0 recipe (its dumped
# config) with ONE change, --target-key nearmiss; then its test evaluation and its own-heads chain (STAGES "hds m4",
# LANES 3), exactly as every reference cell. Usable in a Slurm allocation (a_train.sbatch / a_eval.sbatch / a_chain.sbatch
# set STAGE and STOP_AFTER) and on a rented box (STAGE=all).
#
#   MISTILL_DURABLE=<tree> MISTILL_ROOT=<root> ST=SmolLM3-3B STAGE=all LOCK=<lock> bash scripts/dt014/a_cell.sh
#   SMOKE=1 KEY=legacy|nearmiss ST=... STAGE=train ...   (8 notes, 1 optimizer step, a log line per step; no lock)
#   CONTROL=1 KEY=legacy ST=Qwen3-4B STAGE=all LOCK=...   (<st>__mech_pctrain_t1__s0: the legacy-key rerun, §A.3 amendment 1)
#
# Recipe = SmolLM3-3B__mech__s0 / Qwen3-4B__mech__s0 config.json: arm mech, --bf16-params, lambda 0.1 / 0.1, terms attn,inter,
# write-norm znote, probe-mode answer (probe_every 0), k 40, heads hd, tau 1, window -1 (the targets' 8), thinking, 2 epochs,
# global batch 8, lr 1e-5, targets DT-000/targets_dtk, mech targets DT-001/targets_mech_dtk, student pools HD-S-<student>;
# SmolLM3-3B: kl uld, yarn 1.0, events token mode (auto); Qwen3-4B: kl topk, yarn 2.0, char mode.
# Progress lines: TRAIN_DONE / TRAIN_FAILED, EVAL_DONE / EVAL_FAILED, CELL_DONE / CHAIN_FAILED, LOCK MISMATCH.
set -uo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}"
D=$MISTILL_DURABLE; cd "$MISTILL_ROOT/repo"
ST="${ST:?SmolLM3-3B or Qwen3-4B}" SEED="${SEED:-0}" KEY="${KEY:-nearmiss}" STAGE="${STAGE:-all}" SMOKE="${SMOKE:-}"
stamp() { date -u +%H:%M:%S; }
if [ -n "$SMOKE" ]; then
  RUN="${ST}__mech_keyfix_smoke_${KEY}__s$SEED"; LIM=8; EP=1; SMK="--log-every 1"
elif [ -n "${CONTROL:-}" ]; then
  # PLAN §A.3 amendment 1 (lead 2026-12-19): the legacy-key rerun at the current code (DT-010's PC-T name), Qwen3-4B
  [ "$KEY" = legacy ] || { echo "the control cell uses KEY=legacy"; exit 2; }
  RUN="${ST}__mech_pctrain_t1__s$SEED"; LIM=""; EP=2; SMK=""
  : "${LOCK:?a real A cell needs LOCK=<lock json>}"
else
  [ "$KEY" = nearmiss ] || { echo "a real A cell uses KEY=nearmiss"; exit 2; }
  RUN="${ST}__mech_keyfix__s$SEED"; LIM=""; EP=2; SMK=""
  : "${LOCK:?a real A cell needs LOCK=<lock json>}"
fi
lock_ok () { [ -n "$SMOKE" ] && return 0
  "$D/envs/mistill/bin/python" scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
case "$ST" in
  Qwen3-4B)   KL=topk; YF=2.0; EM=char ;;
  SmolLM3-3B) KL=uld;  YF=1.0; EM=token ;;
  *) echo "unknown student $ST"; exit 2 ;;
esac
R="$D/artifacts/DT-001/runs/$RUN"; L="$MISTILL_ROOT/slurmlogs"; mkdir -p "$L"
G0=${CUDA_VISIBLE_DEVICES:-0}; G0=${G0%%,*}
echo "[$(stamp)] $RUN stage $STAGE key $KEY on $(hostname) GPU $(nvidia-smi --query-gpu=name --format=csv,noheader -i "$G0" 2>/dev/null); code $(cat SOURCE_REV 2>/dev/null || git rev-parse --short HEAD 2>/dev/null)"
want () { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

if want train && [ ! -f "$R/done" ]; then
  lock_ok
  env OUT_ROOT=DT-001 RUN_NAME="$RUN" STUDENT="$ST" ARM=mech SEED="$SEED" THINKING=1 KL_MODE=$KL YARN_FACTOR=$YF LIMIT="$LIM" \
      MECH_TARGETS="$D/artifacts/DT-001/targets_mech_dtk" STUDENT_HEAD_SETS="$D/artifacts/HD-S-$ST/head_sets_contrast.json" \
      EPOCHS=$EP GLOBAL_BATCH=8 BF16_PARAMS=1 STOP_AFTER="${STOP_AFTER:-0}" STUDENT_DEVICES=1 \
      EXTRA_ARGS="--terms attn,inter --write-norm znote --probe-mode answer --lambda-p1 0.1 --lambda-p2 0.1 --target-key $KEY $SMK" \
      bash slurm/dt_train_body.sh >> "$L/train_$RUN.log" 2>&1
  if [ -f "$R/done" ]; then echo "[$(stamp)] TRAIN_DONE $RUN"
  elif [ "${STOP_AFTER:-0}" != 0 ]; then echo "[$(stamp)] TRAIN_SEGMENT_END $RUN (resubmit to resume)"; exit 0
  else echo "[$(stamp)] TRAIN_FAILED $RUN"; tail -5 "$L/train_$RUN.log"; exit 1; fi
fi
[ -n "$SMOKE" ] && exit 0
if want eval; then
  [ -f "$R/done" ] || { echo "[$(stamp)] EVAL_FAILED $RUN (not trained)"; exit 1; }
  E="$D/artifacts/DT-001/eval/$RUN"
  if [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $RUN (exists)"
  else
    lock_ok
    env SLURM_JOB_ID="${SLURM_JOB_ID:-box$$}" OUT_ROOT=DT-001 RUN_NAME="$RUN" MODEL_PATH="$R/final" SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test \
        THINKING=1 EVENT_MODE=$EM YARN_FACTOR=$YF STOP_AFTER="${STOP_AFTER:-0}" bash slurm/dt_eval_body.sh >> "$L/eval_$RUN.log" 2>&1
    # playbook rules 37 / 65: accept an evaluation by its outputs and its backend, never by its exit code
    if grep -q "falling back to HF generate" "$L/eval_$RUN.log"; then echo "[$(stamp)] EVAL_FAILED $RUN (HF fallback in the log)"; exit 1; fi
    if [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $RUN"
    else echo "[$(stamp)] EVAL_FAILED $RUN (outputs missing)"; tail -5 "$L/eval_$RUN.log"; exit 1; fi
  fi
fi
if want chain; then
  [ -f "$R/done" ] || { echo "[$(stamp)] CHAIN_FAILED $RUN (not trained)"; exit 1; }
  lock_ok
  ARMS="$RUN" STAGES="hds m4" LANES="${LANES:-3}" bash slurm/lambda_dt001_chain.sh >> "$L/chain_$RUN.log" 2>&1
  if grep -q "ARM_DONE $RUN" "$L/chain_$RUN.log" && grep -q "STAGE_DONE $RUN M4" "$L/chain_$RUN.log"; then echo "[$(stamp)] CELL_DONE $RUN"
  else echo "[$(stamp)] CHAIN_FAILED $RUN"; grep -E "FAILED|INCOMPLETE|SKIP" "$L/chain_$RUN.log" | tail -5; exit 1; fi
fi
