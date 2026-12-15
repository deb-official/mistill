#!/bin/bash
# DT-012 (PLAN/DT-012-CONTROLS.md) on a rented box: one cell = its training (skipped if `done` exists), then its evaluation and,
# when CHAIN=1, its own-heads chain (STAGES "hds m4", LANES 3, as every reference cell). The lock is checked before each stage.
# Each recipe is the reference cell's dumped config with only the named difference (§2-§4); the reference is named per kind.
#
#   GPUS=0,1 KIND=smol_fp32 SEED=0 LAM=0.01 EVAL=val CHAIN=0 setsid nohup bash scripts/dt012/box_cell.sh > ~/mistill/logs/cell_<run>.log 2>&1 < /dev/null &
#
# KIND                 run name                                   reference config (only the seed / lambda / precision differs)
#   smol_fp32          SmolLM3-3B__mech_fp32_l<LAM>__s<SEED>       SmolLM3-3B__mech__s0 without --bf16-params, lambda LAM   (§2; 2 GPUs)
#   smol_vanilla_fp32  SmolLM3-3B__vanilla__s<SEED>               SmolLM3-3B__vanilla__s1 (no --thinking, as s0 / s1)      (§2)
#   smol_vanilla_bf16  SmolLM3-3B__vanilla_bf16__s<SEED>          SmolLM3-3B__vanilla_bf16__s0                             (§3)
#   qwen_interonly     Qwen3-4B__mech_interonly_t1__s<SEED>       Qwen3-4B__mech_interonly_t1__s0 (probe every 10, as s0)  (§4)
#   smol_interonly     SmolLM3-3B__mech_interonly_t1__s<SEED>     SmolLM3-3B__mech__s0 with --terms inter                  (§4)
# EVAL: val (the 100 val notes, M1 forced, into eval/<run>: a lambda-grid cell) | test (the 150 test notes into eval/<run>) |
#       test_suffix (test into eval/<run>_test: the grid winner, whose eval/<run> holds its val score) | none.
# Progress lines for the watcher: TRAIN_DONE / TRAIN_FAILED, EVAL_DONE / EVAL_FAILED, CELL_DONE / CHAIN_FAILED, LOCK MISMATCH.
set -uo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"; D=$MISTILL_DURABLE; cd "$D/repo"
KIND="${KIND:?}" SEED="${SEED:?}" GPUS="${GPUS:?}" EVAL="${EVAL:-test}" CHAIN="${CHAIN:-1}"
L="$D/logs"; mkdir -p "$L"; LOCK="$D/artifacts/DT-012/LOCK.json"
stamp() { date -u +%H:%M:%S; }
lock_ok () { "$D/envs/mistill/bin/python" scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
MISTILL_ARGS="--write-norm znote --probe-mode answer"
case "$KIND" in
  smol_fp32)         RUN="SmolLM3-3B__mech_fp32_l${LAM:?}__s$SEED"; ST=SmolLM3-3B; ARM=mech; BF=""; TH=1; EX="--terms attn,inter $MISTILL_ARGS --lambda-p1 $LAM --lambda-p2 $LAM" ;;
  smol_vanilla_fp32) RUN="SmolLM3-3B__vanilla__s$SEED";           ST=SmolLM3-3B; ARM=vanilla; BF=""; TH=""; EX="" ;;
  smol_vanilla_bf16) RUN="SmolLM3-3B__vanilla_bf16__s$SEED";      ST=SmolLM3-3B; ARM=vanilla; BF=1; TH=1; EX="" ;;
  qwen_interonly)    RUN="Qwen3-4B__mech_interonly_t1__s$SEED";   ST=Qwen3-4B;  ARM=mech; BF=1; TH=1; EX="--terms inter $MISTILL_ARGS --lambda-p1 0.1 --lambda-p2 0.1 --probe-every 10" ;;
  smol_interonly)    RUN="SmolLM3-3B__mech_interonly_t1__s$SEED"; ST=SmolLM3-3B; ARM=mech; BF=1; TH=1; EX="--terms inter $MISTILL_ARGS --lambda-p1 0.1 --lambda-p2 0.1" ;;
  *) echo "unknown KIND $KIND"; exit 2 ;;
esac
case "$ST" in Qwen3*) KL=topk; YF=2.0; EM=char ;; *) KL=uld; YF=1.0; EM=token ;; esac
NDEV=$(echo "$GPUS" | tr ',' '\n' | wc -l); G0=${GPUS%%,*}
R="$D/artifacts/DT-001/runs/$RUN"
MECH=(); [ "$ARM" = mech ] && MECH=(MECH_TARGETS="$D/artifacts/DT-001/targets_mech_dtk" STUDENT_HEAD_SETS="$D/artifacts/HD-S-$ST/head_sets_contrast.json")
echo "[$(stamp)] $RUN kind $KIND seed $SEED on GPUs $GPUS ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$G0")); source $(cat SOURCE_REV 2>/dev/null)"
if [ ! -f "$R/done" ]; then
  lock_ok
  env CUDA_VISIBLE_DEVICES="$GPUS" OUT_ROOT=DT-001 RUN_NAME="$RUN" STUDENT="$ST" ARM="$ARM" SEED="$SEED" ${TH:+THINKING=1} KL_MODE=$KL YARN_FACTOR=$YF LIMIT="" \
      "${MECH[@]}" EPOCHS=2 GLOBAL_BATCH=8 ${BF:+BF16_PARAMS=1} STOP_AFTER=0 STUDENT_DEVICES="$NDEV" EXTRA_ARGS="$EX" \
      bash slurm/dt_train_body.sh > "$L/train_$RUN.log" 2>&1
  [ -f "$R/done" ] || { echo "[$(stamp)] TRAIN_FAILED $RUN (no done; tail of $L/train_$RUN.log:)"; tail -5 "$L/train_$RUN.log"; exit 1; }
fi
echo "[$(stamp)] TRAIN_DONE $RUN"
ev () {  # ev <eval name> <data> <traces run> <split> [force_m1]
  local E="$D/artifacts/DT-001/eval/$1"
  if [ -f "$E/metrics.json" ] && { [ "$4" != test ] || [ -f "$E/las.json" ]; } && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $1 (exists)"; return 0; fi
  lock_ok
  env CUDA_VISIBLE_DEVICES="$G0" SLURM_JOB_ID="box$$" OUT_ROOT=DT-001 RUN_NAME="$1" MODEL_PATH="$R/final" SRC_DATA="$2" SRC_RUN="$3" SPLIT="$4" \
      ${5:+FORCE_M1=1} ${TH:+THINKING=1} EVENT_MODE=$EM YARN_FACTOR=$YF STOP_AFTER=0 bash slurm/dt_eval_body.sh > "$L/eval_$1.log" 2>&1
  # rule 37 / 65: accept an evaluation by its outputs and its backend, never by its exit code
  if grep -q "falling back to HF generate" "$L/eval_$1.log"; then echo "[$(stamp)] EVAL_FAILED $1 (HF fallback in the log)"; return 1; fi
  if [ -f "$E/metrics.json" ] && { [ "$4" != test ] || [ -f "$E/las.json" ]; } && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $1"; return 0; fi
  echo "[$(stamp)] EVAL_FAILED $1 (outputs missing)"; tail -5 "$L/eval_$1.log"; return 1
}
case "$EVAL" in
  val)         ev "$RUN" tr006k TR-007 val 1 ;;
  test)        ev "$RUN" dtk TR-008 test ;;
  test_suffix) ev "${RUN}_test" dtk TR-008 test ;;
  none) ;;
esac
if [ "$CHAIN" = 1 ]; then
  lock_ok
  CUDA_VISIBLE_DEVICES="$G0" ARMS="$RUN" STAGES="hds m4" LANES=3 bash slurm/lambda_dt001_chain.sh > "$L/chain_$RUN.log" 2>&1
  if grep -q "ARM_DONE $RUN" "$L/chain_$RUN.log" && grep -q "STAGE_DONE $RUN M4" "$L/chain_$RUN.log"; then echo "[$(stamp)] CELL_DONE $RUN"
  else echo "[$(stamp)] CHAIN_FAILED $RUN"; grep -E "FAILED|INCOMPLETE|SKIP" "$L/chain_$RUN.log" | tail -5; fi
else
  echo "[$(stamp)] CELL_DONE $RUN (no chain)"
fi
