#!/bin/bash
# box_ef_hf.sh <arm> <shard I/N> -- ON a Lambda 1x H100 (80 GB) box: one shard of the DT-003 A1 HF causal half for one arm
# (scripts/rebuttal/plan3/ef_arm.sbatch STAGE=hf run as plain bash; PROMPT_CACHE=fresh so the 14B teacher at N=4 fits 80 GB;
# the reference means are computed first on the staged development notes). TWO PASSES over the same resumable out dir
# (the generator skips finished slots): pass 1 = the primary contrast only (clean, sham, target on the top-40 set), pass 2 = the
# full pre-registered list (both sets; random heads, necessity, random sets) -- measured 2026-10-17 03:30 ET: masked slots run at
# 8.5 steps/s on the students and the ablations hit the 16k cap, so the full list first would have put the primary read on Monday.
# Markers in ~/mistill/logs: ef_hf_<arm>_<I>.pass1 (primary complete; pull-able), .done / .failed. Idempotent and resumable.
#   TAG=pilot_dev30_au2 PREFIX=ef_pilot30a2 bash scripts/rebuttal/plan3/box_ef_hf.sh teacher 0/2
#   PASSES=1 runs only the primary pass; PASSES=2 (default) continues with the full list.
set -uo pipefail
A="${1:?arm}"; SH="${2:?shard I/N}"; I=${SH%%/*}; R=$HOME/mistill; LOGS=$R/logs; mkdir -p "$LOGS"
TAG="${TAG:-pilot_dev30_au2}"; PREFIX="${PREFIX:-ef_pilot30a2}"; PASSES="${PASSES:-2}"; HS=$R/artifacts
export MISTILL_DURABLE=$R MISTILL_ROOT=$R USER=${USER:-ubuntu} TMPDIR=/tmp
export TORCH_CUDNN_SDPA_ENABLED=0     # belt and braces: the generator also calls torch.backends.cuda.enable_cudnn_sdp(False)
cd "$R/repo"
rm -f "$LOGS/ef_hf_${A}_$I.failed"
case "$A" in
  teacher) PRIMARY_SETS="--set top40=@$HS/HD-002/head_sets_contrast.json:P2C:40" ;;
  base)    PRIMARY_SETS="--set top40=@$HS/HD-S-Qwen3-4B/head_sets_contrast.json:P2C:40" ;;
  *)       PRIMARY_SETS="--set top40=@$HS/HD-S-$A/head_sets_contrast.json:P2C:40" ;;
esac
case "$TAG" in efconf*)                               # EF-conf (memo A1 §1b item 8): clean / sham / target on every accepted case, primary pass only;
  PASSES="${PASSES_OVERRIDE:-1}"                      # the teacher also on the named pair L30H11 + L38H39; secondary interventions only if budget remains
  export MISTILL_KEYMASK_FAST="${MISTILL_KEYMASK_FAST:-1}"   # lock §1b item 6: the decode fast path ON for Stage 7 (per-slot provenance keymask_fast)
  [ "$A" = teacher ] && PRIMARY_SETS="--set named=L30H11,L38H39 $PRIMARY_SETS" ;;
esac
PRIMARY_SETS="${PRIMARY_SETS_OVERRIDE:-$PRIMARY_SETS}"
LOGF="$LOGS/ef_hf_${A}_$I.log"
echo "[$(date -Is)] box ef_hf $A shard $SH tag $TAG passes $PASSES on $(hostname); $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
run_pass() {  # $1 = label, then env overrides via INTERVENTIONS / SETS already exported by the caller
  echo "[$(date -Is)] pass $1 start (interventions ${INTERVENTIONS:-default}; sets ${SETS:-default})" | tee -a "$LOGF"
  ARM="$A" TAG="$TAG" PREFIX="$PREFIX" N="${N:-4}" STAGE=hf DRAWS="${DRAWS:-1}" REGIME="${REGIME:-decode}" STOP_AFTER=0 \
    SHARD="$SH" PROMPT_CACHE="${PROMPT_CACHE:-fresh}" LEDGER="$R/artifacts/REBUTTAL/A1/$TAG/approval_ledger.csv" \
    bash scripts/rebuttal/plan3/ef_arm.sbatch >> "$LOGF" 2>&1
  tail -c 4000 "$LOGF" | grep -q "done: .*generation wall"
}
# pass 1: the primary contrast on the primary set
if [ ! -f "$LOGS/ef_hf_${A}_$I.pass1" ]; then
  if INTERVENTIONS=clean,sham,target SETS="$PRIMARY_SETS" run_pass primary; then
    touch "$LOGS/ef_hf_${A}_$I.pass1"; echo "[$(date -Is)] PASS1_DONE $A $SH (primary contrast complete; shard pull-able)"
  else
    echo "HF_FAILED pass1 $(date -Is)" > "$LOGS/ef_hf_${A}_$I.failed"; echo "[$(date -Is)] BOX_FAILED $A $SH pass 1"; exit 1
  fi
fi
if [ "$PASSES" -lt 2 ]; then touch "$LOGS/ef_hf_${A}_$I.done"; echo "[$(date -Is)] BOX_DONE $A $SH (primary pass only)"; exit 0; fi
# pass 2: the full pre-registered list (both sets, random heads, necessity, random sets); finished slots are skipped
if run_pass full; then
  touch "$LOGS/ef_hf_${A}_$I.done"; echo "[$(date -Is)] BOX_DONE $A $SH"
else
  echo "HF_FAILED pass2 $(date -Is)" > "$LOGS/ef_hf_${A}_$I.failed"; echo "[$(date -Is)] BOX_FAILED $A $SH pass 2"; exit 1
fi
