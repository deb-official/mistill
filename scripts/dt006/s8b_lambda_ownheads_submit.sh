#!/bin/bash
# DT-006 Stage 1b-λ (2026-11-08): submit the own-heads chain on the λ-re-selected 8B arm (the PICK ONLY; memo
# reviews/results/DT-006-8B-lambda.md, lock PLAN/locks/DT-006-8B-LAMBDA.lock.json amendment_3):
#   HD-S (scripts/dt006/s8b_lambda_ownheads.sbatch, NGPU H200s) -> HD-S readout (-p short) -> M4 (NGPU H200s, afterany) -> M4 readout.
# The readouts are Stage 1b's (slurm/hd001_readout.aicr.sbatch, slurm/hd001_knockin_readout.aicr.sbatch, WANT=150). Idempotent.
#   source slurm/site-explorer.sh && ARM=Qwen3-8B__mech_l<λ*>__s0 bash scripts/dt006/s8b_lambda_ownheads_submit.sh
set -euo pipefail
: "${ARM:?set ARM=<the picked cell>}"
case "$ARM" in Qwen3-8B__mech_l0.1__s0) echo "λ* = 0.1 is Stage 1's cell: its chain exists (outcome B) -- nothing to submit"; exit 0;; esac
D="${MISTILL_DURABLE:?source slurm/site-explorer.sh}"; cd "$MISTILL_ROOT/repo"
export MISTILL_COMMIT=$(git rev-parse --short HEAD) PREFIX="${PREFIX:-M6-}" ARM
NGPU="${NGPU:-4}"; PART="${PART:-gpu}"; T_HDS="${T_HDS:-04:00:00}"; T_M4="${T_M4:-03:00:00}"
SB="sbatch --parsable -p $PART --gres=gpu:h200:$NGPU --cpus-per-task=$((12 * NGPU)) --mem=$((40 * NGPU))G"; RO="sbatch --parsable -p short"
A="$D/artifacts"; jid () { cut -d';' -f1; }
[ -f "$A/DT-001/runs/$ARM/done" ] && [ -f "$A/DT-001/runs/$ARM/final/config.json" ] || { echo "no finished checkpoint for $ARM on Explorer"; exit 1; }
if [ -f "$A/${PREFIX}$ARM/faithfulness2.json" ] && [ "$(ls "$A/${PREFIX}$ARM"/*/pass2.done 2>/dev/null | wc -l)" -ge 150 ]; then echo "$ARM: M4 complete -- nothing to submit"; exit 0; fi
deps=""; h=""
if [ ! -f "$A/HD-S-$ARM/head_sets_contrast.json" ]; then
  h=$(STAGE=hds $SB --time="$T_HDS" -J s8blhds scripts/dt006/s8b_lambda_ownheads.sbatch | jid)
  r=$(OUT_NAME="HD-S-$ARM" SRC_DATA=tr006k $RO --dependency=afterany:$h -J "hdsr_$ARM" slurm/hd001_readout.aicr.sbatch | jid); deps=":$r"
fi
m=$(STAGE=m4 $SB --time="$T_M4" ${deps:+--dependency="afterany${deps}"} -J s8blm4 scripts/dt006/s8b_lambda_ownheads.sbatch | jid)
rr=$(OUT_NAME="${PREFIX}$ARM" WANT=150 $RO --dependency=afterany:$m -J "m4r_$ARM" slurm/hd001_knockin_readout.aicr.sbatch | jid)
echo "$ARM: HD-S ${h:-(sets exist)} -> readout ${deps#:} -> M4 $m -> readout $rr  ($NGPU x H200 on $PART; commit $MISTILL_COMMIT; submitted $(date -Is))"
