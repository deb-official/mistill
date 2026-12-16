#!/bin/bash
# DT-012 Part T: one GPU's worker on a box. Reads QUEUE (lines "VARIANT ST SEED", in order: seed 0 of every cell first, then
# seeds 1-2) and runs each cell that no other worker has claimed (mkdir $D/claims/<VARIANT>.<ST>.s<SEED>, atomic) through
# scripts/dt012/box_cell_t.sh: TRAINING ONLY by default (EVAL=none CHAIN=0; the test evaluation and the own-heads chain run on
# AICR after the verified pull-back, scripts/dt012/lambda_pullback_t.sh; EVAL=test CHAIN=1 runs them on the box), all bf16 at lambda 0.1 with REF = <ST>__mech__s<SEED>
# (PLAN/DT-012-T.md §2, option C). Workers on one box share the claims, so a free GPU takes the next unclaimed cell.
#   GPU=0 QUEUE=~/dt012t/mistill/queue_C.txt setsid nohup bash ~/dt012t/mistill/repo/scripts/dt012/box_queue_t.sh \
#       > ~/dt012t/mistill/logs/worker_gpu0.log 2>&1 < /dev/null &
# Stops on a lock mismatch (box_cell_t.sh exit 3); a failed or refused cell is logged and the worker goes on.
set -uo pipefail
D="${DT012T_ROOT:-$HOME/dt012t/mistill}"; GPU="${GPU:?}"; QUEUE="${QUEUE:?}"
mkdir -p "$D/claims" "$D/logs"
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
while read -r V ST SEED; do
  case "$V" in ""|\#*) continue ;; esac
  mkdir "$D/claims/$V.$ST.s$SEED" 2>/dev/null || continue
  echo "$GPU $(hostname) $(stamp)" > "$D/claims/$V.$ST.s$SEED/by"
  echo "[$(stamp)] CLAIM $V $ST s$SEED on GPU $GPU"
  GPUS="$GPU" VARIANT="$V" ST="$ST" PREC=bf16 LAM=0.1 SEED="$SEED" REF="${ST}__mech__s$SEED" EVAL="${EVAL:-none}" CHAIN="${CHAIN:-0}" \
    bash "$D/repo/scripts/dt012/box_cell_t.sh" >> "$D/logs/cell_${V}_${ST}_s$SEED.log" 2>&1 < /dev/null
  rc=$?
  echo "[$(stamp)] END $V $ST s$SEED rc=$rc ($(grep -E 'CELL_DONE|FAILED|REFUSED|MISMATCH' "$D/logs/cell_${V}_${ST}_s$SEED.log" | tail -1))"
  [ "$rc" = 3 ] && { echo "[$(stamp)] LOCK MISMATCH: worker stops"; exit 3; }
done < "$QUEUE"
echo "[$(stamp)] QUEUE_DONE GPU $GPU"
