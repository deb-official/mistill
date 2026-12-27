#!/bin/bash
# DT-016 B1 Slurm-array entry point: map one array index to its locked cell.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT016_ROOT:?}" "${DT016_LOCK:?}" "${SLURM_ARRAY_TASK_ID:?}"
cd "$DT016_ROOT/repo"
ROW=$(python scripts/dt016/cross_manifest.py cell --manifest PLAN/locks/DT-016-CROSS-B1-MANIFEST.json --index "$SLURM_ARRAY_TASK_ID")
IFS=$'\t' read -r CELL MODEL SETS MODEL_ROOT <<< "$ROW"
export DT016_CELL="$CELL"
case "$MODEL_ROOT" in
  shared) export DT016_MODEL="$MISTILL_DURABLE/artifacts/$MODEL" ;;
  dt012_boxB) export DT016_MODEL="${DT016_BOXB_ARTIFACTS:?set DT016_BOXB_ARTIFACTS}/$MODEL" ;;
  *) echo "unknown model root: $MODEL_ROOT"; exit 2 ;;
esac
export DT016_SETS="$MISTILL_DURABLE/artifacts/$SETS"
bash scripts/dt016/run_cross_aicr.sh
