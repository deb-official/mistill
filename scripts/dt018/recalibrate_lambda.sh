#!/bin/bash
set -euo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"
: "${DT018_LOCK:?}"
[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" -eq 1 ] || { echo "exactly one GPU is required"; exit 2; }
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H100 || { echo "an H100 is required"; exit 2; }
D=$MISTILL_DURABLE
A=$D/artifacts
O=$A/DT-018
PY=$D/envs/mistill/bin/python
NODE=$(hostname)
DERIVED=$O/EVENT_MULTIPLIERS_A5.json
VERIFIED=$O/EVENT_CALIBRATION_VERIFIED_A5.json
cd "$MISTILL_ROOT/repo"
$PY scripts/dt007/lock.py check --lock "$DT018_LOCK" --repo .
[ ! -e "$DERIVED" ] || { echo "derived multiplier result already exists"; exit 2; }
[ ! -e "$VERIFIED" ] || { echo "verification result already exists"; exit 2; }
for LAMBDA in 0.01 0.03; do
  SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM=full bash scripts/dt018/cell.sh
done
for LAMBDA in 0.01 0.03; do
  SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM=event_weight EVENT_WEIGHT=2 bash scripts/dt018/cell.sh
done
$PY scripts/dt018/calibrate_event.py derive-fresh --runs "$A/DT-018/runs" --node "$NODE" --out "$DERIVED"
MULTIPLIERS="$DERIVED" CALIBRATION_OUT="$VERIFIED" bash scripts/dt018/calibrate.sh
