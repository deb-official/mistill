#!/bin/bash
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}" "${DT018_LOCK:?}" "${NODE:?}"
[ "${SLURMD_NODENAME:-}" = "$NODE" ] || { echo "calibration must run on $NODE"; exit 2; }
D=$MISTILL_DURABLE
A=$D/artifacts
O=$A/DT-018
PY=$D/envs/mistill/bin/python
BASE=$MISTILL_ROOT/repo/results/DT-018_EVENT_MULTIPLIERS.json
SOURCE=$MISTILL_ROOT/repo/results/DT-018_EVENT_CALIBRATION_A1_AICR.json
DERIVED=$O/EVENT_MULTIPLIERS_A4.json
VERIFIED=$O/EVENT_CALIBRATION_VERIFIED_A4.json
cd "$MISTILL_ROOT/repo"
$PY scripts/dt007/lock.py check --lock "$DT018_LOCK" --repo .
[ ! -e "$DERIVED" ] || { echo "derived multiplier result already exists"; exit 2; }
[ ! -e "$VERIFIED" ] || { echo "verification result already exists"; exit 2; }
for LAMBDA in 0.01 0.03; do
  SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM=full bash scripts/dt018/cell.sh
done
$PY scripts/dt018/calibrate_event.py derive-runtime --base-multipliers "$BASE" \
  --source-verification "$SOURCE" --runs "$A/DT-018/runs" --node "$NODE" --out "$DERIVED"
MULTIPLIERS="$DERIVED" CALIBRATION_OUT="$VERIFIED" bash scripts/dt018/calibrate.sh
