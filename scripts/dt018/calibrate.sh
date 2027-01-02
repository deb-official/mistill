#!/bin/bash
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}" "${DT018_LOCK:?}"
D=$MISTILL_DURABLE
A=$D/artifacts
PY=$D/envs/mistill/bin/python
MULTIPLIERS=${MULTIPLIERS:-$MISTILL_ROOT/repo/results/DT-018_EVENT_MULTIPLIERS.json}
CALIBRATION_OUT=${CALIBRATION_OUT:-$A/DT-018/EVENT_CALIBRATION_VERIFIED.json}
cd "$MISTILL_ROOT/repo"
$PY scripts/dt007/lock.py check --lock "$DT018_LOCK" --repo .
for LAMBDA in 0.01 0.03; do
  EVENT_WEIGHT=$($PY - "$MULTIPLIERS" "$LAMBDA" <<'PY'
import json
import sys
record = json.load(open(sys.argv[1]))
print(format(record["doses"][sys.argv[2]]["multiplier"], ".12g"))
PY
)
  SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM=event_weight EVENT_WEIGHT="$EVENT_WEIGHT" bash scripts/dt018/cell.sh
done
$PY scripts/dt018/calibrate_event.py verify --multipliers "$MULTIPLIERS" \
  --runs "$A/DT-018/runs" --out "$CALIBRATION_OUT"
