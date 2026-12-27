#!/bin/bash
set -euo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"
D=$MISTILL_DURABLE
A=$D/artifacts
O=$A/DT-018/smoke
PY=$D/envs/mistill/bin/python
cd "$MISTILL_ROOT/repo"
trap 'status=$?; printf "%s\n" "$status" > "$O/finish_exit"' EXIT
$PY scripts/dt007/lock.py check --lock "${DT018_LOCK:?set the recovery lock}" --repo .
for LAMBDA in 0.01 0.03; do
  for ARM in attn_only aattn; do
    AATTN_TARGETS="$O/targets_aattn" AATTN_POOL="$O/pools_student.json" \
      SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM="$ARM" bash scripts/dt018/cell.sh
  done
done
$PY scripts/dt018/check_smoke.py --runs "$A/DT-018/runs" --out "$O/TRAINING_SMOKE.json"
bash scripts/dt018/intervention_smoke.sh
printf 'DT018_SMOKE_RECOVERY_OK\n'
