#!/bin/bash
set -euo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"
D=$MISTILL_DURABLE
A=$D/artifacts
O=$A/DT-018/smoke
mkdir -p "$O"
trap 'status=$?; printf "%s\n" "$status" > "$O/exit"' EXIT
PY=$D/envs/mistill/bin/python
cd "$MISTILL_ROOT/repo"
export DT018_LOCK=${DT018_LOCK:-PLAN/locks/DT-018-SMOKE-A1.lock.json}
$PY scripts/dt007/lock.py check --lock "$DT018_LOCK" --repo .
mkdir -p "$O"
for SIDE in student teacher; do
  $PY scripts/dt018/rank_attention.py rank --side "$SIDE" \
    --teacher-model "$D/models/Qwen3-14B" --student-model "$D/models/SmolLM3-3B" \
    --teacher-tokenizer "$D/models/Qwen3-14B" --student-tokenizer "$D/models/SmolLM3-3B" \
    --data "$D/data/mimic4/tr006k" --traces "$A/TR-007" --split "" --teacher-thinking \
    --limit 1 --out "$O/rank_$SIDE.json"
  $PY scripts/dt018/rank_attention.py merge --parts "$O/rank_$SIDE.json" --out "$O/ranking_$SIDE.json"
  $PY scripts/dt018/rank_attention.py pools --ranking "$O/ranking_$SIDE.json" --out "$O/pools_$SIDE.json"
done
$PY scripts/dt018/build_aattn_targets.py --ranked "$A/DT-001/targets_mech_dtk" \
  --pool-file "$O/pools_teacher.json" --data "$D/data/mimic4/dtk" --traces "$A/TR-008" \
  --model "$D/models/Qwen3-14B" --out "$O/targets_aattn" --limit 8
for LAMBDA in 0.01 0.03; do
  for ARM in full attn_only aattn; do
    AATTN_TARGETS="$O/targets_aattn" AATTN_POOL="$O/pools_student.json" \
      SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM="$ARM" bash scripts/dt018/cell.sh
  done
  for EVENT_WEIGHT in 1.5 2 3 4 6 8; do
    SMOKE=1 SEED=0 LAMBDA="$LAMBDA" ARM=event_weight EVENT_WEIGHT="$EVENT_WEIGHT" bash scripts/dt018/cell.sh
  done
done
$PY scripts/dt018/check_smoke.py --runs "$A/DT-018/runs" --out "$O/TRAINING_SMOKE.json"
bash scripts/dt018/intervention_smoke.sh
printf 'DT018_SMOKE_OK\n'
