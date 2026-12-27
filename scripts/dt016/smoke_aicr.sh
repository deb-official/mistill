#!/bin/bash
# DT-016 B1 one-note smoke: original full measurement against restricted global-ki measurement on one checkpoint and GPU.
# Required env: MISTILL_DURABLE (read-only source tree), DT016_ROOT (new scratch tree), DT016_MODEL, DT016_SETS.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT016_ROOT:?}" "${DT016_MODEL:?}" "${DT016_SETS:?}"
D=$MISTILL_DURABLE; T=$DT016_ROOT; TREE=$T/tree; A=$TREE/artifacts
mkdir -p "$TREE/data/mimic4" "$A" "$T/root" "$T/logs"
for x in envs models hf_home; do ln -sfn "$D/$x" "$TREE/$x"; done
ln -sfn "$D/data/mimic4/dtk" "$TREE/data/mimic4/dtk"
ln -sfn "$D/artifacts/TR-008" "$A/TR-008"
ln -sfn "$T/repo" "$T/root/repo"
source "$TREE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$TREE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$T/root/repo"
COMMON=(--model "$DT016_MODEL" --data "$TREE/data/mimic4/dtk" --run-dir "$A/TR-008"
        --sets "$DT016_SETS" --yarn-factor "${YARN_FACTOR:-1.0}" --event-mode "${EVENT_MODE:-token}"
        --no-attr --bins 40 --limit "${SMOKE_LIMIT:-1}" --split "${SPLIT:-test}")
START=$(date +%s)
python scripts/knockin_bins.py "${COMMON[@]}" --out "$A/SMOKE-full" > "$T/logs/full.log" 2>&1
FULL_END=$(date +%s)
python scripts/dt016/knockin_cross.py "${COMMON[@]}" --global-ki-only --out "$A/SMOKE-cross" > "$T/logs/cross.log" 2>&1
CROSS_END=$(date +%s)
python scripts/dt016/check_smoke.py --full "$A/SMOKE-full" --cross "$A/SMOKE-cross" \
  --out "$A/SMOKE_RESULT.json" --tolerance "${SMOKE_TOLERANCE:-1e-5}" \
  --full-seconds "$((FULL_END - START))" --cross-seconds "$((CROSS_END - FULL_END))"
