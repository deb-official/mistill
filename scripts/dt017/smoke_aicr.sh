#!/bin/bash
# DT-017 one-note fold-local donor and fresh-control smoke.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT017_ROOT:?}" "${DT017_EVAL_FOLD:?}" "${DT017_LOCK:?}"
D=$MISTILL_DURABLE; R=$DT017_ROOT; TREE=$R/tree; A=$TREE/artifacts
mkdir -p "$TREE/data/mimic4" "$A" "$R/logs"
for x in envs models hf_home; do ln -sfn "$D/$x" "$TREE/$x"; done
ln -sfn "$R/data/fold$DT017_EVAL_FOLD" "$TREE/data/mimic4/tr006_fold$DT017_EVAL_FOLD"
ln -sfn "$D/artifacts/TR-006" "$A/TR-006"
source "$TREE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$TREE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R/repo"
python scripts/dt007/lock.py check --lock "$DT017_LOCK" --repo .
START=$(date +%s)
python scripts/dt017/knockin_crossfit.py \
  --model "$D/models/Qwen3-14B" --data "$TREE/data/mimic4/tr006_fold$DT017_EVAL_FOLD" --run-dir "$A/TR-006" \
  --stored "$D/artifacts/HD-001" --sets "$D/artifacts/HD-001/head_sets_contrast.json" \
  --donor-map "$R/internal/donor_primary.json" --out "$A/SMOKE-fold$DT017_EVAL_FOLD" \
  --limit "${SMOKE_LIMIT:-1}" > "$R/logs/smoke_fold$DT017_EVAL_FOLD.log" 2>&1
END=$(date +%s)
python scripts/dt017/check_smoke.py --new "$A/SMOKE-fold$DT017_EVAL_FOLD" --stored "$D/artifacts/HD-001" \
  --out "$A/SMOKE_RESULT_fold$DT017_EVAL_FOLD.json" --seconds "$((END - START))"
