#!/bin/bash
# DT-017 fold-specific attribution with exact coverage, followed by top-letter NULL when STAGE=null.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT017_ROOT:?}" "${DT017_SOURCE_FOLD:?}" "${DT017_LOCK:?}" "${STAGE:?}"
D=$MISTILL_DURABLE; R=$DT017_ROOT; TREE=$R/tree; A=$TREE/artifacts
mkdir -p "$TREE/data/mimic4" "$A" "$R/logs"
for x in envs models hf_home; do ln -sfn "$D/$x" "$TREE/$x"; done
ln -sfn "$R/data/fold$DT017_SOURCE_FOLD" "$TREE/data/mimic4/tr006_fold$DT017_SOURCE_FOLD"
ln -sfn "$D/artifacts/TR-006" "$A/TR-006"
source "$TREE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$TREE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R/repo"
case "$STAGE" in attribution|null) ;; *) echo "STAGE must be attribution or null"; exit 2 ;; esac
python scripts/dt007/lock.py check --lock "$DT017_LOCK" --repo .
START=$(date +%s)
if [ "$STAGE" = attribution ]; then
  OUT="HDX-fold$DT017_SOURCE_FOLD"
  python scripts/dt017/attribute_crossfit.py \
    --model "$D/models/Qwen3-14B" --data "$TREE/data/mimic4/tr006_fold$DT017_SOURCE_FOLD" --run-dir "$A/TR-006" \
    --out "$A/$OUT" --mode full --exact-topk 64 --exact-global 16 --extra-random 16 --extra-seed 0 \
    --exact-kinds P1,P2,P2C,NULL --limit "${LIMIT:-0}" ${SHARD:+--shard "$SHARD"} > "$R/logs/$OUT.log" 2>&1
  DONE_NAME=attr.npz
else
  OUT="NTX-fold$DT017_SOURCE_FOLD"
  python scripts/dt017/null_top_crossfit.py \
    --model "$D/models/Qwen3-14B" --data "$TREE/data/mimic4/tr006_fold$DT017_SOURCE_FOLD" --run-dir "$A/TR-006" \
    --stored "$A/HDX-fold$DT017_SOURCE_FOLD" --out "$A/$OUT" --exact-topk 64 --exact-global 16 \
    --extra-random 16 --extra-seed 0 --limit "${LIMIT:-0}" ${SHARD:+--shard "$SHARD"} > "$R/logs/$OUT.log" 2>&1
  DONE_NAME=null_top.done
fi
END=$(date +%s)
python - "$A/$OUT" "$DONE_NAME" "${LIMIT:-0}" "$START" "$END" <<'PY'
from pathlib import Path
import json, sys
root, marker, limit, start, end = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
expected = limit or 50
done = sum(1 for p in root.iterdir() if (p / marker).exists())
print(f"STAGE_DONE {root.name}: {done}/{expected}; seconds={end-start}")
if done != expected:
    raise SystemExit(f"incomplete stage: {done}/{expected}")
(root / "stage_seconds.json").write_text(json.dumps({"seconds": end-start, "notes": done}))
PY
