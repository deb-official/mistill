#!/bin/bash
# DT-016 B1 one cell: restricted fixed-ranking knock-in on the shared 150-note test set.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT016_ROOT:?}" "${DT016_CELL:?}" "${DT016_MODEL:?}" "${DT016_SETS:?}"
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
python scripts/dt007/lock.py check --lock "${DT016_LOCK:?}" --repo .
python scripts/dt016/knockin_cross.py \
  --model "$DT016_MODEL" --data "$TREE/data/mimic4/dtk" --run-dir "$A/TR-008" \
  --sets "$DT016_SETS" --yarn-factor "${YARN_FACTOR:-1.0}" --event-mode "${EVENT_MODE:-token}" \
  --no-attr --bins 40 --global-ki-only --limit "${LIMIT:-0}" --split "${SPLIT:-test}" --stop-after "${STOP_AFTER:-0}" \
  ${SHARD:+--shard "$SHARD"} --out "$A/$DT016_CELL" > "$T/logs/$DT016_CELL.log" 2>&1
python - "$A/$DT016_CELL" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
done = sum(1 for p in root.iterdir() if (p / "pass2.done").exists())
print(f"CELL_DONE {root.name}: {done} notes")
if done != 150:
    raise SystemExit(f"incomplete cell: {done}/150")
PY
