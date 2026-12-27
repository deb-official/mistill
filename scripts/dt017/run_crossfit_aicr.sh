#!/bin/bash
# DT-017 primary fold-local donor cross-fit with both NULL rankings and fresh controls.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT017_ROOT:?}" "${DT017_EVAL_FOLD:?}" "${DT017_SETS:?}" "${DT017_SETS_TN:?}" "${DT017_LOCK:?}"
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
python scripts/dt017/knockin_crossfit.py \
  --model "$D/models/Qwen3-14B" --data "$TREE/data/mimic4/tr006_fold$DT017_EVAL_FOLD" --run-dir "$A/TR-006" \
  --stored "$D/artifacts/HD-001" --sets "$DT017_SETS" --sets-tn "$DT017_SETS_TN" \
  --donor-map "$R/internal/donor_primary.json" --out "$A/E-fold$DT017_EVAL_FOLD" \
  ${SHARD:+--shard "$SHARD"} > "$R/logs/e_fold$DT017_EVAL_FOLD.log" 2>&1
python - "$A/E-fold$DT017_EVAL_FOLD" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
done = sum(1 for p in root.iterdir() if (p / "pass_e.done").exists())
print(f"CROSSFIT_DONE {root.name}: {done}/50")
if done != 50:
    raise SystemExit(f"incomplete cross-fit: {done}/50")
PY
