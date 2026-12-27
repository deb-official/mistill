#!/bin/bash
# DT-017 build random-letter and top-letter rankings from completed fold attribution.
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${DT017_ROOT:?}" "${DT017_SOURCE_FOLD:?}" "${DT017_LOCK:?}"
D=$MISTILL_DURABLE; R=$DT017_ROOT; A=$R/tree/artifacts
source "$D/envs/mistill/bin/activate"
cd "$R/repo"
python scripts/dt007/lock.py check --lock "$DT017_LOCK" --repo .
python scripts/read_attribution.py --contrast --run-dir "$A/HDX-fold$DT017_SOURCE_FOLD" \
  --out "$A/HDX-fold$DT017_SOURCE_FOLD/head_sets_contrast.json" > "$R/logs/rank_fold$DT017_SOURCE_FOLD.log" 2>&1
python scripts/dt015/rerank_null.py --stored "$A/HDX-fold$DT017_SOURCE_FOLD" --null "$A/NTX-fold$DT017_SOURCE_FOLD" \
  --out "$A/NTX-fold$DT017_SOURCE_FOLD-rerank" >> "$R/logs/rank_fold$DT017_SOURCE_FOLD.log" 2>&1
python - "$A/HDX-fold$DT017_SOURCE_FOLD/head_sets_contrast.json" "$A/NTX-fold$DT017_SOURCE_FOLD-rerank/head_sets_contrast_topnull.json" <<'PY'
from pathlib import Path
import sys
for name in sys.argv[1:]:
    path = Path(name)
    if not path.is_file():
        raise SystemExit(f"missing ranking {path}")
print("RANKINGS_DONE")
PY
