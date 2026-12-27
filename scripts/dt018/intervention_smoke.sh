#!/bin/bash
set -euo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"
D=$MISTILL_DURABLE
A=$D/artifacts
O=$A/DT-018/smoke
PY=$D/envs/mistill/bin/python
cd "$MISTILL_ROOT/repo"
$PY scripts/dt007/lock.py check --lock "${DT018_LOCK:-PLAN/locks/DT-018-SMOKE-A1.lock.json}" --repo .
WEIGHT=$($PY -c 'import json,sys; print(format(json.load(open(sys.argv[1]))["doses"]["0.01"]["multiplier_selection"]["selected"], "g"))' "$O/TRAINING_SMOKE.json")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false
for ARM in full attn_only aattn event_weight; do
  W=0
  [ "$ARM" = event_weight ] && W=$WEIGHT
  RUN="SmolLM3-3B__dt018_smoke_${ARM}_l0.01_w${W}__s0"
  $PY scripts/knockin_bins.py --model "$A/DT-018/runs/$RUN/final" --data "$D/data/mimic4/dtk" \
    --run-dir "$A/TR-008" --sets "$A/HD-S-SmolLM3-3B/head_sets_contrast.json" \
    --yarn-factor 1.0 --event-mode token --no-attr --bins 8,40 --limit 1 --split test \
    --out "$O/M4-$ARM" > "$O/m4_$ARM.log" 2>&1
done
$PY - "$O" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
counts = {arm: len(list((root / f"M4-{arm}").glob("*/pass2.done"))) for arm in ("full", "attn_only", "aattn", "event_weight")}
ok = all(count == 1 for count in counts.values())
(root / "INTERVENTION_SMOKE.json").write_text(json.dumps({"completed_notes": counts, "PASS": ok}, indent=1) + "\n")
print(json.dumps({"intervention_smoke": counts, "PASS": ok}))
raise SystemExit(0 if ok else 1)
PY
