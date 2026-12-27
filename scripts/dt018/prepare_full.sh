#!/bin/bash
set -euo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}" "${DT018_LOCK:?}"
D=$MISTILL_DURABLE
A=$D/artifacts
O=$A/DT-018
PY=$D/envs/mistill/bin/python
cd "$MISTILL_ROOT/repo"
$PY scripts/dt007/lock.py check --lock "$DT018_LOCK" --repo .
mkdir -p "$O"
[ ! -e "$O/PREPARE_FULL.json" ] || { echo "full preparation result already exists"; exit 2; }
START=$(date +%s)
for SIDE in student teacher; do
  $PY scripts/dt018/rank_attention.py rank --side "$SIDE" \
    --teacher-model "$D/models/Qwen3-14B" --student-model "$D/models/SmolLM3-3B" \
    --teacher-tokenizer "$D/models/Qwen3-14B" --student-tokenizer "$D/models/SmolLM3-3B" \
    --data "$D/data/mimic4/tr006k" --traces "$A/TR-007" --split "" --teacher-thinking \
    --out "$O/ranking_${SIDE}_part.json"
  $PY scripts/dt018/rank_attention.py merge --parts "$O/ranking_${SIDE}_part.json" --out "$O/ranking_${SIDE}.json"
  $PY scripts/dt018/rank_attention.py pools --ranking "$O/ranking_${SIDE}.json" --out "$O/pools_${SIDE}.json"
done
$PY scripts/dt018/build_aattn_targets.py --ranked "$A/DT-001/targets_mech_dtk" \
  --pool-file "$O/pools_teacher.json" --data "$D/data/mimic4/dtk" --traces "$A/TR-008" \
  --model "$D/models/Qwen3-14B" --out "$O/targets_aattn"
$PY - "$A" "$O" "$START" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path
A, O, start = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
notes = {}
for side in ("student", "teacher"):
    ranking = json.loads((O / f"ranking_{side}.json").read_text())
    notes[side] = ranking["notes"] + ranking["empty_notes"]
    if notes[side] != 100:
        raise ValueError(f"{side}: expected all 100 established validation traces")
targets = len(list((O / "targets_aattn").glob("*.mech.pt")))
reference = len(list((A / "DT-001/targets_mech_dtk").glob("*.mech.pt")))
if targets != reference or targets != 493:
    raise ValueError(f"A-attn target coverage is {targets}, reference is {reference}, expected 493")
result = {"format": "dt018_prepare_full_v1", "validation_traces": notes, "targets": targets,
          "reference_targets": reference, "seconds": time.time() - start,
          "pool_sha256": {side: hashlib.sha256((O / f"pools_{side}.json").read_bytes()).hexdigest()
                          for side in ("student", "teacher")},
          "PASS": True}
(O / "PREPARE_FULL.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result))
PY
