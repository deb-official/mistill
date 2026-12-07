#!/bin/bash
# A config-carrying YaRN copy of a checkpoint: weights symlinked, config.json rewritten with the
# static YaRN parameters mistill.rope would pass as an override. Needed where a model is built
# from its directory with no override hook (TRL's colocated vLLM engine). Usage:
#   scripts/make_yarn_model.sh $DURABLE/models/Qwen3-4B 2   ->  $DURABLE/models/Qwen3-4B-yarn2
set -euo pipefail
SRC="${1:?model dir}"; F="${2:?factor}"; DST="${SRC}-yarn${F}"
mkdir -p "$DST"
for f in "$SRC"/*; do b=$(basename "$f"); [ "$b" = config.json ] && continue; ln -sfn "$f" "$DST/$b"; done
python - "$SRC" "$DST" "$F" <<'PY'
import json, sys
src, dst, f = sys.argv[1], sys.argv[2], float(sys.argv[3])
cfg = json.load(open(f"{src}/config.json"))
assert "rope_parameters" not in cfg or cfg["rope_parameters"].get("rope_type", "default") in ("default", None), "already scaled"
theta = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta")
orig = cfg["max_position_embeddings"]
cfg["rope_parameters"] = {"rope_type": "yarn", "factor": f, "original_max_position_embeddings": orig, "rope_theta": theta}
cfg["max_position_embeddings"] = int(orig * f)
cfg.pop("rope_scaling", None)
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=1)
print(dst, "window", cfg["max_position_embeddings"], "rope", cfg["rope_parameters"])
PY
