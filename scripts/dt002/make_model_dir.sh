#!/bin/bash
# make_model_dir.sh [SRC=QwQ-32B] [DST=QwQ-32B-dt002] -- builds $DURABLE/models/$DST for DT-002's teacher-side passes
# (PLAN/DT-002-QWQ.md D8): symlinks to every file of models/$SRC plus a copied tokenizer_config.json whose chat template
# omits the trailing "<think>\n" of the generation prompt. QwQ's template emits the think tag inside the prompt, so its
# saved traces carry only "</think>"; TR-009's traces are normalized to "<think>\n" + text (tr009_normalize.py) and the
# teacher is driven through this dir, so prompt + trace tokenizes exactly as at generation time (the tag moves across
# the boundary; same ids). Idempotent. Needs MISTILL_DURABLE (source slurm/site-<host>.sh).
set -euo pipefail
D=${MISTILL_DURABLE:?set MISTILL_DURABLE (source slurm/site-aicr.sh or site-explorer.sh)}
SRC=$D/models/${1:-QwQ-32B}; DST=$D/models/${2:-QwQ-32B-dt002}
[ -d "$SRC" ] || { echo "no source model dir $SRC"; exit 1; }
SRCR=$(readlink -f "$SRC")
mkdir -p "$DST"
for f in "$SRCR"/*; do b=$(basename "$f"); [ "$b" = tokenizer_config.json ] && continue; ln -sfn "$f" "$DST/$b"; done
python3 - "$SRCR/tokenizer_config.json" "$DST/tokenizer_config.json" <<'EOF'
import json, sys
src, dst = sys.argv[1:3]
c = json.load(open(src)); t = c["chat_template"]
old = "{{- '<|im_start|>assistant\\n<think>\\n' }}"      # the Jinja literal as QwQ-32B ships it
new = "{{- '<|im_start|>assistant\\n' }}"
assert t.count(old) == 1, "QwQ chat template tail not as expected; inspect tokenizer_config.json before trimming"
c["chat_template"] = t.replace(old, new)
c["_dt002_note"] = ("generation prompt without the trailing <think>\\n (PLAN/DT-002-QWQ.md D8); every other file is a "
                    "symlink to the source model; built by scripts/dt002/make_model_dir.sh")
json.dump(c, open(dst, "w"), indent=2, ensure_ascii=False)
print("template trimmed:", dst)
EOF
n=0; for f in "$DST"/model-*.safetensors; do [ -e "$f" ] || { echo "dangling $f"; exit 1; }; n=$((n+1)); done
echo "$DST: $n weight shards resolve, $(ls "$DST" | wc -l) entries, source $SRCR"
