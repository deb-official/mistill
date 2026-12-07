#!/bin/bash
# merge_reassess.sh -- ON AICR: the reassessment boxes' pulls (artifacts/DT-005/_box/<box>/artifacts/DT-005/reassess/_carry/<task>/...)
# into the canonical tree (artifacts/DT-005/<task>/...; every name is new, nothing is overwritten), then containment by size.
# Usage: merge_reassess.sh box7 box8                                  every entry of each pull
#        merge_reassess.sh box7 'box8=eurlex/ST-*,bigcodebench/ST-*'  only these <task>/<entry> globs of a box still running: a step
#                                                                     pulled half-way must not be merged (--ignore-existing keeps the partial copy)
set -uo pipefail
A=${AICR_DURABLE}/artifacts/DT-005
for spec in "$@"; do
  b=${spec%%=*}; S=$A/_box/$b/artifacts/DT-005/reassess/_carry; [ -d "$S" ] || { echo "$b: no pull"; continue; }
  if [[ $spec == *=* ]]; then IFS=, read -ra P <<< "${spec#*=}"; else P=("*/*"); fi
  ents=(); for p in "${P[@]}"; do ents+=($(cd "$S" && compgen -G "$p")); done
  [ ${#ents[@]} -gt 0 ] || { echo "$b: nothing matched ${P[*]}"; continue; }
  for e in "${ents[@]}"; do mkdir -p "$A/$(dirname "$e")"; rsync -a --ignore-existing "$S/$e" "$A/$(dirname "$e")/"; done
  m=0; n=0
  while read -r rel size; do
    n=$((n + 1)); dst="$A/$rel"
    if [ ! -f "$dst" ] || [ "$(stat -c %s "$dst")" != "$size" ]; then m=$((m + 1)); echo "MISSING $dst"; fi
  done < <(cd "$S" && find "${ents[@]}" -type f -printf '%p %s\n')
  echo "$b: ${#ents[@]} entries, $n files; missing/different in the canonical tree: $m"
done
echo MERGE_DONE
