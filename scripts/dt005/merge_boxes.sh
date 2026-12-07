#!/bin/bash
# ON AICR: merge box3 / box4 / box5 / box6 pulls (artifacts/DT-005/_box/<box>/artifacts/DT-005/bigcodebench_tci) into the canonical tree; the
# read-backs carried for other tasks (_carry/<task>/...) go to artifacts/DT-005/<task>/...; then verify containment by size.
set -uo pipefail
A=${AICR_DURABLE}/artifacts/DT-005
for b in box3 box4 box5 box6; do
  S=$A/_box/$b/artifacts/DT-005/bigcodebench_tci
  [ -d "$S" ] || { echo "$b: no pull"; continue; }
  mkdir -p "$A/bigcodebench_tci"
  rsync -a --exclude _carry "$S/" "$A/bigcodebench_tci/"
  if [ -d "$S/_carry" ]; then
    for t in $(ls "$S/_carry"); do mkdir -p "$A/$t"; rsync -a "$S/_carry/$t/" "$A/$t/"; done
  fi
done
for b in box3 box4 box5 box6; do
  S=$A/_box/$b/artifacts/DT-005/bigcodebench_tci; [ -d "$S" ] || continue
  m=0; n=0
  while read -r rel size; do
    n=$((n + 1))
    case "$rel" in _carry/*) dst="$A/${rel#_carry/}";; *) dst="$A/bigcodebench_tci/$rel";; esac
    if [ ! -f "$dst" ] || [ "$(stat -c %s "$dst")" != "$size" ]; then m=$((m + 1)); echo "MISSING $dst"; fi
  done < <(cd "$S" && find . -type f -printf '%P %s\n')
  echo "$b: $n files; missing/different in the canonical tree: $m"
done
echo MERGE_DONE
