#!/bin/bash
# ef_freeze_authored.sh -- ON AICR: freeze the author's flipped notes by hash BEFORE any generation (memo A1 §1.1a item 6 /
# §1b item 3). Writes <authored>/FROZEN.txt = `sha256sum efc_*/note_flipped.txt` (verified by `ef_build_cohort.py authored`
# with sha256sum -c) and FROZEN.meta (time, host, counts). Refuses to overwrite an existing FROZEN.txt. Prints counts only.
#   bash scripts/rebuttal/plan3/ef_freeze_authored.sh [authored_dir]
set -euo pipefail
AUTH="${1:-${AICR_DURABLE}/artifacts/REBUTTAL/A1/efconf_prop/authored}"
cd "$AUTH"
if [ -e FROZEN.txt ]; then echo "FROZEN.txt exists ($(wc -l < FROZEN.txt) lines) -- not overwriting"; exit 1; fi
n=0; ch=0
for d in efc_*/; do n=$((n+1)); cmp -s "$d/note_original.txt" "$d/note_flipped.txt" || ch=$((ch+1)); done
sha256sum efc_*/note_flipped.txt > FROZEN.txt
printf 'frozen_at=%s\nhost=%s\ncases=%d\nchanged=%d\nidentical=%d\nfrozen_txt_sha256=%s\n' "$(date '+%F %T %Z')" "$(hostname)" "$n" "$ch" "$((n-ch))" "$(sha256sum FROZEN.txt | cut -c1-64)" > FROZEN.meta
cat FROZEN.meta
