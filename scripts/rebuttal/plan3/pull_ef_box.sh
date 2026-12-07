#!/bin/bash
# pull_ef_box.sh <user@ip> <arm> <I> [tag] -- ON AICR: pull one Lambda box's SHARD of the DT-003 A1 HF causal half into
# artifacts/REBUTTAL/A1/<tag>/hf_shards/<arm>/shard<I>/ (refuses a non-empty destination -- rename first), the box's reference
# means into .../ref_means_box/<arm>/shard<I>/ and the box logs into artifacts/REBUTTAL/_lambda_boxes/ef_<arm>_<I>/logs; verify
# CONTAINMENT (every box file here with the same size; playbook rule 34). Prints PULL_OK only if complete. The shards are
# merged into <tag>/hf/<arm>/ by plan3/ef_merge_shards.py.
set -uo pipefail
H="${1:?user@ip}"; A="${2:?arm}"; I="${3:?shard index}"; TAG="${4:-pilot_dev30_au2}"
B=${AICR_DURABLE}; R=/home/ubuntu/mistill
SSH="ssh -i $HOME/.ssh/id_ed25519_lambda -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"; rc=0
for pair in "artifacts/REBUTTAL/A1/$TAG/hf/$A:artifacts/REBUTTAL/A1/$TAG/hf_shards/$A/shard$I" \
            "artifacts/REBUTTAL/A1/$TAG/ref_means:artifacts/REBUTTAL/A1/$TAG/ref_means_box/$A/shard$I" \
            "logs:artifacts/REBUTTAL/_lambda_boxes/ef_${A}_$I/logs"; do
  src="${pair%%:*}"; dst="${pair#*:}"
  $SSH "$H" "test -d $R/$src" || { echo "$src: not on the box"; rc=1; continue; }
  # PULL_UPDATE=1: refresh a destination this same box filled earlier (the intermediate pull after pass 1); otherwise refuse non-empty
  if [ "${PULL_UPDATE:-0}" != 1 ] && [ "$src" != logs ] && [ -d "$B/$dst" ] && [ -n "$(ls -A "$B/$dst" 2>/dev/null)" ]; then echo "$dst exists and is not empty here: refusing to merge (rename it first, or PULL_UPDATE=1 for the same box)"; rc=1; continue; fi
  mkdir -p "$B/$dst"
  for i in 1 2 3; do rsync -a --partial --timeout=600 -e "$SSH" "$H:$R/$src/" "$B/$dst/" && break; echo "  $src: rsync attempt $i failed"; sleep 10; done
  $SSH "$H" "cd $R/$src && find . -type f -printf '%P %s\n' | sort" > /tmp/$USER.pb.$$
  (cd "$B/$dst" && find . -type f -printf '%P %s\n' | sort) > /tmp/$USER.ph.$$
  m=$(comm -23 /tmp/$USER.pb.$$ /tmp/$USER.ph.$$ | wc -l)
  echo "$src -> $dst: $(wc -l < /tmp/$USER.pb.$$) files on the box, missing/different here: $m"; [ "$m" -eq 0 ] || rc=1
done
rm -f /tmp/$USER.p[bh].$$
[ $rc -eq 0 ] && echo "PULL_OK $(date -Is)" || echo "PULL_INCOMPLETE $(date -Is)"; exit $rc
