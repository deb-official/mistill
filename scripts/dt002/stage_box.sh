#!/bin/bash
# stage_box.sh <user@ip> <path> [<path> ...] -- run ON AICR: stage DT-002 inputs into a Lambda box's ~/mistill (paths are
# relative to the AICR durable root; a directory or a single file), then verify CONTAINMENT (every AICR file exists on
# the box with the same size; playbook rule 34). Direction of trust: AICR holds the private key, the box only the public
# half. Prints "STAGE_OK" only if every path is contained.
set -uo pipefail
H="${1:?user@ip}"; shift; B=${AICR_DURABLE}; R=/home/ubuntu/mistill
SSH="ssh -i $HOME/.ssh/id_ed25519_lambda -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"; rc=0
for p in "$@"; do
  if [ -d "$B/$p" ]; then src="$B/$p/"; dst="$R/$p/"; $SSH "$H" "mkdir -p $R/$p"; else src="$B/$p"; dst="$R/$p"; $SSH "$H" "mkdir -p $R/$(dirname "$p")"; fi
  for i in 1 2 3; do rsync -a --partial --timeout=600 -e "$SSH" "$src" "$H:$dst" && break; echo "  $p: rsync attempt $i failed"; done
  if [ -d "$B/$p" ]; then
    (cd "$B/$p" && find . -type f -printf '%P %s\n' | sort) > /tmp/$USER.stage.src.$$
    $SSH "$H" "cd $R/$p && find . -type f -printf '%P %s\n' | sort" > /tmp/$USER.stage.box.$$
  else
    echo "$(basename "$p") $(stat -c %s "$B/$p")" > /tmp/$USER.stage.src.$$
    $SSH "$H" "cd $R/$(dirname "$p") && find . -maxdepth 1 -name $(basename "$p") -printf '%P %s\n'" > /tmp/$USER.stage.box.$$
  fi
  m=$(comm -23 /tmp/$USER.stage.src.$$ /tmp/$USER.stage.box.$$ | wc -l)
  echo "$p: $(wc -l < /tmp/$USER.stage.src.$$) files on AICR, missing/different on the box: $m"; [ "$m" -eq 0 ] || rc=1
done
rm -f /tmp/$USER.stage.*.$$
[ $rc -eq 0 ] && echo "STAGE_OK $(date -Is)" || echo "STAGE_INCOMPLETE $(date -Is)"; exit $rc
