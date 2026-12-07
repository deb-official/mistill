#!/bin/bash
# pull_a2_box.sh <user@ip> <arm> -- ON AICR: pull a Lambda box's A2 cell into the CANONICAL paths (these cells exist on no
# cluster yet, so there is no race copy to protect; if a dir already exists here it is NOT overwritten -- rename first) and
# its box logs into artifacts/REBUTTAL/_lambda_boxes/<arm>/logs; verify containment; print PULL_OK only if complete.
set -uo pipefail
H="${1:?user@ip}"; A="${2:?arm}"; B=${AICR_DURABLE}; R=/home/ubuntu/mistill; EVNAME="${EVNAME:-$A}"
SSH="ssh -i $HOME/.ssh/id_ed25519_lambda -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"; rc=0
for pair in "artifacts/DT-001/runs/$A:artifacts/DT-001/runs/$A" "artifacts/DT-001/eval/$EVNAME:artifacts/DT-001/eval/$EVNAME" "logs:artifacts/REBUTTAL/_lambda_boxes/$A/logs"; do
  src="${pair%%:*}"; dst="${pair#*:}"
  # seed-0 TEST path (EVNAME = <arm>_test): the box's run dir is the copy STAGED FROM AICR, so there is nothing to pull back and the
  # existing canonical dir must not be flagged (06:48 ET Oct 16: it was, PULL_INCOMPLETE kept a finished box for a manual check)
  if [ "$EVNAME" != "$A" ] && [ "$src" = "artifacts/DT-001/runs/$A" ]; then echo "$src: staged from AICR for the test eval, not pulled back"; continue; fi
  $SSH "$H" "test -d $R/$src" || { echo "$src: not on the box"; rc=1; continue; }
  if [ -d "$B/$dst" ] && [ -n "$(ls -A "$B/$dst" 2>/dev/null)" ] && [ "$src" != logs ]; then echo "$dst exists and is not empty here: refusing to merge (rename it first)"; rc=1; continue; fi
  mkdir -p "$B/$dst"
  for i in 1 2 3; do rsync -a --partial --timeout=600 --exclude='*.tmp' -e "$SSH" "$H:$R/$src/" "$B/$dst/" && break; echo "  $src: rsync attempt $i failed"; sleep 10; done
  $SSH "$H" "cd $R/$src && find . -type f -printf '%P %s\n' | sort" > /tmp/$USER.pb.$$
  (cd "$B/$dst" && find . -type f -printf '%P %s\n' | sort) > /tmp/$USER.ph.$$
  m=$(comm -23 /tmp/$USER.pb.$$ /tmp/$USER.ph.$$ | wc -l); echo "$src -> $dst: $(wc -l < /tmp/$USER.pb.$$) files on the box, missing/different here: $m"; [ "$m" -eq 0 ] || rc=1
done
rm -f /tmp/$USER.p[bh].$$
[ $rc -eq 0 ] && echo "PULL_OK $(date -Is)" || echo "PULL_INCOMPLETE $(date -Is)"; exit $rc
