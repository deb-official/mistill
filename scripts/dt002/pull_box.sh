#!/bin/bash
# pull_box.sh <user@ip> <tag> <path> [<path> ...] -- run ON AICR: bring a Lambda box's DT-002 outputs back into a STAGING
# dir, artifacts/DT-002/_box/<tag>/<path> (never over a cluster copy of the same run: a race loser is renamed, playbook
# rule 38), then verify containment. Also pulls the box's slurmlogs/ and logs/. Prints "PULL_OK" only if every path is
# contained; the box may be terminated only after PULL_OK (rule 33).
set -uo pipefail
H="${1:?user@ip}"; TAG="${2:?tag}"; shift 2; B=${AICR_DURABLE}; R=/home/ubuntu/mistill; S="$B/artifacts/DT-002/_box/$TAG"
SSH="ssh -i $HOME/.ssh/id_ed25519_lambda -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"; rc=0
for p in "$@" slurmlogs logs; do
  $SSH "$H" "test -e $R/$p" || { echo "$p: not on the box"; continue; }
  mkdir -p "$S/$p"
  for i in 1 2 3; do rsync -a --partial --timeout=600 -e "$SSH" "$H:$R/$p/" "$S/$p/" && break; echo "  $p: rsync attempt $i failed"; done
  $SSH "$H" "cd $R/$p && find . -type f -printf '%P %s\n' | sort" > /tmp/$USER.pull.box.$$
  (cd "$S/$p" && find . -type f -printf '%P %s\n' | sort) > /tmp/$USER.pull.here.$$
  m=$(comm -23 /tmp/$USER.pull.box.$$ /tmp/$USER.pull.here.$$ | wc -l)
  echo "$p: $(wc -l < /tmp/$USER.pull.box.$$) files on the box, missing/different here: $m"; [ "$m" -eq 0 ] || rc=1
done
rm -f /tmp/$USER.pull.*.$$
[ $rc -eq 0 ] && echo "PULL_OK $(date -Is) -> $S" || echo "PULL_INCOMPLETE $(date -Is)"; exit $rc
