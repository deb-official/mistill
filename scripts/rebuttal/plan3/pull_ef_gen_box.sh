#!/bin/bash
# pull_ef_gen_box.sh <user@ip> [tag] [arms...] -- ON AICR: pull a Lambda box's BEHAVIOURAL generations of the DT-003 A1 pilot
# into the canonical artifacts/REBUTTAL/A1/<tag>/gen/<arm>/ (refuses a non-empty destination -- rename first) and the box
# logs into artifacts/REBUTTAL/_lambda_boxes/ef_gen_<tag>/logs; verify CONTAINMENT (every box file here with the same size;
# playbook rule 34). Prints PULL_OK only if complete.
set -uo pipefail
H="${1:?user@ip}"; TAG="${2:-pilot_dev30_au2}"; shift 2 2>/dev/null || shift $#
ARMS="${*:-teacher Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0}"
B=${AICR_DURABLE}; R=/home/ubuntu/mistill
SSH="ssh -i $HOME/.ssh/id_ed25519_lambda -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"; rc=0
pairs=""; for a in $ARMS; do pairs="$pairs artifacts/REBUTTAL/A1/$TAG/gen/$a:artifacts/REBUTTAL/A1/$TAG/gen/$a"; done
pairs="$pairs logs:artifacts/REBUTTAL/_lambda_boxes/ef_gen_$TAG/logs"
for pair in $pairs; do
  src="${pair%%:*}"; dst="${pair#*:}"
  $SSH "$H" "test -d $R/$src" || { echo "$src: not on the box"; rc=1; continue; }
  if [ "$src" != logs ] && [ -d "$B/$dst" ] && [ -n "$(ls -A "$B/$dst" 2>/dev/null)" ]; then echo "$dst exists and is not empty here: refusing to merge (rename it first)"; rc=1; continue; fi
  mkdir -p "$B/$dst"
  for i in 1 2 3; do rsync -a --partial --timeout=600 -e "$SSH" "$H:$R/$src/" "$B/$dst/" && break; echo "  $src: rsync attempt $i failed"; sleep 10; done
  $SSH "$H" "cd $R/$src && find . -type f -printf '%P %s\n' | sort" > /tmp/$USER.pb.$$
  (cd "$B/$dst" && find . -type f -printf '%P %s\n' | sort) > /tmp/$USER.ph.$$
  m=$(comm -23 /tmp/$USER.pb.$$ /tmp/$USER.ph.$$ | wc -l)
  echo "$src -> $dst: $(wc -l < /tmp/$USER.pb.$$) files on the box, missing/different here: $m"; [ "$m" -eq 0 ] || rc=1
done
rm -f /tmp/$USER.p[bh].$$
[ $rc -eq 0 ] && echo "PULL_OK $(date -Is)" || echo "PULL_INCOMPLETE $(date -Is)"; exit $rc
