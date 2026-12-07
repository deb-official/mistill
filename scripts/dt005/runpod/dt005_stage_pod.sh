#!/bin/bash
# dt005_stage_pod.sh ROLE IP PORT PATH... -- ON xfer (nohup): push PATHs (relative to ${EXPLORER_DURABLE}) to a DT-005 pilot pod's
# /workspace/mistill (rsync -aR, symlinks kept, 3 tries), then the POD checks every regular file's sha256 against xfer's own hashes
# (verify by hash, not count). Log ~/dt005_stage_ROLE.log: STAGE_OK <n files> or STAGE_FAIL.
set -uo pipefail
ROLE=$1 IP=$2 PORT=$3; shift 3; D=${EXPLORER_DURABLE}; L=~/dt005_stage_$ROLE.log; H=~/dt005_stage_$ROLE.sha256
E="ssh -i $HOME/.ssh/id_ed25519_pod -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30"
echo "$(date -Is) stage $ROLE start: $*" >> $L; cd $D || exit 1; t=$(date +%s)
for i in 1 2 3; do rsync -aR --no-owner --no-group --partial -e "$E" "$@" root@$IP:/workspace/mistill/ >> $L 2>&1 && { ok=1; break; }; ok=0; echo "$(date -Is) rsync try $i failed" >> $L; sleep 20; done
echo "$(date -Is) rsync done ok=$ok in $(( $(date +%s) - t )) s" >> $L
find "$@" -type f -print0 | sort -z | xargs -0 sha256sum > $H
if $E root@$IP "cd /workspace/mistill && sha256sum -c --quiet -" < $H >> $L 2>&1; then echo "$(date -Is) STAGE_OK $ROLE $(wc -l < $H) files $(( $(date +%s) - t )) s" >> $L; else echo "$(date -Is) STAGE_FAIL $ROLE" >> $L; fi
