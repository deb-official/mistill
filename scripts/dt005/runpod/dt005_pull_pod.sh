#!/bin/bash
# dt005_pull_pod.sh TAG IP PORT RELPATH... -- ON xfer (nohup): pull RELPATHs (relative to /workspace/mistill on the pod) into
# ${EXPLORER_DURABLE} (rsync -aR; refuses if a destination already exists), then compare a sha256 digest over every file on both
# sides. Log ~/dt005_pull_TAG.log: PULL_OK <files> <digest> or PULL_FAIL.
set -uo pipefail
TAG=$1 IP=$2 PORT=$3; shift 3; D=${EXPLORER_DURABLE}; L=~/dt005_pull_$TAG.log
E="ssh -i $HOME/.ssh/id_ed25519_pod -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30"
cd $D || exit 1; echo "$(date -Is) pull $TAG start: $*" >> $L
for p in "$@"; do [ -e "$p" ] && { echo "$(date -Is) PULL_REFUSED $p exists on Explorer" >> $L; exit 2; }; done
src=(); for p in "$@"; do src+=("root@$IP:/workspace/mistill/./$p"); done; t=$(date +%s)
for i in 1 2 3; do rsync -aR --no-owner --no-group -e "$E" "${src[@]}" ./ >> $L 2>&1 && { ok=1; break; }; ok=0; sleep 20; done
dig() { find "$@" -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16; }
here="$(dig "$@") $(find "$@" -type f | wc -l)"; there=$($E root@$IP "cd /workspace/mistill && echo \$(find $* -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16) \$(find $* -type f | wc -l)")
echo "$(date -Is) rsync ok=$ok in $(( $(date +%s) - t )) s; explorer [$here] pod [$there]" >> $L
[ "$ok" = 1 ] && [ "$here" = "$there" ] && echo "$(date -Is) PULL_OK $TAG $here" >> $L || echo "$(date -Is) PULL_FAIL $TAG" >> $L
