#!/bin/bash
# Push HEAD to GitHub and fast-forward every cluster checkout to it, then report each HEAD.
# Run this after EVERY commit, not before the next submission: Slurm snapshots the batch script
# at submission but NOT the repo, so a queued ticket runs whatever the working tree holds at
# dispatch. A stale checkout + a long-pending ticket = a fix that silently does not apply.
# (Near miss 2026-09-18: Explorer sat two commits behind while its GOLD ticket was next in line.)
set -uo pipefail
cd "$(dirname "$0")/.."
LOCAL=$(git rev-parse --short HEAD)
echo "local    $LOCAL  $(git log --oneline -1 --format=%s | cut -c1-60)"
git push -q origin main 2>&1 | tail -2
rc=0
for spec in "explorer:${EXPLORER_DURABLE}/repo" "aicr-jump:${AICR_DURABLE}/repo"; do
  host=${spec%%:*}; path=${spec#*:}
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$host" \
        "cd $path && git fetch -q origin && git pull --ff-only -q origin main 2>&1 | tail -2; git rev-parse --short HEAD" 2>/dev/null | tail -1)
  if [ "$out" = "$LOCAL" ]; then echo "$(printf %-8s ${host%%-*})  $out  ok"
  else echo "$(printf %-8s ${host%%-*})  ${out:-unreachable}  ** NOT AT $LOCAL **"; rc=1; fi
done
exit $rc
