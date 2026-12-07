#!/usr/bin/env bash
# Poll running MISTILL cluster jobs and print a rolling status line.
#
# Runs on the WORKSTATION, not the cluster. Explorer's login node has a process
# reaper that has already killed a tmux server twice and a 28 GB rsync once, so a
# watcher parked there would be killed silently and stop reporting while the job
# it was watching carried on. From here, tmux is reaper-free.
#
#   tmux new -s mistill-watch 'scripts/watch_run.sh'
#   tmux attach -t mistill-watch          # look in
#   Ctrl-b d                              # detach, leave it running
#
# Reads only files the jobs already write (status.json, progress.jsonl), so polling
# costs nothing on the GPU and cannot perturb a run.
set -uo pipefail

HOST="${MISTILL_HOST:-explorer}"
DURABLE="${MISTILL_DURABLE_REMOTE:-${EXPLORER_DURABLE}}"
INTERVAL="${1:-120}"
RUNS="${MISTILL_RUNS:-TR-005a RT-001}"
LOG="${MISTILL_WATCH_LOG:-$HOME/research/code/mistill/artifacts/watch.log}"
mkdir -p "$(dirname "$LOG")"

echo "watching [$RUNS] on $HOST every ${INTERVAL}s -- logging to $LOG"
echo "(Ctrl-b d to detach if in tmux; Ctrl-c to stop)"

while true; do
  stamp="$(date '+%Y-%m-%d %H:%M:%S')"
  out="$(ssh -o ConnectTimeout=20 -o BatchMode=yes "$HOST" bash -s <<REMOTE 2>&1
squeue -u \$USER -h -o '%.10i %.9P %.10j %.2t %.10M %.6D %R' || echo 'squeue failed'
for r in $RUNS; do
  d="$DURABLE/artifacts/\$r"
  [ -d "\$d" ] || continue
  echo "--- \$r"
  [ -f "\$d/status.json" ] && cat "\$d/status.json" && echo
  [ -f "\$d/progress.jsonl" ] && tail -n 2 "\$d/progress.jsonl"
  [ -f "\$d/verdict.json" ] && echo "VERDICT PRESENT"
done
REMOTE
)"
  if [ -z "$out" ]; then
    printf '[%s] no response from %s (transient? will retry)\n' "$stamp" "$HOST" | tee -a "$LOG"
  else
    printf '[%s]\n%s\n\n' "$stamp" "$out" | tee -a "$LOG"
  fi
  sleep "$INTERVAL"
done
