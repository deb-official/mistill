#!/bin/bash
#SBATCH --job-name=dt006watch
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=23:55:00
#SBATCH --output=/home/%u/dt006_watch/watch.%j.out
#SBATCH --error=/home/%u/dt006_watch/watch.%j.err
# DT-006 job watcher (detection only; scripts/dt006/watch/dt006_watch.py). One poll loop per job on the cpu partition (1-day wall): at start
# it submits ONE successor (afterany on itself) unless one is already pending, so the watch survives the wall and a crash; STOP or
# EXITED in ~/dt006_watch ends the chain. A crash within 5 min of start writes an ALERT, sets STOP and cancels the successor (no loop).
#   mkdir -p ~/dt006_watch && cp scripts/dt006/watch/config.json ~/dt006_watch/ && sbatch scripts/dt006/watch/dt006_watch.sbatch
set -uo pipefail
W=$HOME/dt006_watch; REPO=${AICR_DURABLE}/repo; mkdir -p "$W"
[ -e "$W/STOP" ] && { echo "$(date -Is) STOP present; not starting"; exit 0; }
[ -e "$W/EXITED" ] && { echo "$(date -Is) the watcher exited idle earlier; remove $W/EXITED to restart"; exit 0; }
n=$(squeue -u "$USER" -h -n dt006watch -t PD 2>/dev/null | wc -l) && [ "$n" -eq 0 ] && \
  sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" "$REPO/scripts/dt006/watch/dt006_watch.sbatch" > "$W/successor.id" 2>&1
echo "$(date -Is) watcher $SLURM_JOB_ID on $(hostname); successor $(cat "$W/successor.id" 2>/dev/null); repo $(git -C "$REPO" rev-parse --short HEAD)"
t0=$(date +%s)
/usr/bin/python3 -u "$REPO/scripts/dt006/watch/dt006_watch.py" --dir "$W" --until $(( t0 + 85500 )); rc=$?
if [ $rc -ne 0 ] && [ $(( $(date +%s) - t0 )) -lt 300 ]; then
  echo "$(date +%Y-%m-%dT%H:%M:%S) ALERT watcher crashed rc=$rc within 5 min of start; chain stopped (see $W/watch.$SLURM_JOB_ID.err)" >> "$W/events.log"
  touch "$W/STOP"; s=$(cat "$W/successor.id" 2>/dev/null); [ -n "$s" ] && scancel "$s"
fi
exit $rc
