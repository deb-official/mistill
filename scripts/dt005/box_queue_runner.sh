#!/bin/bash
# box_queue_runner.sh -- ON a rented box (setsid nohup): run the step scripts dropped into ~/queue/ one at a time in name
# order; each step's output -> ~/mistill/logs/<step>.log, its rc into the done name (~/queue/done/<step>.rc<rc>.sh) and
# ~/mistill/logs/queue.log; ~/queue/STATE says IDLE <since> or RUN <step> <since> (the laptop watchdog reads it). Never edit
# a step while it runs; add work by copying a NEW file into ~/queue/.
mkdir -p ~/queue/done ~/mistill/logs
while :; do
  f=$(ls ~/queue/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$f" ]; then
    grep -q '^IDLE' ~/queue/STATE 2>/dev/null || echo "IDLE $(date +%s) $(date -Is)" > ~/queue/STATE
    sleep 20; continue
  fi
  n=$(basename "$f" .sh); echo "RUN $n $(date +%s) $(date -Is)" > ~/queue/STATE
  echo "[$(date -Is)] start $n" >> ~/mistill/logs/queue.log
  bash "$f" > ~/mistill/logs/$n.log 2>&1; rc=$?
  echo "[$(date -Is)] end $n rc=$rc" >> ~/mistill/logs/queue.log
  mv "$f" ~/queue/done/$n.rc$rc.sh
done
