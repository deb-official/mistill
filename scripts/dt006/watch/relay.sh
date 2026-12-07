#!/bin/bash
# DT-006 laptop relay for the AICR watcher (scripts/dt006/watch/dt006_watch.py). Polls ~/dt006_watch/events.log on AICR every POLL s from the
# stored offset and EXITS -- which wakes the session -- on the first batch of wake-worthy events (ALERT / WARN / READY / STATUS), on
# 3 consecutive unreachable polls, or on a watcher heartbeat older than 20 min. DONE / START / INFO stay in the log (the record).
#   OFFSET=<file> POLL=300 bash scripts/dt006/watch/relay.sh      (in the background; re-launch it after handling what it printed)
OFFSET="${OFFSET:?offset file}"; POLL="${POLL:-300}"; fails=0
while true; do
  off=$(cat "$OFFSET" 2>/dev/null || echo 0)
  out=$(perl -e 'alarm 120; exec @ARGV' ssh -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes aicr-jump \
    "W=\$HOME/dt006_watch; n=\$(cat \$W/events.log 2>/dev/null | wc -l); hb=\$(stat -c %Y \$W/heartbeat 2>/dev/null || echo 0); echo \"N=\$n HB=\$(( \$(date +%s) - hb ))\"; [ \$n -gt $off ] && tail -n +$((off + 1)) \$W/events.log | head -n \$(( n - $off ))" 2>/dev/null)
  if ! printf '%s\n' "$out" | grep -q '^N=[0-9]'; then
    fails=$((fails + 1)); [ $fails -ge 3 ] && { echo "RELAY $(date '+%m-%d %H:%M'): AICR unreachable for $fails polls"; exit 0; }
    sleep "$POLL"; continue
  fi
  fails=0; hdr=$(printf '%s\n' "$out" | grep '^N=' | head -1)
  n=$(printf '%s' "$hdr" | sed -E 's/^N=([0-9]+).*/\1/'); hb=$(printf '%s' "$hdr" | sed -E 's/.*HB=([0-9-]+).*/\1/')
  ev=$(printf '%s\n' "$out" | grep -v '^N=' | grep -E '^[0-9T:-]+ (ALERT|WARN|READY|STATUS) ')
  [ "$n" -ge "$off" ] && echo "$n" > "$OFFSET"
  if [ -n "$ev" ]; then printf '%s\n' "$ev"; exit 0; fi
  [ -n "$hb" ] && [ "$hb" -gt 1200 ] && { echo "RELAY $(date '+%m-%d %H:%M'): watcher heartbeat stale (${hb} s)"; exit 0; }
  sleep "$POLL"
done
