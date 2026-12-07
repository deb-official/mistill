#!/bin/bash
# DT-005 pilot POD watcher (laptop, one event per invocation), beside pilot_watch.sh (Explorer): exits with a report on the first NEW
# event on any pod in ./hosts -- a new pilot_status line, a new failure line in a chain / eval / relay log, a new health flag
# (pilot_health.py on the pulled metrics.jsonl), a run reaching 10 logged points, a pod unreachable on two reads in a row, or the
# heartbeat (HB seconds). Pod calls read /dev/null (ssh would eat the hosts loop's stdin). Error signatures only from the logs (an evaluation log can print outcome summaries). Reads no outcome.
S=$(cd "$(dirname "$0")" && pwd); W=$S/podwatch; mkdir -p "$W/metrics"; touch "$W/seen_status" "$W/seen_fail" "$W/seen_flags" "$W/first_read"
HB=${HB:-3600}; t0=$(date +%s); R=$HOME/research/code/mistill; PY=$R/.venv/bin/python
PAT='Traceback|CUDA out of memory|OutOfMemoryError|RuntimeError|Killed|failed rc=|not finished after|oom-kill|MISMATCH|STAGE_FAIL|RELAY_RC [1-9]|Error:'
while true; do
  ev=""
  while read -r role _ _ _; do
    out=$("$S/pod.sh" "$role" "cat /workspace/mistill/logs/pilot_status 2>/dev/null | sed 's/^/ST /'; grep -hE '$PAT' /workspace/mistill/logs/pilot_*.log /workspace/relay_*.log 2>/dev/null | cut -c1-240 | sed 's/^/FL /'; echo POD_OK" 2>/dev/null < /dev/null)
    if ! echo "$out" | grep -qx POD_OK; then
      if [ -f "$W/unreach_$role" ]; then ev="$ev\nPOD UNREACHABLE twice: $role"; rm -f "$W/unreach_$role"; else touch "$W/unreach_$role"; fi; continue
    fi
    rm -f "$W/unreach_$role"
    new=$(echo "$out" | grep '^ST ' | sed "s/^ST /$role: /" | grep -vxF -f "$W/seen_status")
    [ -n "$new" ] && { ev="$ev\nSTATUS:\n$new"; echo "$new" >> "$W/seen_status"; }
    newf=$(echo "$out" | grep '^FL ' | sed "s/^FL /$role: /" | grep -vxF -f "$W/seen_fail")
    [ -n "$newf" ] && { ev="$ev\nNEW LOG LINES:\n$newf"; echo "$newf" >> "$W/seen_fail"; }
    "$S/pod.sh" "$role" 'cd /workspace/mistill/artifacts/DT-005/pilot/runs 2>/dev/null && tar cf - */metrics.jsonl 2>/dev/null' 2>/dev/null < /dev/null | tar xf - -C "$W/metrics" 2>/dev/null
  done < "$S/hosts"
  if ls "$W"/metrics/*/metrics.jsonl >/dev/null 2>&1; then
    h=$($PY "$R/scripts/dt005/pilot_health.py" --runs "$W/metrics" --total 498 2>&1)
    newf=$(echo "$h" | grep "flags:" | grep -v "flags: none" | sed 's/: step [0-9]*\/.*flags:/ flags:/' | grep -vxF -f "$W/seen_flags")
    [ -n "$newf" ] && { ev="$ev\nNEW HEALTH FLAGS:\n$newf"; echo "$newf" >> "$W/seen_flags"; }
    for m in "$W"/metrics/*/metrics.jsonl; do
      run=$(basename "$(dirname "$m")"); grep -qx "$run" "$W/first_read" && continue
      [ "$(grep -c '"step"' "$m")" -ge 10 ] && { ev="$ev\nFIRST TRAJECTORY READ DUE: $run"; echo "$run" >> "$W/first_read"; }
    done
  fi
  [ $(( $(date +%s) - t0 )) -ge "$HB" ] && ev="$ev\nHEARTBEAT ($HB s)"
  if [ -n "$ev" ]; then date "+%F %T"; echo -e "$ev"; echo "--- health:"; echo "$h"; exit 0; fi
  sleep 300
done
