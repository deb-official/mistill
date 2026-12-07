#!/bin/bash
# lambda_launch_loop.sh <name> <type,type,...> [max_minutes=180] [interval_s=90] -- run on the MAC (bash 3.2-safe): try to
# launch one Lambda instance of the first type in the list that has stock (any region), every interval, until one comes
# up or max_minutes pass (user rule 2026-10-09: stock rotates by the minute -- loop, never a single probe). Prints
# "LAUNCHED <id> <ip> <type>" on success, "GAVE_UP" otherwise. Stop it early by touching /tmp/<name>.stop.
set -u
NAME="${1:?name}"; TYPES="${2:?types}"; MAXM="${3:-180}"; IV="${4:-90}"; t0=$(date +%s)
while :; do
  [ -f "/tmp/$NAME.stop" ] && { echo "STOPPED $(date '+%H:%M')"; exit 0; }
  for T in $(echo "$TYPES" | tr ',' ' '); do
    out=$(lambda-cloud launch --type "$T" --name "$NAME" --keys lambda-gpu-key --wait 2>&1)
    if echo "$out" | grep -q '^ready:'; then
      id=$(echo "$out" | sed -n 's/^ready: \([0-9a-f]*\).*/\1/p'); ip=$(echo "$out" | sed -n 's/.*ubuntu@\([0-9.]*\).*/\1/p')
      echo "LAUNCHED $id $ip $T $(date '+%Y-%m-%d %H:%M %Z')"; exit 0
    fi
    if echo "$out" | grep -q '^launched:'; then echo "LAUNCHED_NOT_READY $(echo "$out" | tail -2 | tr '\n' ' ')"; exit 2; fi
  done
  [ $(( ($(date +%s) - t0) / 60 )) -ge "$MAXM" ] && { echo "GAVE_UP $(date '+%H:%M')"; exit 1; }
  sleep "$IV"
done
