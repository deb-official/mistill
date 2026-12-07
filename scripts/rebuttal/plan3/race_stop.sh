#!/bin/bash
# DT-003: automatic stop of a two-cluster race (playbook rule 40). PAIRS="<label>:<explorer_job>,<explorer_readout>:<aicr_job>,<aicr_readout> ..."
# Every 2 min: for each pair, if one copy is RUNNING or already finished while the other is still PENDING, cancel the pending copy
# (and its readout) and log the winner. Exits when every pair is resolved; gives up after 14 h. Runs on the LAPTOP under nohup.
#   PAIRS="m4_s1:11134103,11134104:1372268,1372269 ..." nohup bash scripts/rebuttal/plan3/race_stop.sh >/dev/null 2>&1 &   log: ~/lambda_launcher/race_stop.log
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump"
LOG=~/lambda_launcher/race_stop.log; log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }
: "${PAIRS:?set PAIRS}"; log "race-stop start (pid $$): $PAIRS"
state(){ # $1 = ssh cmd, $2 = comma list of job ids -> prints "id STATE" lines (sacct; PENDING/RUNNING/COMPLETED/...)
  $1 "sacct -j $2 -X -n -o JobID,State -P 2>/dev/null" 2>/dev/null | awk -F'|' '{print $1, $2}'; }
DONE=""   # resolved pair labels (no associative arrays: macOS bash 3.2)
for i in $(seq 1 ${MAXI:-420}); do
  EJ=$(for p in $PAIRS; do IFS=: read -r l e a <<<"$p"; echo "${e%%,*}"; done | paste -sd, -); AJ=$(for p in $PAIRS; do IFS=: read -r l e a <<<"$p"; echo "${a%%,*}"; done | paste -sd, -)
  ES=$(state "$EXP" "$EJ"); AS=$(state "$AICR" "$AJ")
  [ -z "$ES" ] || [ -z "$AS" ] && { [ $((i % 15)) -eq 1 ] && log "poll $i: a cluster did not answer"; sleep 120; continue; }
  left=0
  for p in $PAIRS; do
    IFS=: read -r l e a <<<"$p"; ej="${e%%,*}"; er="${e#*,}"; aj="${a%%,*}"; ar="${a#*,}"
    case " $DONE " in *" $l "*) continue;; esac
    es=$(echo "$ES" | awk -v j="$ej" '$1==j{print $2}' | head -1); as=$(echo "$AS" | awk -v j="$aj" '$1==j{print $2}' | head -1)
    es="${es:-UNKNOWN}"; as="${as:-UNKNOWN}"
    if [ "$es" = PENDING ] && [ "$as" != PENDING ] && [ "$as" != UNKNOWN ]; then
      $EXP "scancel $ej $er" 2>/dev/null; log "RACE $l: AICR $aj $as -> cancelled Explorer $ej + readout $er (was PENDING)"; DONE="$DONE $l"; continue
    fi
    if [ "$as" = PENDING ] && [ "$es" != PENDING ] && [ "$es" != UNKNOWN ]; then
      $AICR "scancel $aj $ar" 2>/dev/null; log "RACE $l: Explorer $ej $es -> cancelled AICR $aj + readout $ar (was PENDING)"; DONE="$DONE $l"; continue
    fi
    if [ "$es" != PENDING ] && [ "$as" != PENDING ]; then log "RACE $l: both past PENDING (Explorer $es, AICR $as) -- nothing cancelled; check by hand (rule 38: rename the loser _race_<host>)"; DONE="$DONE $l"; continue; fi
    left=$((left+1))
  done
  [ $left -eq 0 ] && { log "all pairs resolved; exit"; exit 0; }
  [ $((i % 15)) -eq 1 ] && log "poll $i: $left pairs still pending on both clusters"
  sleep 120
done
log "gave up after 14 h"; exit 1
