#!/bin/bash
# ef_hf_pass1_stop.sh -- ON THE LAPTOP (nohup): stop each Lambda HF box after its PRIMARY pass (box_ef_hf.sh pass 1 = clean / sham /
# target on the top-40 set) instead of letting pass 2 (the rest of the pre-registered list) burn $3.29/h per box: when a box shows
# ef_hf_<arm>_<I>.pass1 and no .done, kill its runner (bash first, then python, so no .failed marker is written) and touch .done, so the
# orchestrator (lambda_ef_box.sh) pulls the shard to AICR with containment and terminates the box. Pass 2 is left to the Explorer H200
# copies (ef_hf_teacher / ef_hf_<student> jobs, full list, free fairshare) -- user's budget decision 2026-10-17 (recommended by the assistant;
# the user may override by relaunching PASSES=2 boxes).
#   nohup bash scripts/rebuttal/plan3/ef_hf_pass1_stop.sh > ~/lambda_launcher/ef_hf_pass1_stop.log 2>&1 &
set -u
KEY=~/.ssh/lambda-gpu; POLL="${POLL:-300}"
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes"
log() { echo "[$(date '+%F %T')] $*"; }
log "pass-1 stop watcher started (poll ${POLL}s)"
STOPPED=""
while :; do
  left=0
  for st in ~/lambda_launcher/ef_box_*.state; do
    name=$(basename "$st" .state | sed 's/^ef_box_//'); arm=${name%_*}; I=${name##*_}
    case " $STOPPED " in *" $name "*) continue;; esac
    grep -q "^started" "$st" || { left=$((left+1)); continue; }
    ip=$(awk '$1=="ip"{print $2}' "$st" | tail -1); [ -n "$ip" ] || { left=$((left+1)); continue; }
    m=$($SSHB "ubuntu@$ip" "ls ~/mistill/logs 2>/dev/null | grep -E '^ef_hf_${arm}_$I\.(pass1|done|failed)$' | tr '\n' ' '" 2>/dev/null)
    if echo "$m" | grep -q "\.done\|\.failed"; then STOPPED="$STOPPED $name"; log "$name: already $m"; continue; fi
    if echo "$m" | grep -q "\.pass1"; then
      $SSHB "ubuntu@$ip" 'pkill -9 -f "[b]ox_ef_hf"; pkill -9 -f "[e]f_arm.sbatch"; pkill -9 -f "[e]f_intervene_generate"; sleep 3; echo "killed: $(pgrep -f "[e]f_intervene_generate" | wc -l) python left"' 2>/dev/null | tr '\n' ' '
      $SSHB "ubuntu@$ip" "touch ~/mistill/logs/ef_hf_${arm}_$I.done; echo \"slots: \$(cat ~/mistill/artifacts/REBUTTAL/A1/pilot_dev30_au2/hf/*/timing.jsonl | wc -l)\"" 2>/dev/null | tr '\n' ' '
      log "$name: pass 1 complete -> pass 2 stopped, .done touched (orchestrator pulls + terminates)"; STOPPED="$STOPPED $name"
    else
      left=$((left+1))
    fi
  done
  [ "$left" -eq 0 ] && break
  sleep "$POLL"
done
log "all boxes stopped after pass 1: [$STOPPED]; watcher exit"
