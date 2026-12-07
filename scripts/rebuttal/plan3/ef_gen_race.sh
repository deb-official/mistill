#!/bin/bash
# ef_gen_race.sh -- ON THE LAPTOP (nohup): the behavioural half of the DT-003 A1 pilot is being generated twice, on Explorer
# multigpu (one ef_gen job per arm) and on a Lambda box (box_ef_gen.sh, arms in sequence). Per arm, whichever finishes first is
# pulled into AICR's canonical REBUTTAL/A1/<tag>/gen/<arm>/ (verified by count + bytes; never overwritten afterwards); when all
# three arms are on AICR, ef_read.sh runs there with the frozen ledger (output appended to this log), the losing copies are
# stopped (scancel the Explorer jobs still running / kill the box runner), the box is terminated and its orchestrator killed.
#   EXP_JOBS="teacher:11155051 Qwen3-4B__mech__s0:11155052 Qwen3-4B__vanilla_bf16__s0:11155053" TAG=pilot_dev30_au2 PREFIX=ef_pilot30a2 \
#   nohup bash scripts/rebuttal/plan3/ef_gen_race.sh > ~/lambda_launcher/ef_gen_race.log 2>&1 &
set -u
EXP_JOBS="${EXP_JOBS:?arm:jobid ...}"; TAG="${TAG:-pilot_dev30_au2}"; PREFIX="${PREFIX:-ef_pilot30a2}"; POLL="${POLL:-120}"
export PATH=$HOME/.local/bin:$PATH
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; XR=${EXPLORER_DURABLE}/artifacts
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo
KEY=~/.ssh/lambda-gpu; BST=~/lambda_launcher/ef_gen_box.state
BOX_IP=$(awk '$1=="ip"{print $2}' "$BST" 2>/dev/null | tail -1); BOX_ID=$(awk '$1=="id"{print $2}' "$BST" 2>/dev/null | tail -1)
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes"
log() { echo "[$(date '+%F %T')] $*"; }
log "ef_gen_race started: tag $TAG; explorer [$EXP_JOBS]; box ${BOX_IP:-none} ($BOX_ID)"
ON_AICR=""; SRC=""
on_aicr() { case " $ON_AICR " in *" $1 "*) return 0;; esac; return 1; }
while :; do
  for item in $EXP_JOBS; do
    arm=${item%%:*}; jid=${item#*:}
    on_aicr "$arm" && continue
    # already canonical on AICR (e.g. pulled by hand)?
    if $AICR "test -s ${AICR_DURABLE}/artifacts/REBUTTAL/A1/$TAG/gen/$arm/timing.json" 2>/dev/null; then
      ON_AICR="$ON_AICR $arm"; SRC="$SRC $arm=aicr"; log "$arm: already on AICR"; continue; fi
    # Explorer copy complete?
    st=$($EXP "sacct -j $jid -X -n -o State -P 2>/dev/null | head -1; test -s $XR/REBUTTAL/A1/$TAG/gen/$arm/timing.json && echo TIMING" 2>/dev/null | tr '\n' ' ')
    if echo "$st" | grep -q "COMPLETED" && echo "$st" | grep -q TIMING; then
      out=$($AICR "cd $AREPO && source slurm/site-aicr.sh && A=\$MISTILL_DURABLE/artifacts; X=\"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes\"; S=${EXPLORER_XFER}; D=REBUTTAL/A1/$TAG/gen/$arm; [ -n \"\$(ls -A \$A/\$D 2>/dev/null)\" ] && { echo REFUSE_NONEMPTY; exit 0; }; mkdir -p \$A/\$D; rsync -a -e \"\$X\" \$S:$XR/\$D/ \$A/\$D/ && echo \"PULLED \$(find \$A/\$D -type f | wc -l) \$(du -sb \$A/\$D | cut -f1) vs \$(\$X \$S \"find $XR/\$D -type f | wc -l; du -sb $XR/\$D | cut -f1\" | tr '\n' ' ')\"" 2>/dev/null | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need" | tail -1)
      log "$arm: Explorer job $jid COMPLETED -> $out"
      if echo "$out" | grep -q "^PULLED"; then
        set -- $out   # PULLED <files> <bytes> vs <files> <bytes>
        if [ "$2" = "$5" ] && [ "$3" = "$6" ]; then ON_AICR="$ON_AICR $arm"; SRC="$SRC $arm=explorer"; log "$arm: VERIFIED from Explorer ($2 files, $3 B)"; continue
        else log "$arm: pull mismatch ($out) -- will retry"; fi
      fi
    elif echo "$st" | grep -qE "FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL"; then
      log "$arm: Explorer job $jid ended $st (box copy remains the source)"
    fi
    on_aicr "$arm" && continue
    # box copy complete?
    if [ -n "$BOX_IP" ] && $SSHB "ubuntu@$BOX_IP" "test -f ~/mistill/logs/ef_gen_$arm.done" 2>/dev/null; then
      out=$($AICR "cd $AREPO && git pull -q --ff-only origin main 2>/dev/null; bash scripts/rebuttal/plan3/pull_ef_gen_box.sh ubuntu@$BOX_IP $TAG $arm 2>&1 | tail -4" 2>/dev/null | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need" | tr '\n' ' | ')
      log "$arm: box copy done -> $out"
      echo "$out" | grep -q PULL_OK && { ON_AICR="$ON_AICR $arm"; SRC="$SRC $arm=box"; log "$arm: VERIFIED from the box"; }
    fi
  done
  n=$(echo $ON_AICR | wc -w | tr -d ' ')
  log "on AICR: $n / 3 [$ON_AICR] sources [$SRC]"
  [ "$n" -ge 3 ] && break
  sleep "$POLL"
done
log "=== all three arms on AICR; ef_read $TAG (accepted cases only)"
$AICR "cd $AREPO && source slurm/site-aicr.sh && A=\$MISTILL_DURABLE/artifacts && srun -p cpu -t 20 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX \$A/REBUTTAL/A1/$TAG/approval_ledger.csv 2>&1 | grep -v '^srun:' | tail -70 | cut -c1-240" 2>&1 | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need"
log "=== stopping the losing copies"
for item in $EXP_JOBS; do jid=${item#*:}; st=$($EXP "sacct -j $jid -X -n -o State -P 2>/dev/null | head -1" 2>/dev/null | tr -d ' '); case "$st" in RUNNING|PENDING) $EXP "scancel $jid" 2>/dev/null; log "scancelled Explorer $jid ($st)";; esac; done
if [ -n "$BOX_IP" ]; then
  $SSHB "ubuntu@$BOX_IP" 'pkill -9 -f "[b]ox_ef_gen"; pkill -9 -f "[e]f_generate.py"; sleep 2; tar czf - -C ~/mistill logs 2>/dev/null' > ~/lambda_launcher/ef_gen_box.boxlogs.tgz 2>/dev/null
  pkill -f "[l]ambda_ef_gen_box.sh" 2>/dev/null; log "gen orchestrator killed"
  lambda-cloud term "$BOX_ID" 2>&1 | tail -1; log "box $BOX_ID terminated"
fi
log "ef_gen_race finished"
