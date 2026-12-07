#!/bin/bash
# DT-003 A3: when an arm's own head sets land on Explorer (the HD-S readout writes head_sets_contrast.json), pull the whole
# HD-S-<arm>/ directory to AICR (verified by file count AND bytes), then launch on AICR the own-trace GPU half
# (a3_owntrace.sh) and the prefix-edit pass (rebuttal_stage6.sh) for that arm. Runs on the LAPTOP under nohup; polls every
# 5 min; gives up after 14 h. Log ~/lambda_launcher/a3_sets_<arm>.log.
#   ARM=Qwen3-4B__mech_fp32_l0.01__s2 nohup bash scripts/rebuttal/plan3/a3_sets_to_aicr.sh >/dev/null 2>&1 &
ARM="${ARM:?set ARM}"
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump"
XD=${EXPLORER_DURABLE}/artifacts; AD=${AICR_DURABLE}/artifacts; AREPO=${AICR_DURABLE}/repo
LOG=~/lambda_launcher/a3_sets_$ARM.log; log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }
log "waiter start for $ARM (pid $$)"
for i in $(seq 1 168); do
  if $EXP "test -f $XD/HD-S-$ARM/head_sets_contrast.json" 2>/dev/null; then
    THERE=$($EXP "find $XD/HD-S-$ARM -type f | wc -l; du -sb $XD/HD-S-$ARM | cut -f1" 2>/dev/null | tr '\n' ' ')
    HERE=$($AICR "A=$AD; mkdir -p \$A/HD-S-$ARM; rsync -a -e \"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes\" ${EXPLORER_XFER}:$XD/HD-S-$ARM/ \$A/HD-S-$ARM/ && find \$A/HD-S-$ARM -type f | wc -l && du -sb \$A/HD-S-$ARM | cut -f1" 2>&1 | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need" | tail -2 | tr '\n' ' ')
    log "pull: here [$HERE] there [$THERE]"
    set -- $HERE $THERE
    if [ -n "${1:-}" ] && [ -n "${3:-}" ] && [ "$1" = "$3" ] && [ "$2" = "$4" ]; then
      OUT=$($AICR "cd $AREPO && source slurm/site-aicr.sh && ARMS=$ARM bash scripts/rebuttal/plan3/a3_owntrace.sh 2>&1 | tail -2; ARMS=$ARM P=rtx-devel bash slurm/rebuttal_stage6.sh 2>&1 | tail -1" 2>&1)
      log "LAUNCHED on AICR: $OUT"; exit 0
    fi
    log "pull NOT verified (counts/bytes differ); retrying next poll"
  fi
  [ $((i % 6)) -eq 1 ] && log "poll $i: no sets yet"
  sleep 300
done
log "gave up after 14 h"; exit 1
