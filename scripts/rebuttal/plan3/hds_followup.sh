#!/bin/bash
# DT-003 A2: follow an HD-S stage that runs on AICR rtx-devel (4-h wall; `hd001_multilane.sbatch` resumes per note) to its head sets,
# then hand the chain on. Runs on the LAPTOP under nohup. Every 5 min, for ARM:
#   - sets exist on AICR  -> push HD-S-<arm>/ to Explorer (additive, containment-verified by push_explorer_tree.sh), submit M4 + M2M3 on
#                           rtx-devel (dt001_s6_chain.sh STAGES="m4 m2m3"), then wait for the Explorer stage waiters (a3_s1_m2m3_waiter.sh,
#                           which see the pushed sets) to submit their copies and start race_stop.sh on the two pairs; exit.
#   - HD-S job TIMEOUT / FAILED / NODE_FAIL without sets -> resubmit the continuation (STAGES=hds; resumable) and keep following the new id.
#   ARM=<arm> HDS=<aicr job id> nohup bash scripts/rebuttal/plan3/hds_followup.sh >/dev/null 2>&1 &     log: ~/lambda_launcher/hds_followup_<arm>.log
ARM="${ARM:?}"; HDS="${HDS:?}"; EXPL_OWNS=""
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo; AD=${AICR_DURABLE}/artifacts
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; XD=${EXPLORER_DURABLE}/artifacts
LOG=~/lambda_launcher/hds_followup_$ARM.log; log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }
log "follow-up start for $ARM (HD-S $HDS, pid $$)"
for i in $(seq 1 240); do
  R=$($AICR "test -f $AD/HD-S-$ARM/head_sets_contrast.json && echo SETS || echo NOSETS; sacct -j $HDS -X -n -o State -P 2>/dev/null | head -1; ls $AD/HD-S-$ARM/*/attr.npz 2>/dev/null | wc -l" 2>/dev/null | tr '\n' ' ')
  set -- $R; SETS="${1:-}"; ST="${2:-UNKNOWN}"; N="${3:-?}"
  if [ "$SETS" = SETS ]; then
    OUT=$($AICR "cd $AREPO && source slurm/site-aicr.sh && nohup ~/push_explorer_tree.sh artifacts/HD-S-$ARM > ~/push_hds_$ARM.log 2>&1; grep -E 'VERIFIED|MISMATCH' ~/push_hds_$ARM.log | tail -1; ARMS=$ARM STAGES='m4 m2m3' PART=rtx-devel GRES=gpu:1 T=04:00:00 bash slurm/dt001_s6_chain.sh 2>&1 | tail -2" 2>&1)
    log "SETS on AICR ($N attr.npz) -> pushed to Explorer + M4/M2M3 submitted on rtx-devel: $(echo "$OUT" | tr '\n' ' | ')"
    AM4=$(echo "$OUT" | sed -nE 's/.*M4 ([0-9]+) -> readout ([0-9]+).*/\1,\2/p' | head -1); AM2=$(echo "$OUT" | sed -nE 's/.*M2M3 ([0-9]+) -> readout ([0-9]+).*/\1,\2/p' | head -1)
    # wait (up to 40 min) for the Explorer waiters to submit their copies, then guard the race
    for k in $(seq 1 20); do
      EM4=$(grep -E "SUBMITTED m4 .*$ARM: M4 [0-9]+ -> readout [0-9]+" ~/lambda_launcher/a3_s1_m2m3.log | tail -1 | sed -nE 's/.*M4 ([0-9]+) -> readout ([0-9]+).*/\1,\2/p')
      EM2=$(grep -E "SUBMITTED m2m3 .*$ARM: M2M3 [0-9]+ -> readout [0-9]+" ~/lambda_launcher/a3_s1_m2m3.log | tail -1 | sed -nE 's/.*M2M3 ([0-9]+) -> readout ([0-9]+).*/\1,\2/p')
      [ -n "$EM4" ] && [ -n "$EM2" ] && break; sleep 120
    done
    P=""; [ -n "$EM4" ] && [ -n "$AM4" ] && P="$P m4_$ARM:$EM4:$AM4"; [ -n "$EM2" ] && [ -n "$AM2" ] && P="$P m2m3_$ARM:$EM2:$AM2"
    if [ -n "$P" ]; then (cd "$(dirname "$0")/../../.." && PAIRS="$P" nohup bash scripts/rebuttal/plan3/race_stop.sh >/dev/null 2>&1 &); log "race_stop started: $P"; else log "no Explorer copies to race (waiters did not submit within 40 min; AICR copies run alone: M4 $AM4 M2M3 $AM2)"; fi
    exit 0
  fi
  if [ -n "$EXPL_OWNS" ] || [ "${ST#CANCELLED}" != "$ST" ]; then
    # the race guard cancelled the AICR copy: Explorer owns this HD-S. Wait for ITS sets, pull HD-S-<arm>/ to AICR (count + bytes), continue.
    EXPL_OWNS=1
    if $EXP "test -f $XD/HD-S-$ARM/head_sets_contrast.json" 2>/dev/null; then
      THERE=$($EXP "find $XD/HD-S-$ARM -type f | wc -l; du -sb $XD/HD-S-$ARM | cut -f1" 2>/dev/null | tr '\n' ' ')
      HERE=$($AICR "A=$AD; mkdir -p \$A/HD-S-$ARM; rsync -a -e \"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes\" ${EXPLORER_XFER}:$XD/HD-S-$ARM/ \$A/HD-S-$ARM/ && find \$A/HD-S-$ARM -type f | wc -l && du -sb \$A/HD-S-$ARM | cut -f1" 2>/dev/null | tail -2 | tr '\n' ' ')
      log "Explorer owns HD-S: sets there; pulled to AICR here [$HERE] there [$THERE]"
      set -- $HERE $THERE; if [ -n "${1:-}" ] && [ "$1" = "${3:-}" ] && [ "$2" = "${4:-}" ]; then continue; else log "pull not verified; retry next poll"; fi
    else
      [ $((i % 6)) -eq 1 ] && log "poll $i: Explorer owns HD-S $ARM (AICR $HDS $ST); waiting for its sets"
    fi
    sleep 300; continue
  fi
  case "$ST" in
    TIMEOUT|FAILED|NODE_FAIL|OUT_OF_MEMORY)
      OUT=$($AICR "cd $AREPO && source slurm/site-aicr.sh && ARMS=$ARM STAGES=hds PART=rtx-devel GRES=gpu:1 T=04:00:00 bash slurm/dt001_s6_chain.sh 2>&1 | tail -1" 2>&1)
      NEW=$(echo "$OUT" | sed -nE 's/.*HD-S ([0-9]+) -> readout.*/\1/p' | head -1)
      log "HD-S $HDS ended $ST with $N / 100 notes and no sets -> continuation submitted: $OUT"; [ -n "$NEW" ] && HDS=$NEW ;;
  esac
  [ $((i % 6)) -eq 1 ] && log "poll $i: HD-S $HDS $ST, $N / 100 notes, sets $SETS"
  sleep 300
done
log "gave up after 20 h"; exit 1
