#!/bin/bash
# DT-003: submit ONE owed chain stage (STAGES=m4 or m2m3, default m2m3) for ARM on Explorer once the arm's HD-S head sets exist
# and the multigpu submit count (array tasks counted) is below the 8-job cap. Runs on the LAPTOP under nohup; polls every 5 min;
# gives up after 14 h. One submission, then exit. Written for A3's s1 (11:58 ET Oct 15); generalized 21:50 ET for A2's picks.
#   ARM=<arm> STAGES=m4 nohup bash scripts/rebuttal/plan3/a3_s1_m2m3_waiter.sh >/dev/null 2>&1 &   log: ~/lambda_launcher/a3_s1_m2m3.log
ARM="${ARM:-Qwen3-4B__mech_fp32_l0.01__s1}"; STAGES="${STAGES:-m2m3}"; NEED_SETS="${NEED_SETS:-1}"   # NEED_SETS=0 for STAGES=hds (only a free slot is needed)
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; XREPO=${EXPLORER_DURABLE}/repo; XD=${EXPLORER_DURABLE}
LOG=~/lambda_launcher/a3_s1_m2m3.log; log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }
log "waiter start for $ARM stage $STAGES (pid $$)"
for i in $(seq 1 168); do
  R=$($EXP "test -f $XD/artifacts/HD-S-$ARM/head_sets_contrast.json && echo SETS || echo NOSETS; squeue -h -u \$USER -p multigpu -r | wc -l; squeue -h -u \$USER -n ${STAGES}_$ARM -o %i" 2>/dev/null | tr '\n' ' ')
  set -- $R; SETS="$1"; N="${2:-99}"; EXISTING="$3"
  if [ -n "$EXISTING" ]; then log "${STAGES}_$ARM already queued ($EXISTING); exit"; exit 0; fi
  if { [ "$SETS" = SETS ] || [ "$NEED_SETS" = 0 ]; } && [ "$N" -lt 8 ] 2>/dev/null; then
    OUT=$($EXP "cd $XREPO && source slurm/site-explorer.sh && ARMS=$ARM STAGES=$STAGES PART=multigpu GRES=gpu:h200:1 T=06:00:00 bash slurm/dt001_s6_chain.sh 2>&1 | tail -4" 2>&1)
    log "SUBMITTED $STAGES (count was $N): $OUT"; exit 0
  fi
  [ $((i % 6)) -eq 1 ] && log "poll $i: sets=$SETS multigpu=$N"
  sleep 300
done
log "gave up after 14 h"; exit 1
