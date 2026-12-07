#!/bin/bash
# DT-003 A1 (Stage 5 pilot): follow the HF causal-half jobs on Explorer multigpu, one per arm. When a job ends with the
# generator's "wall budget spent ... pausing; rerun to resume" (its --stop-after) or TIMEOUT, resubmit the same line (the
# run is resumable per (arm, cond, case)); when every arm has logged "done:", pull hf/ + ref_means/ to AICR (verified by
# count and bytes) and run ef_read.sh there under srun -p cpu. Laptop side (macOS bash 3.2), run under nohup:
#   JOBS="teacher:11155250 Qwen3-4B__mech__s0:11155251 Qwen3-4B__vanilla_bf16__s0:11155252" TAG=pilot_dev30_au2 \
#   PREFIX=ef_pilot30a2 nohup bash scripts/rebuttal/plan3/ef_hf_waiter.sh > ~/lambda_launcher/ef_hf_pilot.log 2>&1 &
# Env: N DRAWS REGIME STOP_AFTER WALL (the resubmit line), POLL (s), MAX_RESUBMIT (per arm).
set -u
JOBS="${JOBS:?arm:jobid ...}"; TAG="${TAG:?}"; PREFIX="${PREFIX:?}"
N="${N:-4}"; DRAWS="${DRAWS:-1}"; REGIME="${REGIME:-decode}"; STOP_AFTER="${STOP_AFTER:-82000}"; WALL="${WALL:-24:00:00}"
POLL="${POLL:-600}"; MAX_RESUBMIT="${MAX_RESUBMIT:-3}"
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; XREPO=${EXPLORER_DURABLE}/repo; XD=${EXPLORER_DURABLE}
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo
log() { echo "[$(date '+%F %T')] $*"; }
STATE="$JOBS"; DONE=""; FAILED=""
log "ef_hf_waiter started: tag=$TAG prefix=$PREFIX jobs=[$STATE] poll=${POLL}s"
while :; do
  NEW=""
  for item in $STATE; do
    arm=${item%%:*}; rest=${item#*:}; jid=${rest%%:*}; nres=${rest#*:}; [ "$nres" = "$rest" ] && nres=0
    st=$($EXP "sacct -j $jid -X -n -o State -P 2>/dev/null | head -1" 2>/dev/null | tr -d ' ')
    case "$st" in
      COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED)
        tail=$($EXP "grep -E 'generations to do|pausing; rerun|done: |Traceback|FATAL|ef_arm hf arm=.* exit' /scratch/\$USER/mistill/slurmlogs/ef_hf_$arm.$jid.out 2>/dev/null | tail -4" 2>/dev/null)
        log "$arm job $jid ended $st; log: $(echo "$tail" | tr '\n' ' ' | cut -c1-320)"
        if echo "$tail" | grep -q "done: "; then DONE="$DONE $arm"; log "$arm COMPLETE"
        elif echo "$tail" | grep -q "Traceback\|FATAL"; then FAILED="$FAILED $arm"; log "$arm FAILED -- not resubmitting (read the log)"
        elif [ "$nres" -ge "$MAX_RESUBMIT" ]; then FAILED="$FAILED $arm"; log "$arm: resubmit limit $MAX_RESUBMIT reached"
        else
          nj=$($EXP "cd $XREPO && source slurm/site-explorer.sh && ARM=$arm TAG=$TAG PREFIX=$PREFIX N=$N STAGE=hf DRAWS=$DRAWS REGIME=$REGIME STOP_AFTER=$STOP_AFTER LEDGER=$XD/artifacts/REBUTTAL/A1/$TAG/approval_ledger.csv sbatch --parsable -p multigpu --gres=gpu:h200:1 --time=$WALL -J ef_hf_$arm scripts/rebuttal/plan3/ef_arm.sbatch" 2>/dev/null | tail -1 | cut -d';' -f1)
          if echo "$nj" | grep -qE '^[0-9]+$'; then nres=$((nres + 1)); log "$arm RESUBMITTED as $nj (resume $nres / $MAX_RESUBMIT)"; NEW="$NEW $arm:$nj:$nres"
          else log "$arm resubmit failed (will retry next poll): $nj"; NEW="$NEW $arm:$jid:$nres"; fi
        fi ;;
      "") log "$arm job $jid: sacct returned nothing (transient)"; NEW="$NEW $arm:$jid:$nres" ;;
      *) NEW="$NEW $arm:$jid:$nres" ;;
    esac
  done
  STATE="$NEW"
  [ -z "$(echo $STATE)" ] && break
  sleep "$POLL"
done
log "all arms ended: DONE=[$DONE] FAILED=[$FAILED]"
$AICR "cd $AREPO && source slurm/site-aicr.sh && A=\$MISTILL_DURABLE/artifacts; X=\"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes\"; S=${EXPLORER_XFER}; R=$XD/artifacts
for D in REBUTTAL/A1/$TAG/hf REBUTTAL/A1/$TAG/ref_means; do mkdir -p \$A/\$D; rsync -a -e \"\$X\" \$S:\$R/\$D/ \$A/\$D/ && echo \"pulled \$D: \$(find \$A/\$D -type f | wc -l) files / \$(du -sb \$A/\$D | cut -f1) B on AICR vs \$(\$X \$S \"find \$R/\$D -type f | wc -l; du -sb \$R/\$D | cut -f1\" | tr '\n' ' ') on Explorer\"; done
echo '=== ef_read (behavioural + HF)'; srun -p cpu -t 30 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX \$A/REBUTTAL/A1/$TAG/approval_ledger.csv 2>&1 | grep -v '^srun:' | tail -90 | cut -c1-240" 2>&1 | grep -v "post-quantum\|store now\|openssh.com/pq\|server may need"
log "ef_hf_waiter finished"
