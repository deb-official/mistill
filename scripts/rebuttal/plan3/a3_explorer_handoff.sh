#!/bin/bash
# DT-003 A3 hand-off waiter (runs on the LAPTOP under nohup; needs `ssh aicr-jump` and `ssh explorer` in BatchMode).
# For each fp32 seed: wait for the AICR training's `done` marker, push the run dir AICR -> Explorer (direct, via the xfer
# node; `~/push_explorer_tree.sh` on AICR verifies by containment), then on Explorer submit (a) the own-heads chain
# (HD-S -> M6 k = 8 / 40 -> M2M3) on multigpu H200s and (b) a RACING test eval (AICR's chained eval 1349890 / 1349892 is the
# other copy; the loser is renamed _race_<host>.<dir> on both clusters once the winner is verified, playbook rule 38).
# State file keeps it idempotent; one-shot per seed. Log: ~/lambda_launcher/a3_handoff.log
#   nohup bash scripts/rebuttal/plan3/a3_explorer_handoff.sh >/dev/null 2>&1 &
set -u
LOG=~/lambda_launcher/a3_handoff.log; STATE=~/lambda_launcher/a3_handoff.state; touch "$STATE"
AICR="ssh -o ConnectTimeout=30 -o BatchMode=yes aicr-jump"; EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"
AREPO=${AICR_DURABLE}/repo; XREPO=${EXPLORER_DURABLE}/repo; XD=${EXPLORER_DURABLE}
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "waiter start pid $$"
while true; do
  alldone=1
  for s in 1 2; do
    ARM="Qwen3-4B__mech_fp32_l0.01__s$s"
    grep -q "^submitted $ARM" "$STATE" && continue
    alldone=0
    if $AICR "test -f ${AICR_DURABLE}/artifacts/DT-001/runs/$ARM/done" 2>/dev/null; then
      log "$ARM: done marker seen on AICR; pushing run dir to Explorer"
      OUT=$($AICR "bash ~/push_explorer_tree.sh artifacts/DT-001/runs/$ARM 2>&1 | tail -3")
      log "$ARM: push: $(printf '%s' "$OUT" | tr '\n' ' | ')"
      if printf '%s' "$OUT" | grep -q "VERIFIED"; then
        # v2 (05:05 ET Oct 15): no eval racer -- Explorer's multigpu QOS allows 8 submitted jobs per user and the chain's
        # three GPU stages must fit beside the A2 sweep jobs; AICR's chained test evals (1349890 / 1349892) stand alone.
        # If a stage's sbatch is refused (QOSMaxSubmitJobPerUserLimit), resubmit it later with STAGES=<stage> once its
        # predecessor has COMPLETED (the chain gates on content), and cancel any readout that was queued without its GPU job.
        R=$($EXP "cd $XREPO && source slurm/site-explorer.sh && ARMS=$ARM PART=multigpu GRES=gpu:h200:1 T=06:00:00 bash slurm/dt001_s6_chain.sh 2>&1 | tail -6" 2>&1)
        log "$ARM: Explorer submit: $(printf '%s' "$R" | tr '\n' ' | ')"
        echo "submitted $ARM $(date '+%F %T')" >> "$STATE"
      else
        log "$ARM: push NOT verified; retry next loop"
      fi
    fi
  done
  [ "$alldone" = 1 ] && { log "both seeds handed off; exiting"; exit 0; }
  sleep 300
done
