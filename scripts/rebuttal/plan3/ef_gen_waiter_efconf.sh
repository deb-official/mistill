#!/bin/bash
# ef_gen_waiter_efconf.sh -- ON THE LAPTOP (nohup): Stage 6, the behavioural half of DT-003 A1 on EF-conf (memo A1 §1b item 8: 14
# checkpoints x 33 accepted cases x 4 conditions x N 4), two lanes raced per arm:
#   Explorer multigpu -- ef_arm.sbatch STAGE=gen, one H200 per arm; this waiter SUBMITS within the QoS limits (MaxSubmitPU 8 / MaxJobsPU 4,
#     shared with the pass-2 copies; MAX_SUB = our gen submissions alive), resubmits a partial / TIMEOUT arm (no timing.json) <= MAX_TRIES,
#     pulls a COMPLETED arm to AICR via xfer with count + bytes verification (ef_gen_race.sh's snippet);
#   one Lambda gen box -- lambda_ef_gen_box.sh (box_ef_gen.sh runs ARMS in sequence); each finished arm pulled with pull_ef_gen_box.sh.
# Explorer takes arms from the END of ARMS, the box from the START; the first VERIFIED copy per arm wins and is never mixed (provenance
# appended to <tag>/gen/_sources.tsv on AICR). When every arm is on AICR: ef_read.sh with the frozen ledger (srun cpu), the losing Explorer
# jobs scancelled, the box runner + gen orchestrator killed, the box terminated. State: ~/lambda_launcher/ef_gen_<tag>.jobs (arm jobid epoch;
# a '-' job id clears a finished attempt). Log: ~/lambda_launcher/ef_gen_<tag>.log.
#   TAG=efconf PREFIX=ef_conf nohup bash scripts/rebuttal/plan3/ef_gen_waiter_efconf.sh > ~/lambda_launcher/ef_gen_efconf.log 2>&1 &
set -u
TAG="${TAG:-efconf}"; PREFIX="${PREFIX:-ef_conf}"; N="${N:-4}"; POLL="${POLL:-180}"; MAX_SUB="${MAX_SUB:-5}"; MAX_TRIES="${MAX_TRIES:-3}"
ARMS="${ARMS:-teacher Qwen3-4B__mech__s0 Qwen3-4B__mech__s1 Qwen3-4B__mech__s2 Qwen3-4B__vanilla_bf16__s0 Qwen3-4B__vanilla_bf16__s1 Qwen3-4B__vanilla_bf16__s2 Qwen3-4B__mech_fp32_l0.01__s0 Qwen3-4B__mech_fp32_l0.01__s1 Qwen3-4B__mech_fp32_l0.01__s2 Qwen3-4B__vanilla__s0 Qwen3-4B__vanilla__s1 Qwen3-4B__vanilla__s2 Qwen3-4B__mech_randheads_pool0_l0.3__s0}"
LEDGER="${LEDGER:-${AICR_DURABLE}/artifacts/REBUTTAL/A1/$TAG/approval_ledger.frozen-20261018T2224.csv}"
export PATH=$HOME/.local/bin:$PATH
EXP="ssh -o ConnectTimeout=30 -o BatchMode=yes explorer"; XR=${EXPLORER_DURABLE}/artifacts; XREPO=${EXPLORER_DURABLE}/repo
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo; AR=${AICR_DURABLE}/artifacts
KEY=~/.ssh/lambda-gpu; BST=~/lambda_launcher/ef_gen_box_${TAG}.state; JOBS=~/lambda_launcher/ef_gen_${TAG}.jobs; touch "$JOBS"
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes"
clean() { grep -v "post-quantum\|store now\|openssh.com/pq\|server may need"; }
log() { echo "[$(date '+%F %T')] $*"; }
job_of() { awk -v a="$1" '$1==a{j=$2} END{print j}' "$JOBS"; }
tries_of() { awk -v a="$1" '$1==a && $2 ~ /^[0-9]+$/ {n++} END{print n+0}' "$JOBS"; }
on_aicr() { $AICR "test -s $AR/REBUTTAL/A1/$TAG/gen/$1/timing.json" 2>/dev/null; }
mark_src() { $AICR "mkdir -p $AR/REBUTTAL/A1/$TAG/gen && printf '%s\t%s\t%s\n' '$1' '$2' \"\$(date -Is)\" >> $AR/REBUTTAL/A1/$TAG/gen/_sources.tsv" 2>/dev/null; }
submit() {
  out=$($EXP "cd $XREPO && git pull -q --ff-only 2>/dev/null; source slurm/site-explorer.sh && ARM=$1 TAG=$TAG PREFIX=$PREFIX N=$N STAGE=gen STOP_AFTER=${STOP_AFTER:-20000} sbatch -p multigpu --gres=gpu:h200:1 --time=06:00:00 --job-name=ef_gen_$1 --export=ALL scripts/rebuttal/plan3/ef_arm.sbatch 2>&1" 2>/dev/null | clean | tail -1)
  j=$(echo "$out" | grep -o '[0-9]\+$')
  if [ -n "$j" ]; then echo "$1 $j $(date +%s)" >> "$JOBS"; log "$1: Explorer job $j submitted (try $(tries_of "$1"))"; else log "$1: submit failed: $out"; fi
}
pull_explorer() {   # $1 arm -> prints PULLED <files> <bytes> vs <files> <bytes> | REFUSE_NONEMPTY | error
  $AICR "cd $AREPO && source slurm/site-aicr.sh && A=\$MISTILL_DURABLE/artifacts; X=\"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes\"; S=${EXPLORER_XFER}; D=REBUTTAL/A1/$TAG/gen/$1; [ -n \"\$(ls -A \$A/\$D 2>/dev/null)\" ] && { echo REFUSE_NONEMPTY; exit 0; }; mkdir -p \$A/\$D; rsync -a -e \"\$X\" \$S:$XR/\$D/ \$A/\$D/ && echo \"PULLED \$(find \$A/\$D -type f | wc -l) \$(du -sb \$A/\$D | cut -f1) vs \$(\$X \$S \"find $XR/\$D -type f | wc -l; du -sb $XR/\$D | cut -f1\" | tr '\n' ' ')\"" 2>/dev/null | clean | tail -1
}
log "ef_gen_waiter started: tag $TAG prefix $PREFIX n $N; $(echo $ARMS | wc -w | tr -d ' ') arms; max_sub $MAX_SUB; ledger $(basename "$LEDGER")"
REV=$(echo $ARMS | tr ' ' '\n' | tail -r 2>/dev/null || echo $ARMS | tr ' ' '\n' | tac); REV=$(echo $REV | tr '\n' ' ')
while :; do
  DONE=""; ALIVE=0; box_ip=$(awk '$1=="ip"{print $2}' "$BST" 2>/dev/null | tail -1)
  for arm in $ARMS; do
    if on_aicr "$arm"; then DONE="$DONE $arm"; continue; fi
    j=$(job_of "$arm"); [ "$j" = "-" ] && j=""
    if [ -n "$j" ]; then
      st=$($EXP "sacct -j $j -X -n -o State -P 2>/dev/null | head -1 | tr -d ' '; test -s $XR/REBUTTAL/A1/$TAG/gen/$arm/timing.json && echo TIMING" 2>/dev/null | clean | tr '\n' ' ')
      case "$st" in
        *PENDING*|*RUNNING*|*COMPLETING*|"") ALIVE=$((ALIVE+1)) ;;
        *) if echo "$st" | grep -q TIMING; then
             out=$(pull_explorer "$arm"); log "$arm: Explorer $j ended ($st) -> $out"
             if echo "$out" | grep -q "^PULLED"; then set -- $out
               if [ "$2" = "$5" ] && [ "$3" = "$6" ]; then mark_src "$arm" "explorer:$j"; DONE="$DONE $arm"; log "$arm: VERIFIED from Explorer ($2 files, $3 B)"; continue; else log "$arm: pull mismatch, retrying next poll"; fi
             fi
           else
             log "$arm: Explorer $j ended ($st) without timing.json -> attempt cleared ($(tries_of "$arm") / $MAX_TRIES used)"; echo "$arm - $(date +%s)" >> "$JOBS"
           fi ;;
      esac
    fi
    if [ -n "$box_ip" ] && $SSHB "ubuntu@$box_ip" "test -f ~/mistill/logs/ef_gen_$arm.done" 2>/dev/null; then
      out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; bash scripts/rebuttal/plan3/pull_ef_gen_box.sh ubuntu@$box_ip $TAG $arm 2>&1 | tail -3" 2>/dev/null | clean | tr '\n' ' ')
      log "$arm: box copy done -> $out"
      echo "$out" | grep -q PULL_OK && { mark_src "$arm" "box:$box_ip"; DONE="$DONE $arm"; log "$arm: VERIFIED from the box"; continue; }
    fi
  done
  n=$(echo $DONE | wc -w | tr -d ' '); total=$(echo $ARMS | wc -w | tr -d ' ')
  if [ "$n" -ge "$total" ]; then break; fi
  # submissions: Explorer takes arms from the end; skip arms the box has started (its log exists) unless the box is absent
  cap=$((MAX_SUB - ALIVE))
  for arm in $REV; do
    [ "$cap" -le 0 ] && break
    case " $DONE " in *" $arm "*) continue;; esac
    j=$(job_of "$arm"); [ "$j" = "-" ] && j=""; [ -n "$j" ] && continue
    [ "$(tries_of "$arm")" -ge "$MAX_TRIES" ] && continue
    if [ -n "$box_ip" ] && $SSHB "ubuntu@$box_ip" "test -f ~/mistill/logs/ef_gen_$arm.log" 2>/dev/null; then continue; fi
    submit "$arm"; cap=$((cap-1))
  done
  log "on AICR: $n / $total [$DONE]; Explorer gen jobs alive $ALIVE; box ${box_ip:-none}"
  sleep "$POLL"
done
log "=== all $total arms on AICR; ef_read $TAG (accepted cases only; frozen ledger)"
$AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; source slurm/site-aicr.sh && srun --input=none -p cpu -t 30 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX $LEDGER 2>&1 | tail -60" 2>/dev/null | clean
log "=== stopping the losing copies"
for arm in $ARMS; do j=$(job_of "$arm"); [ "$j" = "-" ] && j=""; [ -z "$j" ] && continue
  st=$($EXP "sacct -j $j -X -n -o State -P 2>/dev/null | head -1 | tr -d ' '" 2>/dev/null | clean)
  case "$st" in RUNNING|PENDING) $EXP "scancel $j" 2>/dev/null; log "scancelled Explorer $j ($arm)";; esac
done
if [ -n "$box_ip" ]; then
  $SSHB "ubuntu@$box_ip" 'pkill -9 -f "[b]ox_ef_gen"; pkill -9 -f "[e]f_generate.py"; sleep 2; tar czf - -C ~/mistill logs 2>/dev/null' > ~/lambda_launcher/ef_gen_box_${TAG}.boxlogs.tgz 2>/dev/null
  pkill -f "[l]ambda_ef_gen_box.sh" 2>/dev/null; log "gen orchestrator killed"
  bid=$(awk '$1=="id"{print $2}' "$BST" | tail -1); [ -n "$bid" ] && { lambda-cloud term "$bid" 2>&1 | tail -1; log "box $bid terminated"; }
fi
log "ef_gen_waiter finished"
