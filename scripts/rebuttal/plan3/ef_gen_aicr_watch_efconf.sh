#!/bin/bash
# ef_gen_aicr_watch_efconf.sh -- ON THE LAPTOP (nohup): Stage 6, the behavioural half of DT-003 A1 on EF-conf, on AICR rtx-batch
# (decision 2026-10-19 00:5x ET: rtx-batch starts 1-GPU jobs within minutes, so the cluster replaces the Lambda gen box and the
# one-slot Explorer lane). Submits one ef_arm.sbatch STAGE=gen job per arm (one RTX Pro 6000, 24-h wall, STOP_AFTER 82000, --exclude
# a0005 [ECC]); each poll, an arm whose job ended without <tag>/gen/<arm>/timing.json is resubmitted (resumable; <= MAX_TRIES); when every
# arm has timing.json: provenance to <tag>/gen/_sources.tsv, ef_read.sh with the frozen ledger (srun cpu), exit.
# Jobs file ~/lambda_launcher/ef_gen_aicr_<tag>.jobs (arm jobid epoch). Log ~/lambda_launcher/ef_gen_aicr_<tag>.log.
#   TAG=efconf PREFIX=ef_conf nohup bash scripts/rebuttal/plan3/ef_gen_aicr_watch_efconf.sh > ~/lambda_launcher/ef_gen_aicr_efconf.log 2>&1 &
set -u
TAG="${TAG:-efconf}"; PREFIX="${PREFIX:-ef_conf}"; N="${N:-4}"; POLL="${POLL:-300}"; MAX_TRIES="${MAX_TRIES:-6}"; EXCLUDE_NODES="${EXCLUDE_NODES:-a0005}"
# rtx-batch schedules with bf_max_job_user_part=5: backfill looks at our 5 highest-priority pending jobs per partition only, and 24-h walls rarely
# fit the gaps before planned high-priority jobs -> rolling window (<= MAX_PENDING_TOTAL of OUR pending jobs on rtx-batch, HF shards included)
# and resumable 4-h chunks (STOP_AFTER pauses the generator before the wall; the next chunk resumes from the existing files).
WALL="${WALL:-04:00:00}"; STOP_AFTER="${STOP_AFTER:-13000}"; MAX_PENDING_TOTAL="${MAX_PENDING_TOTAL:-5}"
ARMS="${ARMS:-teacher Qwen3-4B__mech__s0 Qwen3-4B__mech__s1 Qwen3-4B__mech__s2 Qwen3-4B__vanilla_bf16__s0 Qwen3-4B__vanilla_bf16__s1 Qwen3-4B__vanilla_bf16__s2 Qwen3-4B__mech_fp32_l0.01__s0 Qwen3-4B__mech_fp32_l0.01__s1 Qwen3-4B__mech_fp32_l0.01__s2 Qwen3-4B__vanilla__s0 Qwen3-4B__vanilla__s1 Qwen3-4B__vanilla__s2 Qwen3-4B__mech_randheads_pool0_l0.3__s0}"
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo; AR=${AICR_DURABLE}/artifacts
LEDGER="${LEDGER:-$AR/REBUTTAL/A1/$TAG/approval_ledger.frozen-20261018T2224.csv}"
JOBS=~/lambda_launcher/ef_gen_aicr_${TAG}.jobs; touch "$JOBS"
clean() { grep -v "post-quantum\|store now\|openssh.com/pq\|server may need"; }
log() { echo "[$(date '+%F %T')] $*"; }
job_of() { awk -v a="$1" '$1==a{j=$2} END{print j}' "$JOBS"; }
tries_of() { awk -v a="$1" '$1==a && $2 ~ /^[0-9]+$/ {n++} END{print n+0}' "$JOBS"; }
submit() {
  out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; source slurm/site-aicr.sh && ARM=$1 TAG=$TAG PREFIX=$PREFIX N=$N STAGE=gen STOP_AFTER=$STOP_AFTER sbatch -p rtx-batch --gres=gpu:rtx_pro_6000:1 --time=$WALL --mem=64G -c 4 --exclude=$EXCLUDE_NODES --job-name=ef_gen_$1 --export=ALL scripts/rebuttal/plan3/ef_arm.sbatch 2>&1" 2>/dev/null | clean | tail -1)
  j=$(echo "$out" | grep -o '[0-9]\+$'); if [ -n "$j" ]; then echo "$1 $j $(date +%s)" >> "$JOBS"; log "$1: rtx-batch job $j submitted (try $(tries_of "$1"))"; else log "$1: submit failed: $out"; fi
}
pending_total() { $AICR "squeue -u \$USER -h -t PENDING -p rtx-batch | wc -l" 2>/dev/null | clean | tr -d " "; }
log "AICR gen watcher started: tag $TAG; $(echo $ARMS | wc -w | tr -d ' ') arms; wall $WALL stop-after $STOP_AFTER; <= $MAX_PENDING_TOTAL pending in all; exclude $EXCLUDE_NODES"
while :; do
  DONE=""
  WANT=""
  for arm in $ARMS; do
    # done = every condition dir holds n_cases x N generation files (timing.json alone is NOT completion: a paused chunk writes it too --
    # 2026-10-19 07:40 the teacher arm was declared done with 416 / 528 generations)
    if $AICR "d=$AR/REBUTTAL/A1/$TAG/gen/$arm; test -s \$d/timing.json && for c in original flipped irrelevant order; do [ \$(ls \$d/\$c/generations 2>/dev/null | wc -l) -ge ${EXPECT_PER_COND:-132} ] || exit 1; done" 2>/dev/null; then DONE="$DONE $arm"; continue; fi
    j=$(job_of "$arm"); [ "$j" = "-" ] && j=""
    if [ -z "$j" ]; then WANT="$WANT $arm"; continue; fi
    st=$($AICR "sacct -j $j -X -n -o State -P 2>/dev/null | head -1 | tr -d ' '" 2>/dev/null | clean)
    case "$st" in
      PENDING|RUNNING|COMPLETING|"") : ;;
      *) if [ "$(tries_of "$arm")" -lt "$MAX_TRIES" ]; then log "$arm: job $j ended ($st) without timing.json -> next chunk when the window allows"; echo "$arm - $(date +%s)" >> "$JOBS"; WANT="$WANT $arm"; else log "$arm: job $j ended ($st); tries exhausted -- MANUAL"; fi ;;
    esac
  done
  pend=$(pending_total); pend=${pend:-0}
  for arm in $WANT; do
    [ "$pend" -ge "$MAX_PENDING_TOTAL" ] && break
    submit "$arm"; pend=$((pend+1))
  done
  n=$(echo $DONE | wc -w | tr -d ' '); total=$(echo $ARMS | wc -w | tr -d ' ')
  log "on AICR: $n / $total [$DONE]; our pending on rtx-batch: $pend; waiting for a window:$WANT"
  [ "$n" -ge "$total" ] && break
  sleep "$POLL"
done
for arm in $ARMS; do $AICR "mkdir -p $AR/REBUTTAL/A1/$TAG/gen && printf '%s\t%s\t%s\n' '$arm' 'aicr:$(job_of "$arm")' \"\$(date -Is)\" >> $AR/REBUTTAL/A1/$TAG/gen/_sources.tsv" 2>/dev/null; done
log "=== all $total arms on AICR; ef_read $TAG (accepted cases only; frozen ledger)"
$AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; source slurm/site-aicr.sh && srun --input=none -p cpu -t 30 -c 4 --mem 16G --job-name efread bash scripts/rebuttal/plan3/ef_read.sh $TAG $PREFIX $LEDGER 2>&1 | tail -60" 2>/dev/null | clean
log "AICR gen watcher finished"
