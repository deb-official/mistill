#!/bin/bash
# ef_hf_race_stop_efconf.sh -- ON THE LAPTOP (nohup): Stage 7 shards raced between AICR rtx-batch (ef_arm.sbatch STAGE=hf, 24-h wall,
# OUT_SUB=hf_shards/<arm>/aicr_shard<I>) and the Lambda box orchestrators (lambda_ef_box.sh <arm> I/N -> hf_shards/<arm>/shard<I>).
# ONE copy per shard, decided as early as possible (user, 2026-10-19 00:3x: "race on rtx-batch and see if they start within a couple of hours"):
#   AICR job RUNNING and the shard's Lambda orchestrator has NO box yet  -> kill that orchestrator (+ its in-flight launch), no second copy;
#   AICR job RUNNING and the shard's box already exists                  -> scancel the AICR job (the box is ahead and paid for);
#   AICR job done (slurm log "done: ... generation wall")               -> mv aicr_shard<I> -> shard<I>; kill the orchestrator; terminate its box;
#   Lambda orchestrator DONE first                                      -> scancel AICR; mv aicr_shard<I> -> _race_aicr.shard<I>;
#   AICR job ended without done (FAILED / TIMEOUT / OOM) while it owns the shard -> resubmit (resumable) <= MAX_TRIES.
# Orphan guard: any Lambda instance named dt003-ef-<arm>-<I> whose orchestrator is dead is terminated. Sources -> <tag>/hf_shards/_sources.tsv.
# Jobs file ~/lambda_launcher/ef_hf_race_<tag>.jobs (arm I/N jobid epoch); log ~/lambda_launcher/ef_hf_race_<tag>.log.
#   TAG=efconf nohup bash scripts/rebuttal/plan3/ef_hf_race_stop_efconf.sh > ~/lambda_launcher/ef_hf_race_efconf.log 2>&1 &
set -u
TAG="${TAG:-efconf}"; PREFIX="${PREFIX:-ef_conf}"; POLL="${POLL:-300}"; MAX_TRIES="${MAX_TRIES:-3}"
EXCLUDE_NODES="${EXCLUDE_NODES:-a0005}"   # a0005: uncorrectable ECC error on a GPU, 2026-10-19 00:38 (two shards died in their first seconds)
JOBS=~/lambda_launcher/ef_hf_race_${TAG}.jobs; touch "$JOBS"
AICR="ssh -o ConnectTimeout=40 -o BatchMode=yes aicr-jump"; AREPO=${AICR_DURABLE}/repo; AR=${AICR_DURABLE}/artifacts; SL=/scratch/$USER/mistill/slurmlogs
LEDGER="${LEDGER:-$AR/REBUTTAL/A1/$TAG/approval_ledger.frozen-20261018T2224.csv}"
export PATH=$HOME/.local/bin:$PATH
clean() { grep -v "post-quantum\|store now\|openssh.com/pq\|server may need"; }
log() { echo "[$(date '+%F %T')] $*"; }
sets_of() { case "$1" in teacher) echo "--set named=L30H11,L38H39 --set top40=@$AR/HD-002/head_sets_contrast.json:P2C:40";; *) echo "--set top40=@$AR/HD-S-$1/head_sets_contrast.json:P2C:40";; esac; }
submit() {  # arm I/N
  local arm=$1 sh=$2 I=${2%%/*}
  out=$($AICR "cd $AREPO && git pull -q --ff-only 2>/dev/null; source slurm/site-aicr.sh && ARM=$arm TAG=$TAG PREFIX=$PREFIX N=4 STAGE=hf DRAWS=1 REGIME=decode INTERVENTIONS=clean,sham,target SETS=\"$(sets_of "$arm")\" SHARD=$sh PROMPT_CACHE=fresh LEDGER=$LEDGER STOP_AFTER=82000 MISTILL_KEYMASK_FAST=1 OUT_SUB=hf_shards/$arm/aicr_shard$I sbatch -p rtx-batch --gres=gpu:rtx_pro_6000:1 --time=24:00:00 --mem=64G -c 4 ${EXCLUDE_NODES:+--exclude=$EXCLUDE_NODES} --job-name=ef_hf_${arm}_$I --export=ALL scripts/rebuttal/plan3/ef_arm.sbatch 2>&1" 2>/dev/null | clean | tail -1)
  j=$(echo "$out" | grep -o '[0-9]\+$'); if [ -n "$j" ]; then echo "$arm $sh $j $(date +%s)" >> "$JOBS"; log "$arm $sh: AICR rtx-batch job $j submitted"; else log "$arm $sh: submit failed: $out"; fi
}
job_of() { awk -v a="$1" -v s="$2" '$1==a && $2==s {j=$3} END{print j}' "$JOBS"; }
tries_of() { awk -v a="$1" -v s="$2" '$1==a && $2==s && $3 ~ /^[0-9]+$/ {n++} END{print n+0}' "$JOBS"; }
OWNERS=""           # "arm:I=aicr arm:I=lambda ..." (bash 3.2: no associative arrays)
owner_of() { echo " $OWNERS " | tr " " "\n" | awk -F= -v k="$1" '$1==k{print $2}' | tail -1; }
set_owner() { OWNERS="$OWNERS $1=$2"; }
mark() { $AICR "mkdir -p $AR/REBUTTAL/A1/$TAG/hf_shards && printf '%s\t%s\t%s\t%s\n' '$1' '$2' '$3' \"\$(date -Is)\" >> $AR/REBUTTAL/A1/$TAG/hf_shards/_sources.tsv" 2>/dev/null; }
kill_orch() {  # arm I/N -> kills the orchestrator and any in-flight launch for this shard
  local arm=$1 sh=$2 I=${2%%/*}
  for pid in $(pgrep -f "lambda_ef_box.sh $arm $sh"); do kill "$pid" 2>/dev/null; done
  pkill -f "lambda-cloud launch .*--name dt003-ef-${arm//__/-}-$I " 2>/dev/null; pkill -f "lambda-cloud launch .*--name dt003-ef-${arm//__/-}-$I$" 2>/dev/null
}
# initial submissions for shards listed in SHARDS (space-separated "arm I/N")
SHARDS="${SHARDS:-}"
for spec in $(echo "$SHARDS" | tr ';' '\n' | tr ' ' '_'); do arm=${spec%%_[0-9]/[0-9]*}; sh=${spec##*_}; [ -n "$(job_of "$arm" "$sh")" ] || submit "$arm" "$sh"; done
log "race stopper started: tag $TAG; shards: $(awk '{print $1":"$2}' "$JOBS" | sort -u | tr '\n' ' ')"
while :; do
  open=0
  LIVE_IDS=$(lambda-cloud ls 2>/dev/null | awk '$3 ~ /^gpu_/ && $4 != "terminating" && $4 != "terminated" {print $1}' | tr "\n" " ")
  for key in $(awk '{print $1":"$2}' "$JOBS" | sort -u); do
    arm=${key%%:*}; sh=${key##*:}; I=${sh%%/*}; k2="$arm:$I"
    [ -n "$(owner_of "$k2")" ] && continue
    jid=$(job_of "$arm" "$sh"); open=$((open+1))
    st=$($AICR "sacct -j $jid -X -n -o State -P 2>/dev/null | head -1 | tr -d ' '; grep -q 'done: .*generation wall' $SL/ef_hf_${arm}_$I.$jid.out 2>/dev/null && echo AICR_DONE" 2>/dev/null | clean | tr '\n' ' ')
    olog=~/lambda_launcher/ef_box_${arm}_$I.log; ost=~/lambda_launcher/ef_box_${arm}_$I.state
    opid=$(pgrep -f "lambda_ef_box.sh $arm $sh" | head -1); boxid=$(awk '$1=="id"{print $2}' "$ost" 2>/dev/null | tail -1)
    if [ -n "$boxid" ] && ! echo "$LIVE_IDS" | grep -q "$boxid"; then boxid=""; fi   # a state file may name a box that no longer exists (03:22 incident)
    ldone=$(grep -c "DONE $arm shard $sh" "$olog" 2>/dev/null); ldone=${ldone:-0}
    if echo "$st" | grep -q AICR_DONE; then
      kill_orch "$arm" "$sh"; [ -n "$boxid" ] && { lambda-cloud term "$boxid" 2>&1 | tail -1; log "$k2: Lambda box $boxid terminated (loser)"; }
      $AICR "D=$AR/REBUTTAL/A1/$TAG/hf_shards/$arm; [ -d \$D/aicr_shard$I ] && [ ! -e \$D/shard$I ] && mv \$D/aicr_shard$I \$D/shard$I; ls \$D" 2>/dev/null | clean | tr '\n' ' ' | sed 's/^/    /'
      mark "$arm" "$sh" "aicr:$jid"; set_owner "$k2" aicr; log "$k2: AICR job $jid DONE -> shard$I from AICR; orchestrator killed"; continue
    fi
    if [ "${ldone:-0}" -ge 1 ]; then
      case "$st" in *RUNNING*|*PENDING*|*COMPLETING*) $AICR "scancel $jid" 2>/dev/null; log "$k2: Lambda DONE first -> AICR job $jid cancelled";; esac
      $AICR "D=$AR/REBUTTAL/A1/$TAG/hf_shards/$arm; [ -d \$D/aicr_shard$I ] && mv \$D/aicr_shard$I \$D/_race_aicr.shard$I; true" 2>/dev/null
      mark "$arm" "$sh" "lambda:$boxid"; set_owner "$k2" lambda; log "$k2: Lambda shard DONE -> AICR partial renamed _race_aicr.shard$I"; continue
    fi
    case "$st" in
      *RUNNING*)
        if [ -z "$boxid" ] && [ -n "$opid" ]; then kill_orch "$arm" "$sh"; log "$k2: AICR job $jid RUNNING and no Lambda box yet -> orchestrator $opid killed (AICR owns the shard)"; fi
        if [ -n "$boxid" ]; then
          $AICR "scancel $jid" 2>/dev/null; echo "$arm $sh - $(date +%s)" >> "$JOBS"; log "$k2: AICR job $jid started but the Lambda box $boxid already runs this shard -> AICR cancelled (box keeps it)"
          mark "$arm" "$sh" "lambda:$boxid(pending)"; set_owner "$k2" lambda
        fi ;;
      *PENDING*|*COMPLETING*|"") : ;;
      *)  # ended without done
        if [ -z "$boxid" ] && [ "$(tries_of "$arm" "$sh")" -lt "$MAX_TRIES" ]; then log "$k2: AICR job $jid ended ($st) before done and no Lambda box holds the shard -> resubmitting (resumable; excluding $EXCLUDE_NODES)"; submit "$arm" "$sh"
        elif [ -n "$boxid" ]; then log "$k2: AICR job $jid ended ($st); the Lambda box $boxid holds the shard"; echo "$arm $sh - $(date +%s)" >> "$JOBS"
        else log "$k2: AICR job $jid ended ($st); tries exhausted and no Lambda box -- MANUAL"; fi ;;
    esac
  done
  # orphan guard: a dt003-ef-<arm>-<I> instance that NO live orchestrator owns. Expected names are derived from the live process table
  # (the orchestrator names its box dt003-ef-${arm//__/-}-$I), never parsed back from the instance name (the 00:35 incident: "Qwen3-4B"'s
  # hyphen was turned into "__" and three live boxes were terminated). An instance named in any state file is also spared.
  live_names=$(pgrep -fl "lambda_ef_box.sh" | sed -n 's/.*lambda_ef_box\.sh \([^ ]*\) \([0-9]*\)\/[0-9]*.*/dt003-ef-\1-\2/p' | sed 's/__/-/g' | sort -u)
  lambda-cloud ls 2>/dev/null | awk '$2 ~ /^dt003-ef-/ {print $1, $2}' | while read -r id name; do
    echo "$live_names" | grep -qx "$name" && continue
    grep -l "^id $id" ~/lambda_launcher/ef_box_*.state >/dev/null 2>&1 && continue
    lambda-cloud term "$id" 2>&1 | tail -1; log "ORPHAN instance $name ($id) terminated: no live orchestrator and no state file names it"
  done
  log "open shards: $open; owners:$OWNERS"
  [ "$open" -eq 0 ] && break
  sleep "$POLL"
done
log "race stopper finished: every raced shard has one owner"
