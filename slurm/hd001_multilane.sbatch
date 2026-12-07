#!/bin/bash
#SBATCH --job-name=hd001ml
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# One GPU, LANES shards of one HD pass body in parallel (DT-001 §6). The HD passes are interpreter-bound:
# one lane leaves the GPU ~80% idle -- which Explorer's idle-GPU bot cancels -- and three lanes of ~21 GB
# take it to ~99% on an 80-141 GB card. BODY is the per-lane sbatch body (hd001_attribute / _knockin /
# _readside / _locus .sbatch); every env var it reads is inherited. STOP_AFTER is set from the job's own
# time limit so a lane pauses on a note boundary before the wall and the chain's resubmit resumes it.
set -uo pipefail
: "${BODY:?set BODY=slurm/hd001_<pass>.sbatch}"; LANES="${LANES:-3}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"; cd "$PROJ/repo"
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1)   # D-HH:MM:SS | HH:MM:SS | MM:SS
secs=0; if [ -n "$lim" ] && [ "$lim" != "UNLIMITED" ]; then d=0; [[ "$lim" == *-* ]] && { d=${lim%%-*}; lim=${lim#*-}; }
  IFS=: read -r a b c <<< "$lim"; [ -z "${c:-}" ] && { c=$b; b=$a; a=0; }; secs=$(( d*86400 + a*3600 + b*60 + c )); fi
export STOP_AFTER="${STOP_AFTER:-$(( secs > 3600 ? secs - 2400 : 0 ))}"
echo "[$(date -Is)] multilane $BODY lanes=$LANES stop_after=$STOP_AFTER out=${OUT_NAME:-?} on $(hostname)"
pids=(); rc=0
for i in $(seq 0 $((LANES - 1))); do SHARD="$i/$LANES" bash "$BODY" > "$PROJ/slurmlogs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.lane$i.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "[$(date -Is)] multilane done rc=$rc"; exit $rc
