#!/bin/bash
#SBATCH --job-name=s6arm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-001 §6, one arm end to end in ONE allocation: HD-S if missing -> M4 (no pass 1) -> M2/M3 -> M5 (if in
# LOCUS_ARMS), LANES lanes on the one GPU, readouts in-job -- so an arm costs one queue ticket, not eight
# (Explorer's QOS caps submitted jobs at ~8). Every pass is resumable per note: STOP_AFTER is set from the
# job's wall, the chain records what is done, and resubmitting the same job finishes it.
#   ARM=Qwen3-4B__vanilla__s1 LOCUS_ARMS=Qwen3-4B__vanilla__s1 sbatch [-p ... --gres=... -t ...] slurm/dt001_s6_arm.sbatch
set -uo pipefail
: "${ARM:?set ARM}"; : "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
cd "${MISTILL_ROOT:-/scratch/$USER/mistill}/repo"
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1); secs=0
if [ -n "$lim" ] && [ "$lim" != "UNLIMITED" ]; then d=0; [[ "$lim" == *-* ]] && { d=${lim%%-*}; lim=${lim#*-}; }
  IFS=: read -r a b c <<< "$lim"; [ -z "${c:-}" ] && { c=$b; b=$a; a=0; }; secs=$(( d*86400 + a*3600 + b*60 + c )); fi
export STOP_AFTER=$(( secs > 3600 ? secs - 2400 : 0 )) LANES="${LANES:-3}"
echo "[$(date -Is)] §6 arm $ARM on $(hostname); wall ${secs}s, stop_after $STOP_AFTER, lanes $LANES, locus_arms '${LOCUS_ARMS:-}'"
ARMS="$ARM" bash slurm/lambda_dt001_chain.sh
echo "[$(date -Is)] arm job done"
