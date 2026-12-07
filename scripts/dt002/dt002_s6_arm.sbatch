#!/bin/bash
#SBATCH --job-name=dt2s6
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-002 Stage 3 (copy of slurm/dt001_s6_arm.sbatch over scripts/dt002/dt002_chain.sh), one arm end to end in ONE allocation: HD-S if missing -> M4 (no pass 1) -> M2/M3 -> M5 (if in
# LOCUS_ARMS), LANES lanes on the one GPU, readouts in-job -- so an arm costs one queue ticket, not eight
# (Explorer's QOS caps submitted jobs at ~8). Every pass is resumable per note: STOP_AFTER is set from the
# job's wall, the chain records what is done, and resubmitting the same job finishes it.
#   ARM=Qwen3-4B__mech_qwq__s0 STAGES="hds m4 m2m3" sbatch [-p ... --gres=... -t ...] scripts/dt002/dt002_s6_arm.sbatch
set -uo pipefail
: "${ARM:?set ARM}"; : "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
cd "${MISTILL_ROOT:-/scratch/$USER/mistill}/repo"
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1); secs=0
if [ -n "$lim" ] && [ "$lim" != "UNLIMITED" ]; then d=0; [[ "$lim" == *-* ]] && { d=${lim%%-*}; lim=${lim#*-}; }
  IFS=: read -r a b c <<< "$lim"; [ -z "${c:-}" ] && { c=$b; b=$a; a=0; }; secs=$(( d*86400 + a*3600 + b*60 + c )); fi
export STOP_AFTER=$(( secs > 3600 ? secs - 2400 : 0 )) LANES="${LANES:-3}"
echo "[$(date -Is)] DT-002 §3 arm $ARM on $(hostname); wall ${secs}s, stop_after $STOP_AFTER, lanes $LANES, locus_arms '${LOCUS_ARMS:-}'"
ARMS="$ARM" bash scripts/dt002/dt002_chain.sh
echo "[$(date -Is)] arm job done"
