#!/bin/bash
#SBATCH --job-name=dt005rel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 gate 3 on one GPU: scripts/dt005/pilot_reliability.sh (throughput, the longest items' memory, the exact-resume test).
#   sbatch -p multigpu --gres=gpu:h200:1 --export=ALL scripts/dt005/pilot_reliability.sbatch      (after source slurm/site-<host>.sh)
set -uo pipefail
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
bash "${MISTILL_ROOT:?}/repo/scripts/dt005/pilot_reliability.sh"
