#!/bin/bash
#SBATCH --job-name=dt018b-cell
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/dt018/logs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/dt018/logs/%x.%A_%a.err
set -euo pipefail
R=${DT018_ROOT:-/scratch/$USER/dt018}
export MISTILL_ROOT="$R" MISTILL_DURABLE="$R/tree"
cd "$R/repo"
: "${DT018_LOCK:?set DT018_LOCK to the verified Stage B launch lock}"
INDEX=${SLURM_ARRAY_TASK_ID:-${CELL_INDEX:?set CELL_INDEX for a non-array smoke}}
"$R/tree/envs/mistill/bin/python" scripts/dt018/stage_b_cell.py \
  --tree "$R/tree" --index "$INDEX" --lock "$DT018_LOCK" ${LIMIT:+--limit "$LIMIT"}
