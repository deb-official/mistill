#!/bin/bash
#SBATCH --job-name=dttrain
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A_%a.err
#SBATCH --array=1-2%1
#SBATCH --open-mode=append
# DT-000 §2: one training run (ARM x STUDENT x SEED), resumable from its checkpoint; the
# array chain resumes after a walltime kill. Everything the run needs is dumped into
# artifacts/DT-000/runs/<RUN_NAME>/config.json at start.
set -euo pipefail
exec bash "${MISTILL_ROOT:-/scratch/$USER/mistill}/repo/slurm/dt_train_body.sh"     # sbatch spools the script; resolve the body via the repo
