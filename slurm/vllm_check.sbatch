#!/bin/bash
#SBATCH --job-name=vllmchk
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.out
# DT-000 eval backend check: does vLLM (envs/opd) run a student on the shortlist prompts and at
# what speed. FlashInfer JIT-compiles its kernels at first use, so nvcc must be on PATH.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$PROJ/repo/slurm/vllm_env.sh"
cd "$PROJ/repo"
python scripts/vllm_check.py "$DURABLE/models/${MODEL:-Qwen3-4B}" "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" "${N:-8}" "${YARN_FACTOR:-2.0}"
