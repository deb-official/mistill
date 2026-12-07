#!/bin/bash
#SBATCH --job-name=mistill_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# NOTE: no --chdir. Slurm expands %u in --output/--error but NOT in
# --chdir, which silently falls back to /tmp. The script cds explicitly.
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err

set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE, e.g. /projects/<group>/mistill}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"          # transient: slurm logs, temp
MODELS="$DURABLE/models"
OUT_ROOT="$DURABLE/artifacts"
# venv lives on durable storage too: /scratch is purged monthly and rebuilding costs
# ~25 min of login-node time that the process reaper likes to interrupt.
source "$DURABLE/envs/mistill/bin/activate"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp/$SLURM_JOB_ID && mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

OUT="$OUT_ROOT/SMOKE-001"
mkdir -p "$OUT" "$PROJ/slurmlogs"
{
  echo "node: $(hostname)"; echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "started: $(date -Is)"; echo "code_commit: ${MISTILL_COMMIT:-unset}"
  echo "slurm_job_id: $SLURM_JOB_ID"
} > "$OUT/env.yaml"

cd "$PROJ/repo"
python scripts/smoke_test_teacher.py \
  --model "$MODELS/Qwen3-14B" \
  --out "$OUT" \
  --long-ctx 60000
