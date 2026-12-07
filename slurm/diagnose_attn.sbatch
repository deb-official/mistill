#!/bin/bash
#SBATCH --job-name=mistill_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G
#SBATCH --time=00:30:00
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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT_ROOT/SMOKE-001"
cd "$PROJ/repo"
python scripts/diagnose_attn.py --model "$MODELS/Qwen3-14B" \
  --out "$OUT_ROOT/SMOKE-001/attn_diagnosis.json"
