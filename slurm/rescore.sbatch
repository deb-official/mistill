#!/bin/bash
# Re-score a completed run's attention on the description channel by replaying its
# saved traces. No generation: one forward pass per example.
#
#SBATCH --job-name=rescore
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
python scripts/rescore_attention.py \
  --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:?set SRC_DATA}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:?set SRC_RUN}" \
  --out "$DURABLE/artifacts/${SRC_RUN}-rescored" \
  --limit "${LIMIT:-0}"
