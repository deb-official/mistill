#!/bin/bash
# Sink / positional / permutation-null diagnostic for gold_lift.
# Replays saved traces -- no generation -- so it is one forward pass per example.
#
#SBATCH --job-name=labelattn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
python scripts/diagnose_label_attention.py \
  --model "$DURABLE/models/Qwen3-14B" \
  --data "$DURABLE/data/mimic4/${DIAG_DATA:-tr005b}" \
  --run-dir "$DURABLE/artifacts/${DIAG_RUN:-TR-005b-14B}" \
  --out "$DURABLE/artifacts/DIAG-001" \
  --examples "${DIAG_EX:-}"
