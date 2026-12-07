#!/bin/bash
#SBATCH --job-name=dtlas
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §0.3 fidelity tier: train the one LAS simulator (Qwen3-1.7B, no thinking) on the
# teacher's training traces. Output: artifacts/DT-000/las_sim/final, shared by every arm.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
echo "[$(date -Is)] LAS simulator on $(hostname) commit $(git rev-parse --short HEAD)"
python scripts/las_simulator.py train --model "$DURABLE/models/${SIM_MODEL:-Qwen3-1.7B}" --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" \
  --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" --out "$DURABLE/artifacts/DT-000/las_sim" --epochs "${EPOCHS:-2}" --seed 0 ${EXTRA_ARGS:-}
echo "[$(date -Is)] exit"
