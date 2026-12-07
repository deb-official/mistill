#!/bin/bash
#SBATCH --job-name=dtfit
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §0.1 check 3: one training step per student at the shortlist length, fp32 master and
# bf16 params, on whatever card the partition gives (RTX Pro 6000 is the target).
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
OUT="$DURABLE/artifacts/DT-000"; mkdir -p "$OUT"
echo "[$(date -Is)] fit check on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
for M in ${MODELS:-Qwen3-4B SmolLM3-3B}; do
  for MODE in "" "--bf16-params"; do
    echo "===== $M ${MODE:-fp32-master} seq ${SEQ_LEN:-8192}"
    python scripts/student_fit_check.py --model "$DURABLE/models/$M" --seq-len "${SEQ_LEN:-8192}" --n-trace "${N_TRACE:-3072}" $MODE 2>&1 | tail -6
  done
done | tee "$OUT/FIT_CHECK.log"
echo "[$(date -Is)] done"
