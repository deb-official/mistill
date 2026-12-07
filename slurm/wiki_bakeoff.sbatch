#!/bin/bash
# Pilot B -- Wikipedia retriever bake-off. See scripts/wiki_retriever_bakeoff.py.
#
# No teacher, no generation: three encoders x two label representations over 312,330
# labels and 2,000 held-out queries. Gates whether the Wiki arm is viable at all.
#
# Submit:  sbatch slurm/wiki_bakeoff.sbatch
#
#SBATCH --job-name=wikibake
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

DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE, e.g. /projects/<group>/mistill}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT

RUN_ID="${RUN_ID:-RT-001}"
OUT="$DURABLE/artifacts/$RUN_ID"
mkdir -p "$OUT" "$PROJ/slurmlogs"

{
  echo "run_id: $RUN_ID"
  echo "slurm_job_id: ${SLURM_JOB_ID}"
  echo "node: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "started: $(date -Is)"
  echo "code_commit: $(git -C "$PROJ/repo" rev-parse --short HEAD 2>/dev/null || echo unset)"
} > "$OUT/env.yaml"

cd "$PROJ/repo"
echo "[$(date -Is)] starting $RUN_ID on $(hostname)"

python scripts/wiki_retriever_bakeoff.py \
  --data "$DURABLE/data/wikiseealso/pilotB" \
  --out "$OUT" \
  --run-id "$RUN_ID" \
  --models-root "$DURABLE/models/encoders"

echo "[$(date -Is)] done"
