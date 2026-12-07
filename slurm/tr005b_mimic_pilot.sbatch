#!/bin/bash
# TR-005b -- MIMIC teacher pilot, harness fixed. See scripts/pilot_teacher_mimic.py.
# Parameterised by MODEL_NAME so the 14B control and the 32B arm run the same code.
#
# Runs the full generate + attention pass per example and appends to progress.jsonl
# after each, so scripts/watch_run.sh can report status without touching the GPU.
# Resumable: completed examples are skipped, so a walltime kill costs one example.
#
# Submit:  sbatch slurm/tr005a_mimic_pilot.sbatch
#
#SBATCH --job-name=tr005b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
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

RUN_ID="${RUN_ID:-TR-005b}"
MODEL_NAME="${MODEL_NAME:-Qwen3-14B}"
DATA_DIR="${DATA_DIR:-data/mimic4/tr005b}"
OUT="$DURABLE/artifacts/$RUN_ID"
mkdir -p "$OUT" "$PROJ/slurmlogs"

{
  echo "run_id: $RUN_ID"
  echo "slurm_job_id: ${SLURM_JOB_ID}"
  echo "node: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "started: $(date -Is)"
  echo "code_commit: $(git -C "$PROJ/repo" rev-parse --short HEAD 2>/dev/null || echo unset)"
  echo "python: $(python -V 2>&1)"
  echo "torch: $(python -c 'import torch;print(torch.__version__)')"
  echo "model: $MODEL_NAME"
  echo "data: $DATA_DIR"
} > "$OUT/env.yaml"

cd "$PROJ/repo"
echo "[$(date -Is)] starting $RUN_ID on $(hostname)"

python scripts/pilot_teacher_mimic.py \
  --model "$DURABLE/models/$MODEL_NAME" \
  --data "$DURABLE/$DATA_DIR" \
  --out "$OUT" \
  --run-id "$RUN_ID" \
  --limit "${LIMIT:-0}" \
  --seed 0

echo "[$(date -Is)] done"
