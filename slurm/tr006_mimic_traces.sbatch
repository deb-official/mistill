#!/bin/bash
# TR-006 -- 100 MIMIC traces, generated with the TR-005c machinery unchanged.
#
# Checkpointing follows the RC docs' recommended pattern for jobs that outlive a
# partition limit (the cluster's checkpointing guide):
# a sequential job array, `--array=1-N%1`, where each task resumes from what the
# previous one left on disk. The checkpoint here is per-example -- the runner skips any
# example that already has a record.json -- so a walltime kill costs at most the one
# example in flight, and `--stop-after` keeps us from starting an example we cannot
# finish. Tasks that find nothing to do return before loading the model, so a finished
# set does not sit on a GPU (RC cluster-usage guidance: use the GPU or release it).
#
# Budget: TR-005c averaged 245 s/example (median 145 s, max 1,381 s). 70 new examples
# is ~4.8 h, so task 1 should finish alone; tasks 2-3 are insurance and exit in seconds.
#
# Submit:  RUN_ID=TR-006 DATA_DIR=data/mimic4/tr006 sbatch slurm/tr006_mimic_traces.sbatch
#
#SBATCH --job-name=tr006
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=1-3%1
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A_%a.err

set -euo pipefail

DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE, e.g. /projects/<group>/mistill}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT

RUN_ID="${RUN_ID:-TR-006}"
MODEL_NAME="${MODEL_NAME:-Qwen3-14B}"
DATA_DIR="${DATA_DIR:-data/mimic4/tr006}"
OUT="$DURABLE/artifacts/$RUN_ID"
# 8h wall minus ~25 min: one worst-case example (23 min) plus model load.
STOP_AFTER="${STOP_AFTER:-27000}"
mkdir -p "$OUT" "$PROJ/slurmlogs"

{
  echo "run_id: $RUN_ID"
  echo "slurm_job_id: ${SLURM_JOB_ID}"
  echo "array_task: ${SLURM_ARRAY_TASK_ID:-none}"
  echo "node: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "started: $(date -Is)"
  echo "code_commit: $(git -C "$PROJ/repo" rev-parse --short HEAD 2>/dev/null || echo unset)"
  echo "python: $(python -V 2>&1)"
  echo "torch: $(python -c 'import torch;print(torch.__version__)')"
  echo "model: $MODEL_NAME"
  echo "data: $DATA_DIR"
  echo "stop_after_s: $STOP_AFTER"
} > "$OUT/env.task${SLURM_ARRAY_TASK_ID:-0}.yaml"

cd "$PROJ/repo"
echo "[$(date -Is)] $RUN_ID task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname)"

python scripts/pilot_teacher_mimic.py \
  --model "$DURABLE/models/$MODEL_NAME" \
  --data "$DURABLE/$DATA_DIR" \
  --out "$OUT" \
  --run-id "$RUN_ID" \
  --stop-after "$STOP_AFTER" \
  --limit "${LIMIT:-0}" \
  --yarn-factor "${YARN_FACTOR:-4.0}" \
  ${SHARD:+--shard "$SHARD"} \
  --seed 0

echo "[$(date -Is)] task ${SLURM_ARRAY_TASK_ID:-0} exit"
