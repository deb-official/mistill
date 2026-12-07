#!/bin/bash
#SBATCH --job-name=hd001ki
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
#
# HD-001 pass 2: global-set necessity + knock-in sufficiency at P1/P2/P2C events, and exact
# P2C refinement. Two KV caches resident (own + donor note): ~64 GB on an H200.
# One task per shard: sbatch --export=ALL,MISTILL_DURABLE=...,SHARD=i/8 slurm/hd001_knockin.sbatch
# Resumable per note (pass2.done); STOP_AFTER leaves room for the note in flight.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
# MODEL_NAME may be a bare name under $DURABLE/models (HD-001/HD-002, base students) or an
# absolute path to a trained checkpoint's final/ (M4 on the distilled arms). Same contract as
# dt_eval_body.sh, and backward-compatible so queued jobs keep working.
MP="${MODEL_NAME:-Qwen3-14B}"; [[ "$MP" = /* ]] || MP="$DURABLE/models/$MP"
echo "[$(date -Is)] HD-001 pass 2 shard=${SHARD:-all} model=$MP on $(hostname)"
python scripts/knockin_bins.py \
  --model "$MP" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-tr006}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:-TR-006}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-HD-001}" \
  --yarn-factor "${YARN_FACTOR:-4.0}" --event-mode "${EVENT_MODE:-char}" --stop-after "${STOP_AFTER:-19800}" --limit "${LIMIT:-0}" \
  ${SHARD:+--shard "$SHARD"} ${SPLIT:+--split "$SPLIT"} \
  ${EXTRA_ARGS:-}
echo "[$(date -Is)] done: $(ls "$DURABLE/artifacts/${OUT_NAME:-HD-001}"/*/pass2.done 2>/dev/null | wc -l) notes"
