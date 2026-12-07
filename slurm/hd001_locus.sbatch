#!/bin/bash
#SBATCH --job-name=hd001pl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# HD-001 prose locus: forcing-suffix probe grid per chapter mention, window attribution and
# exact bins at the locus. One KV cache, cropped and regrown (no snapshot): ~62 GiB peak.
# Resumable per note (locus.done); SHARD=i/n. On AICR override the partition on the CLI:
#   sbatch -p rtx-devel --gres=gpu:1 -t 04:00:00 --export=ALL,MISTILL_DURABLE=...,MISTILL_ROOT=...,SHARD=i/4 slurm/hd001_locus.sbatch
# BAKEOFF_ONLY=1 runs the suffix bake-off alone (bakeoff.done marker); SUFFIX=A|B|C|D picks the primary.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
# MODEL_NAME may be a bare name under $DURABLE/models or an absolute path to a trained
# checkpoint's final/ -- the same contract as hd001_attribute.sbatch and dt_eval_body.sh,
# and backward-compatible, so a queued job that passes a bare name keeps working.
MP="${MODEL_NAME:-Qwen3-14B}"; [[ "$MP" = /* ]] || MP="$DURABLE/models/$MP"
echo "[$(date -Is)] HD-001 prose locus shard=${SHARD:-all} suffix=${SUFFIX:-A} bakeoff_only=${BAKEOFF_ONLY:-0} model=$MP on $(hostname)"
python scripts/prose_locus.py \
  --model "$MP" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-tr006}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:-TR-006}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-HD-001}" \
  --suffix "${SUFFIX:-A}" \
  --yarn-factor "${YARN_FACTOR:-4.0}" --event-mode "${EVENT_MODE:-char}" --stop-after "${STOP_AFTER:-12600}" --limit "${LIMIT:-0}" \
  ${SHARD:+--shard "$SHARD"} ${BAKEOFF_ONLY:+--bakeoff-only} ${EXTRA_ARGS:-}
echo "[$(date -Is)] done: $(ls "$DURABLE/artifacts/${OUT_NAME:-HD-001}"/*/locus.done 2>/dev/null | wc -l) notes"
