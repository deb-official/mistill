#!/bin/bash
#SBATCH --job-name=hd001pls
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# HD-001 prose locus pass B: global prose-time set necessity at the locus + read side at the
# locus. No gradients: one cache + Q/K capture, ~50 GiB (RTX or B200). Resumable per note
# (locus_sets.done); SHARD=i/n. Needs head_sets_locus.json from the pass-A readout.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
echo "[$(date -Is)] HD-001 prose locus pass B shard=${SHARD:-all} on $(hostname)"
python scripts/locus_sets.py \
  --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-tr006}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:-TR-006}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-HD-001}" \
  --yarn-factor "${YARN_FACTOR:-4.0}" --event-mode "${EVENT_MODE:-char}" --stop-after "${STOP_AFTER:-12600}" --limit "${LIMIT:-0}" \
  ${SHARD:+--shard "$SHARD"} ${EXTRA_ARGS:-}
echo "[$(date -Is)] done: $(ls "$DURABLE/artifacts/${OUT_NAME:-HD-001}"/*/locus_sets.done 2>/dev/null | wc -l) notes"
