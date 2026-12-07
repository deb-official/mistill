#!/bin/bash
#SBATCH --job-name=hd001rs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# HD-001 read side: attention rows of the panel heads at every decision event. One prefill
# with Q/K capture per note; no cache. Resumable per note (read.done); SHARD=i/n.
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
echo "[$(date -Is)] HD-001 read side shard=${SHARD:-all} model=$MP on $(hostname)"
python scripts/read_side.py \
  --model "$MP" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-tr006}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:-TR-006}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-HD-001}" \
  --yarn-factor "${YARN_FACTOR:-4.0}" --event-mode "${EVENT_MODE:-char}" --stop-after "${STOP_AFTER:-12600}" --limit "${LIMIT:-0}" \
  ${SHARD:+--shard "$SHARD"} ${EXTRA_ARGS:-}
echo "[$(date -Is)] done: $(ls "$DURABLE/artifacts/${OUT_NAME:-HD-001}"/*/read.done 2>/dev/null | wc -l) notes"
