#!/bin/bash
#SBATCH --job-name=hd001
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
#
# HD-001: decision-margin attribution over every first mention, with per-example exact
# patching bins. One task on `gpu` (CS-004's lesson: same backfill as gpu-short, no
# pause/resume gap under 8 h). Resumable per note: `attr.npz` is the done-marker.
#   MODE=audit     Step 0 -- P1 margins/entropy only, LIMIT notes, no grads
#   MODE=selftest  hook transparency + attribution-vs-exact on LIMIT notes
#   MODE=full      the run
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
# MODEL_NAME may be a bare name under $DURABLE/models (HD-001/HD-002, base students) or an
# absolute path to a trained checkpoint's final/ (M4 on the distilled arms). Same contract as
# dt_eval_body.sh, and backward-compatible so queued jobs keep working.
MP="${MODEL_NAME:-Qwen3-14B}"; [[ "$MP" = /* ]] || MP="$DURABLE/models/$MP"
echo "[$(date -Is)] HD-001 mode=${MODE:-full} model=$MP on $(hostname)"
python scripts/attribute_heads.py \
  --model "$MP" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:?set SRC_DATA}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:-TR-006}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-HD-001}${OUT_SUFFIX:-}" \
  --mode "${MODE:-full}" --limit "${LIMIT:-0}" --yarn-factor "${YARN_FACTOR:-4.0}" --event-mode "${EVENT_MODE:-char}" --stop-after "${STOP_AFTER:-0}" \
  --ig-steps "${IG_STEPS:-0}" --ig-kinds "${IG_KINDS:-P1,P2,P2C,NULL}" \
  ${SHARD:+--shard "$SHARD"} ${SPLIT:+--split "$SPLIT"} \
  ${EXTRA_ARGS:-}
echo "[$(date -Is)] done: $(ls "$DURABLE/artifacts/${OUT_NAME:-HD-001}${OUT_SUFFIX:-}"/*/attr.npz 2>/dev/null | wc -l) notes attributed"
