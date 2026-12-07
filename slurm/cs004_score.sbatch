#!/bin/bash
#SBATCH --job-name=cs004
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=1-3%1
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
#
# CS-004: rescore every trace storing per-position cosines and sharpness weights, all
# mentions, N_SELF_MM=200, per-concept anchor with a matched max-null.
#
# `gpu-short` is capped at 2 h and the per-position loop scales with the mention count, so
# this is the same sequential array chain TR-006 used: each task scores until STOP_AFTER,
# exits cleanly between examples, and the next task resumes (coarse.jsonl is the per-example
# done-marker, written last and atomically). Tasks that find nothing left exit in seconds
# before touching the model.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
echo "[$(date -Is)] CS-004 task ${SLURM_ARRAY_TASK_ID:-?} on $(hostname)"
# When chained behind the regression gate, the checker writes this marker on failure so a
# chain that was queued with afterok on the OTHER gate's checker cannot run past a failed one.
if [ -n "${ABORT_IF:-}" ] && [ -e "$ABORT_IF" ]; then
  echo "[gate] abort marker $ABORT_IF present -- refusing to run"; exit 1
fi

SRC_RUN="${SRC_RUN:-TR-006}"
SRC_DATA="${SRC_DATA:?set SRC_DATA}"
OUT="$DURABLE/artifacts/${SRC_RUN}-coarse-mention-perpos${OUT_SUFFIX:-}"

python scripts/coarse_score.py \
  --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN}" \
  --out "$OUT" \
  --limit "${LIMIT:-0}" --qpos-mode mention \
  --null-construction matched \
  --n-mentions "${N_MENTIONS:-0}" \
  --n-self-mm "${N_SELF_MM:-200}" \
  --seed-mode "${SEED_MODE:-example}" \
  --stop-after "${STOP_AFTER:-6300}"

want=$(wc -l < "$DURABLE/data/mimic4/${SRC_DATA}/manifest.jsonl")
have=$(ls "$OUT"/*/coarse.jsonl 2>/dev/null | wc -l)
echo "[$(date -Is)] task ${SLURM_ARRAY_TASK_ID:-?} done: scored $have/$want"
