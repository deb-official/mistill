#!/bin/bash
#SBATCH --job-name=coarse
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
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"

# Optional completeness gate, for when this job is chained to a generation run with
# --dependency=afterany. `afterok` is the obvious choice but it is wrong for an array:
# if task 1 hits the walltime and tasks 2-3 finish the work, the array as a whole is not
# "ok" and the scoring job would never fire even though the traces are all there.
# afterany always fires; this gate is what stops it scoring a half-finished run and
# filing the result under a run id that implies completeness.
if [ -n "${REQUIRE_COMPLETE:-}" ]; then
  RD="$DURABLE/artifacts/${SRC_RUN}"
  want=$(wc -l < "$DURABLE/data/mimic4/${SRC_DATA}/manifest.jsonl")
  have=$(ls "$RD"/examples/*/trace.txt 2>/dev/null | wc -l)
  state=$(python -c "import json;print(json.load(open('$RD/status.json'))['state'])" 2>/dev/null || echo missing)
  echo "[gate] $SRC_RUN state=$state traces=$have/$want"
  if [ "$state" != "complete" ] || [ "$have" -ne "$want" ]; then
    echo "[gate] generation incomplete -- refusing to score. Resubmit once it finishes."
    exit 1
  fi
fi
python scripts/coarse_score.py \
  --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:?set SRC_DATA}" \
  --run-dir "$DURABLE/artifacts/${SRC_RUN:?set SRC_RUN}" \
  --out "$DURABLE/artifacts/${SRC_RUN}-coarse-${QPOS_MODE:-mention}${OUT_SUFFIX:-}" \
  --limit "${LIMIT:-0}" --qpos-mode "${QPOS_MODE:-mention}" \
  --null-construction "${NULL_CONSTRUCTION:-matched}"
