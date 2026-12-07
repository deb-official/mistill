#!/bin/bash
#SBATCH --job-name=dtlasscore
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §0.3 LAS: score every finished test evaluation that has no las.json yet (idempotent;
# the note-only term is cached by the simulator). dt_eval.sbatch does this inline for new runs.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
for d in "$DURABLE"/artifacts/DT-000/eval/*/; do
  n=$(basename "$d"); case "$n" in _*|*traingen*) continue ;; esac
  [ -f "$d/metrics.json" ] && [ ! -f "$d/las.json" ] || continue
  echo "[$(date -Is)] LAS: $n"
  python scripts/las_simulator.py score --sim "$DURABLE/artifacts/DT-000/las_sim/final" --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" \
    --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" --generations "$d/generations" --out "$d/las.json"
done
echo "[$(date -Is)] done"
