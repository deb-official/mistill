#!/bin/bash
#SBATCH --job-name=tr009x
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:h200:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# TR-009 on Explorer's H200s (PLAN/DT-002-QWQ.md Stage 1b): vLLM tensor-parallel over the allocation, 24-h wall, the
# model from models/QwQ-32B.w (Explorer's weights; models/QwQ-32B there is a dangling link to AICR scratch). Runs the
# corpus shards in SHARDS (default "1/4 2/4 3/4": the rented box holds 0/4), then an unsharded catch-all pass over
# whatever is still missing, then the validation set; every pass resumes by file. Generation only -- the pack /
# normalize / read steps run on AICR after the two trees are merged (the box's via the pull loop, this one via the
# AICR<->Explorer transfer), because Explorer has no models/QwQ-32B-dt002 built from the same name.
#   source slurm/site-explorer.sh && sbatch scripts/dt002/tr009_explorer.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"; source slurm/vllm_env.sh
MODEL="$DURABLE/models/${MODEL_NAME:-QwQ-32B.w}"; TP="${TP:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)}"
t0=$(date +%s); budget="${STOP_AFTER:-82800}"
echo "[$(date -Is)] TR-009 on $(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} tp=$TP model=$MODEL commit $(git rev-parse --short HEAD)"
gen () {  # <run_id> <src_data> [shard]
  left=$(( budget - ($(date +%s) - t0) )); [ "$left" -gt 1200 ] || { echo "[$(date -Is)] budget spent before $1 ${3:-all}"; return 0; }
  python scripts/vllm_generate.py --model "$MODEL" --data "$DURABLE/data/mimic4/$2" --split all --out "$DURABLE/artifacts/$1" \
    --max-new-tokens 16384 --yarn-factor 4.0 --seed 0 --tensor-parallel "$TP" --chunk "${CHUNK:-48}" --stop-after "$left" ${3:+--shard "$3"}
}
for s in ${SHARDS:-1/4 2/4 3/4}; do gen TR-009 dtk "$s"; done
[ -n "${NO_CATCHALL:-}" ] || gen TR-009 dtk
[ -n "${NO_VAL:-}" ] || gen TR-009v tr006k
echo "[$(date -Is)] generations: TR-009 $(ls "$DURABLE/artifacts/TR-009/generations" 2>/dev/null | wc -l)/650, TR-009v $(ls "$DURABLE/artifacts/TR-009v/generations" 2>/dev/null | wc -l)/100; exit"
