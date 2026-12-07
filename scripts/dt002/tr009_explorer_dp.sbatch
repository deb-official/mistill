#!/bin/bash
#SBATCH --job-name=tr009dp
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:h200:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# TR-009 on Explorer's H200s as DATA-parallel single-GPU vLLM engines (PLAN/DT-002-QWQ.md Stage 1b): one engine per
# GPU (TP = 1; QwQ-32B's 65.5 GB + ≈ 54 GB of KV cache fit a 141 GB card), each on its own shard of the corpus, so no
# NCCL / shared-memory broadcast is involved -- the TP = 4 engine of tr009_explorer.sbatch hung after CUDA-graph capture
# ("No available shared memory broadcast block found in 60 seconds" for an hour, job 11010796, 2026-10-12) -- and every
# GPU stays busy for the idle-GPU bot. Shards: the rented box holds 0/4 of the corpus; GPU g here takes (1+g)/8 then,
# when done, (5+g)/8 for g < 3 (1/8 … 7/8 = the complement of 0/4 = {0/8, 4/8}); then the validation set split 4 ways.
# Every pass resumes by file. Generation only: pack / normalize / read run on AICR after the trees are merged.
#   source slurm/site-explorer.sh && sbatch scripts/dt002/tr009_explorer_dp.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"; source slurm/vllm_env.sh
MODEL="$DURABLE/models/${MODEL_NAME:-QwQ-32B.w}"; LOGD="$PROJ/slurmlogs"
t0=$(date +%s); budget="${STOP_AFTER:-82800}"
echo "[$(date -Is)] TR-009 DP on $(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} model=$MODEL commit $(git rev-parse --short HEAD)"
gen () {  # <gpu> <run_id> <src_data> [shard]
  local left=$(( budget - ($(date +%s) - t0) )); [ "$left" -gt 1200 ] || { echo "[$(date -Is)] budget spent before $2 ${4:-all} on gpu $1"; return 0; }
  CUDA_VISIBLE_DEVICES=$1 TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR.$1" VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT.$1" \
  python scripts/vllm_generate.py --model "$MODEL" --data "$DURABLE/data/mimic4/$3" --split all --out "$DURABLE/artifacts/$2" \
    --max-new-tokens 16384 --yarn-factor 4.0 --seed 0 --tensor-parallel 1 --chunk "${CHUNK:-24}" --stop-after "$left" ${4:+--shard "$4"}
}
lane () {  # <gpu>: this GPU's sequence of passes
  local g=$1
  gen "$g" TR-009 dtk "$((1 + g))/8"
  [ "$g" -lt 3 ] && gen "$g" TR-009 dtk "$((5 + g))/8"
  [ -n "${NO_VAL:-}" ] || gen "$g" TR-009v tr006k "$g/4"
  echo "[$(date -Is)] lane $g done"
}
gpus=(${CUDA_VISIBLE_DEVICES//,/ }); pids=()
for i in "${!gpus[@]}"; do lane "$i" > "$LOGD/tr009dp.${SLURM_JOB_ID}.gpu$i.log" 2>&1 & pids+=($!); sleep 20; done
for p in "${pids[@]}"; do wait "$p"; done
echo "[$(date -Is)] generations: TR-009 $(ls "$DURABLE/artifacts/TR-009/generations" 2>/dev/null | wc -l)/650, TR-009v $(ls "$DURABLE/artifacts/TR-009v/generations" 2>/dev/null | wc -l)/100; exit"
