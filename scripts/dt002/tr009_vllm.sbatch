#!/bin/bash
#SBATCH --job-name=tr009
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --array=1-6%1
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A_%a.err
# DT-002 Stage 1b (PLAN/DT-002-QWQ.md D9): the second teacher's traces through vLLM, tensor-parallel over the
# allocation's GPUs, resume-safe per example (a chunk's generations land when it finishes; --stop-after keeps a shard
# from starting a chunk it cannot finish under the 4-h cap; the array chain resumes). After generation the task packs,
# normalizes (D8) and reads the run (tr009_pack / tr009_normalize / tr009_read) in the analysis env; a task that finds
# nothing to generate does only that and exits without loading the model.
#   RUN_ID=TR-009  SRC_DATA=dtk    LIMIT=24 sbatch --array=1-1 scripts/dt002/tr009_vllm.sbatch     # the smoke (first 24 corpus notes)
#   RUN_ID=TR-009  SRC_DATA=dtk    sbatch scripts/dt002/tr009_vllm.sbatch                           # the corpus (650)
#   RUN_ID=TR-009v SRC_DATA=tr006k REF=TR-007 sbatch scripts/dt002/tr009_vllm.sbatch                # validation (100)
# GATE_FIRST=50 (default) makes the readout print the D3 verdict; LIMIT=50 for the gate pass itself.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"
RUN_ID="${RUN_ID:-TR-009}"; SRC_DATA="${SRC_DATA:-dtk}"; MODEL_NAME="${MODEL_NAME:-QwQ-32B}"; OUT="$DURABLE/artifacts/$RUN_ID"
REF="${REF:-TR-008}"; TP="${TP:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)}"
echo "[$(date -Is)] $RUN_ID task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} tp=$TP commit $(git rev-parse --short HEAD)"
( source slurm/vllm_env.sh
  python scripts/vllm_generate.py --model "$DURABLE/models/$MODEL_NAME" --data "$DURABLE/data/mimic4/$SRC_DATA" --split "${SPLIT:-all}" \
    --out "$OUT" --max-new-tokens "${MAX_NEW:-16384}" --yarn-factor "${YARN_FACTOR:-4.0}" --seed "${SEED:-0}" \
    --tensor-parallel "$TP" --chunk "${CHUNK:-16}" --stop-after "${STOP_AFTER:-12000}" ${LIMIT:+--limit "$LIMIT"} ${MAX_MODEL_LEN:+--max-model-len "$MAX_MODEL_LEN"} ${SHARD:+--shard "$SHARD"} )
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
python scripts/dt002/tr009_pack.py --data "$DURABLE/data/mimic4/$SRC_DATA" --run "$OUT" --model "$DURABLE/models/$MODEL_NAME" --run-id "$RUN_ID" --max-new-tokens "${MAX_NEW:-16384}"
python scripts/dt002/tr009_normalize.py --run "$OUT" --tokenizer "$DURABLE/models/$MODEL_NAME"
python scripts/dt002/tr009_read.py --run "$OUT" --data "$DURABLE/data/mimic4/$SRC_DATA" --reference "$DURABLE/artifacts/$REF" \
  --model "$DURABLE/models/${MODEL_NAME}-dt002" --events-limit "${EVENTS_LIMIT:-24}" --gate-first "${GATE_FIRST:-50}" || echo "[$(date -Is)] readout rc=$? (3 = D3 ESCALATE)"
echo "[$(date -Is)] task ${SLURM_ARRAY_TASK_ID:-0} exit"
