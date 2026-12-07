#!/bin/bash
#SBATCH --job-name=dtopd
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=1-2%1
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §2 on-policy distillation: GPU 1 serves the student with vLLM (weight sync over NCCL),
# GPU 0 trains student + teacher with TRL. Runs in envs/opd (TRL + vLLM), not the pinned env.
# Explorer: override the header on the command line -- the gres MUST be typed, an untyped gpu:2 with
#   --mem=200G never schedules on multigpu (it matches only A100/H200 nodes and sits on "nodes DOWN/DRAINED"):
#   env RUN_NAME=... STUDENT=Qwen3-4B THINKING=1 YARN_FACTOR=2.0 EXTRA_ARGS="--per-device 2" \
#     sbatch -p multigpu --gres=gpu:h200:2 --mem=200G -c 16 slurm/dt_opd.sbatch
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$PROJ/repo/slurm/vllm_env.sh"
cd "$PROJ/repo"
YF="${YARN_FACTOR:-1.0}"
HFO=$(python -c "import json,sys; sys.path.insert(0,'src'); from mistill.rope import yarn_config; print(json.dumps(yarn_config('$DURABLE/models/$STUDENT', $YF), separators=(',', ':')))")
MML=$(python -c "import sys; sys.path.insert(0,'src'); from mistill.rope import max_len; print(max_len('$DURABLE/models/$STUDENT', $YF))")
OUT="$DURABLE/artifacts/DT-000/runs/${RUN_NAME:?}"; mkdir -p "$OUT"
[ -f "$OUT/done" ] && { echo "$RUN_NAME already done"; exit 0; }
PORT=$((20000 + SLURM_JOB_ID % 10000))
echo "[$(date -Is)] $RUN_NAME student=${STUDENT:?} on $(hostname), vLLM port $PORT, commit $(git rev-parse --short HEAD)"
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 vllm serve "$DURABLE/models/$STUDENT" --port $PORT --max-model-len "$MML" $( [ "$HFO" != "{}" ] && echo --hf-overrides "$HFO" ) \
  --weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs --max-logprobs -1 --gpu-memory-utilization 0.85 > "$OUT/vllm.log" 2>&1 &
VPID=$!
for i in $(seq 1 120); do curl -s "http://localhost:$PORT/health" > /dev/null && break; sleep 5; done
curl -s "http://localhost:$PORT/health" > /dev/null || { echo "vLLM server did not come up"; tail -20 "$OUT/vllm.log"; kill $VPID; exit 1; }
CUDA_VISIBLE_DEVICES=0 python scripts/train_opd.py --student "$DURABLE/models/$STUDENT" --teacher "$DURABLE/models/${TEACHER:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" --traces "$DURABLE/artifacts/${SRC_RUN:-TR-008}" --out "$OUT" --epochs "${EPOCHS:-2}" --lr "${LR:-1e-5}" --global-batch "${GLOBAL_BATCH:-8}" \
  --seed "${SEED:-0}" --vllm-server "http://localhost:$PORT" --yarn-factor "$YF" --max-model-len "$MML" \
  ${THINKING:+--thinking} ${ULD:+--uld} ${LIMIT:+--limit "$LIMIT"} $( ls "$OUT/trl"/checkpoint-* >/dev/null 2>&1 && echo --resume ) ${EXTRA_ARGS:-}
kill $VPID || true
echo "[$(date -Is)] exit"
