#!/bin/bash
# box_ef_gen.sh -- ON a Lambda 1x H100 (80 GB) box: the BEHAVIOURAL half of the DT-003 A1 pilot for the three core arms
# in sequence (teacher, Qwen3-4B__mech__s0, Qwen3-4B__vanilla_bf16__s0): ef_generate.py under vLLM (envs/opd via
# slurm/vllm_env.sh), N samples per prompt over the four conditions, exactly as ef_arm.sbatch STAGE=gen on a cluster, with the
# context length capped at 49,152 tokens (prompts <= 31k + 16k new) so the 14B teacher leaves KV room on 80 GB. Markers in
# ~/mistill/logs: ef_gen_<arm>.done, ef_gen.done / ef_gen.failed. Idempotent (ef_generate.py skips finished generations).
#   TAG=pilot_dev30_au2 PREFIX=ef_pilot30a2 N=4 bash scripts/rebuttal/plan3/box_ef_gen.sh
set -uo pipefail
R=$HOME/mistill; LOGS=$R/logs; mkdir -p "$LOGS"; TAG="${TAG:-pilot_dev30_au2}"; PREFIX="${PREFIX:-ef_pilot30a2}"; N="${N:-4}"
ARMS="${ARMS:-teacher Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0}"
export MISTILL_DURABLE=$R MISTILL_ROOT=$R USER=${USER:-ubuntu} TMPDIR=/tmp
cd "$R/repo"; rm -f "$LOGS/ef_gen.failed"
A="$R/artifacts/REBUTTAL/A1/$TAG"
echo "[$(date -Is)] box ef_gen tag $TAG prefix $PREFIX n $N arms [$ARMS] on $(hostname); $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
for ARM in $ARMS; do
  case "$ARM" in
    teacher) MODEL="$R/models/Qwen3-14B"; YF=4.0 ;;
    base-Qwen3-*) MODEL="$R/models/${ARM#base-}"; YF="${YF:-2.0}"   # DT-006 step 3 Stage 0: an untrained base model by size
      if [ ! -s "$MODEL/config.json" ]; then   # not staged from the cluster: download the public snapshot here and record it
        echo "[$(date -Is)] downloading Qwen/${ARM#base-} to $MODEL"; mkdir -p "$MODEL"
        ( source slurm/vllm_env.sh; HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download; p=snapshot_download('Qwen/${ARM#base-}', local_dir='$MODEL'); print(p)" ) > "$LOGS/dl_${ARM#base-}.log" 2>&1 \
          || { echo "DL_FAILED $ARM $(date -Is)" > "$LOGS/ef_gen.failed"; exit 2; }
        ( cd "$MODEL" && sha256sum config.json model*.safetensors > SNAPSHOT.sha256 ) ; fi ;;
    *)       MODEL="$R/artifacts/DT-001/runs/$ARM/final"; YF=2.0 ;;
  esac
  [ -d "$MODEL" ] || { [ -d "$R/artifacts/DT-000/runs/$ARM/final" ] && MODEL="$R/artifacts/DT-000/runs/$ARM/final"; }   # fp32 CoT-KD refs live in DT-000
  [ -d "$MODEL" ] || { echo "FATAL: no model dir $MODEL"; echo "NO_MODEL $ARM $(date -Is)" > "$LOGS/ef_gen.failed"; exit 2; }
  if [ -f "$LOGS/ef_gen_$ARM.done" ]; then echo "[$(date -Is)] $ARM already done"; continue; fi
  echo "[$(date -Is)] ef_gen arm=$ARM model=$MODEL yarn=$YF"
  ( source slurm/vllm_env.sh
    python scripts/rebuttal/ef_generate.py --model "$MODEL" --yarn-factor "$YF" --data-root "$R/data/mimic4" --set-prefix "$PREFIX" \
      --n-samples "$N" --out "$A/gen/$ARM" --max-new-tokens "${MAX_NEW:-16384}" --max-model-len "${MAX_MODEL_LEN:-49152}" \
      --gpu-mem "${GPU_MEM:-0.90}" --chunk "${CHUNK:-32}" ) > "$LOGS/ef_gen_$ARM.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$A/gen/$ARM/timing.json" ]; then touch "$LOGS/ef_gen_$ARM.done"; echo "[$(date -Is)] $ARM done (rc 0, timing.json present)"
  else echo "GEN_FAILED $ARM rc=$rc $(date -Is)" > "$LOGS/ef_gen.failed"; echo "[$(date -Is)] BOX_FAILED $ARM rc=$rc"; exit 1; fi
done
touch "$LOGS/ef_gen.done"; echo "[$(date -Is)] BOX_DONE ef_gen $TAG"
