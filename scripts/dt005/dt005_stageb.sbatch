#!/bin/bash
#SBATCH --job-name=dt005b
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 screen, Stage B (trace + event feasibility) for ONE rendered batch of ONE task on one GPU: the Qwen3-14B teacher's traces and
# the untrained Qwen3-4B student's outputs on the same prompts (vLLM, thinking, the teacher's decoding, seed = index), packed through
# the task adapter, then the event coverage table. Development only. Every step skips on content. The record of the frozen settings:
# stamp `review simulation/next_task_screen_record_2026-10-27.md` §1.
#   TASK=eurlex TAG=b0 DATA=$D/data/eurlex57k/screen/b0 sbatch -p rtx-batch --export=ALL scripts/dt005/dt005_stageb.sbatch
# Works on a rented box too: set MISTILL_DURABLE / MISTILL_ROOT to the box's paths (no Slurm needed; run with bash).
# ROLES="TR" runs the teacher only (the fresh A1 audit of the r1 extractors, record §6.5); EVENTS_TASK overrides the coverage table's task.
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.${SLURM_JOB_ID:-box}" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.${SLURM_JOB_ID:-box}"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; CAP="${CAP:-16384}"
TASK="${TASK:?}"; TAG="${TAG:?}"; DATA="${DATA:?}"; OUT="$A/DT-005/$TASK"; mkdir -p "$OUT"
TEACHER="$D/models/Qwen3-14B"; STUDENT="$D/models/Qwen3-4B"; VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
N=$(wc -l < "$DATA/manifest.jsonl")
tlog () { echo "{\"task\": \"$TASK\", \"tag\": \"$TAG\", \"step\": \"$1\", \"wall_s\": $2, \"n\": $N, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] dt005 stage B $TASK/$TAG on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null) N=$N"
for WHO in ${ROLES:-TR ST}; do
  M=$([ "$WHO" = TR ] && echo "$TEACHER" || echo "$STUDENT"); R="$OUT/$WHO-$TAG"
  if [ "$(ls "$R/generations/"*.txt 2>/dev/null | wc -l)" -lt "$N" ]; then
    t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$M" --data "$DATA" --split dev --out "$R" --thinking --max-new-tokens "$CAP" --yarn-factor "${YARN:-1.0}" --chunk 50
    echo "vllm $WHO rc=$?"; tlog "vllm_$WHO" $(( $(date +%s) - t ))
  fi
  python scripts/dt005/pack_screen.py --task "$TASK" --data "$DATA" --run "$R" --model "$M" --max-new-tokens "$CAP" > "$R/PACK.log" 2>&1; echo "pack $WHO rc=$?"; tail -30 "$R/PACK.log"
done
t=$(date +%s); python scripts/dt005/screen_events.py --task "${EVENTS_TASK:-$TASK}" --data "$DATA" --run "$OUT/TR-$TAG" --model "$TEACHER" --out "$OUT/EVENTS_$TAG${EVENTS_TASK:+_$EVENTS_TASK}.json"; echo "events rc=$?"; tlog events $(( $(date +%s) - t ))
echo "[$(date -Is)] DT005_STAGEB_DONE $TASK $TAG"
