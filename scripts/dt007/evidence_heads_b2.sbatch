#!/bin/bash
#SBATCH --job-name=dt007B2
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-007 Stage B2 (PLAN/DT-007-EXPLAIN.md §4b, pre-registered 2026-11-01 12:55 EST): the locked Stage B instrument
# scripts/dt007/evidence_heads.py, UNCHANGED, on the official test split. A copy of evidence_heads.sbatch with only the B2 differences:
# --split test, the teacher's own test250 generations as the teacher-forced traces, the no-window student's own sets from the B2 ranking,
# the output root $A/DT-007/B2 and the lock $A/DT-007/B2/LOCK.json (checked before EVERY arm). PERHEAD=1 runs the per-head pass
# (scripts/dt007/evidence_heads_perhead.py -> $A/DT-007/B2ph) instead. A smoke sets OUT_ROOT=$A/DT-007/B2_smoke LIMIT=<n> (never read).
#   ARMS="Qwen3-4B__mech__s0 teacher" sbatch -p rtx-batch,rtx-devel --export=ALL scripts/dt007/evidence_heads_b2.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; S="$D/data/codiesp/screen"; B=test250; TRT="$A/DT-006/codiesp/transfer/teacher/GEN-test250"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
ARMS="${ARMS:?space-separated run names}"; PERHEAD="${PERHEAD:-0}"; LIMIT="${LIMIT:-0}"; LOCK="$A/DT-007/B2/LOCK.json"
if [ "$PERHEAD" = 1 ]; then PY=scripts/dt007/evidence_heads_perhead.py; REAL="$A/DT-007/B2ph"; else PY=scripts/dt007/evidence_heads.py; REAL="$A/DT-007/B2"; fi
OUT_ROOT="${OUT_ROOT:-$REAL}"
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; teacher) echo "$D/models/Qwen3-14B" ;; *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
cfg_of () { c="$A/DT-001/runs/$1/config.json"; [ -s "$c" ] || c="$A/DT-000/runs/$1/config.json"; [ -s "$c" ] && echo "$c"; }
own_of () { o="$A/DT-006/codiesp/transfer/$1/HD-rank-b0/head_sets_contrast_trace.json"; [ -s "$o" ] || o="$A/DT-007/B2/own_rank/$1/HD-rank-b0/head_sets_contrast_trace.json"; echo "$o"; }
echo "[$(date -Is)] DT-007 Stage B2 ($PY) arms=$ARMS out=$OUT_ROOT limit=$LIMIT on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M (not run)"; continue; }
  if [ "$ARM" = teacher ]; then
    PA=(--teacher-config "$A/DT-001/targets_mech_dtk/mech_config.json")
  else
    PA=(--sup-sets "$A/HD-S-Qwen3-4B/head_sets_contrast.json" --own-sets "$(own_of "$ARM")")
    C=$(cfg_of "$ARM"); [ -n "$C" ] && PA+=(--run-config "$C")
  fi
  if [ "$OUT_ROOT" = "$REAL" ]; then
    python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH before $ARM: not running"; exit 3; }
  fi
  [ -e "$OUT_ROOT/$ARM/$B/DONE" ] && { echo "[$(date -Is)] $ARM $B: DONE already"; continue; }
  t=$(date +%s)
  PYTHONPATH="$HFPP" python $PY --arm "$ARM" --model "$M" --data "$S/$B" --run-dir "$TRT" --raw "$D/data/codiesp/raw" --split test \
    --yarn-factor 2.0 --limit "$LIMIT" --out "$OUT_ROOT/$ARM/$B" "${PA[@]}"; r=$?
  n=$(ls "$OUT_ROOT/$ARM/$B/" 2>/dev/null | grep -cE '^ce.*\.(json|npz)$'); d=$([ -e "$OUT_ROOT/$ARM/$B/DONE" ] && echo yes || echo no)
  echo "[$(date -Is)] $ARM $B rc=$r $(( $(date +%s) - t ))s inputs=$n done=$d"
  [ "$LIMIT" = 0 ] && [ "$d" = no ] && echo "[$(date -Is)] INCOMPLETE $ARM $B (no DONE marker)"
done
echo "[$(date -Is)] DT007_B2_DONE arms=$ARMS perhead=$PERHEAD"
