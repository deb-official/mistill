#!/bin/bash
#SBATCH --job-name=dt007B
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-007 Stage B (PLAN/DT-007-EXPLAIN.md §4, pre-registered 2026-11-01 before any output): for each ARM in $ARMS (a DT-001 / DT-000 run
# name, base-Qwen3-4B or teacher) and each batch in $BATCHES (default "conf b1"), scripts/dt007/evidence_heads.py teacher-forced on the
# teacher's traces $A/DT-005/codiesp/TR-<batch> -> $OUT_ROOT/<arm>/<batch>/ (per input <ex>.json, META.json, DONE). The real run
# (OUT_ROOT = $A/DT-007/B) checks $A/DT-007/B/LOCK.json before EVERY arm x batch and refuses on a mismatch; a smoke sets
# OUT_ROOT=$A/DT-007/B_smoke LIMIT=<n> (its tree is never read). Every step skips on content (the script resumes per input).
#   ARMS="Qwen3-4B__mech__s0 teacher" sbatch -p rtx-batch --export=ALL scripts/dt007/evidence_heads.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; S="$D/data/codiesp/screen"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
ARMS="${ARMS:?space-separated run names}"; BATCHES="${BATCHES:-conf b1}"; OUT_ROOT="${OUT_ROOT:-$A/DT-007/B}"; LIMIT="${LIMIT:-0}"; LOCK="$A/DT-007/B/LOCK.json"
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; teacher) echo "$D/models/Qwen3-14B" ;; *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
cfg_of () { c="$A/DT-001/runs/$1/config.json"; [ -s "$c" ] || c="$A/DT-000/runs/$1/config.json"; [ -s "$c" ] && echo "$c"; }
echo "[$(date -Is)] DT-007 Stage B arms=$ARMS batches=$BATCHES out=$OUT_ROOT limit=$LIMIT on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M (not run)"; continue; }
  if [ "$ARM" = teacher ]; then
    PA=(--teacher-config "$A/DT-001/targets_mech_dtk/mech_config.json")
  else
    PA=(--sup-sets "$A/HD-S-Qwen3-4B/head_sets_contrast.json" --own-sets "$A/DT-006/codiesp/transfer/$ARM/HD-rank-b0/head_sets_contrast_trace.json")
    C=$(cfg_of "$ARM"); [ -n "$C" ] && PA+=(--run-config "$C")
  fi
  for B in $BATCHES; do
    if [ "$OUT_ROOT" = "$A/DT-007/B" ]; then
      python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH before $ARM $B: not running"; exit 3; }
    fi
    [ -e "$OUT_ROOT/$ARM/$B/DONE" ] && { echo "[$(date -Is)] $ARM $B: DONE already"; continue; }
    t=$(date +%s)
    PYTHONPATH="$HFPP" python scripts/dt007/evidence_heads.py --arm "$ARM" --model "$M" --data "$S/$B" --run-dir "$A/DT-005/codiesp/TR-$B" \
      --raw "$D/data/codiesp/raw" --split dev --yarn-factor 2.0 --limit "$LIMIT" --out "$OUT_ROOT/$ARM/$B" "${PA[@]}"; r=$?
    n=$(ls "$OUT_ROOT/$ARM/$B/"*.json 2>/dev/null | grep -vc META.json); d=$([ -e "$OUT_ROOT/$ARM/$B/DONE" ] && echo yes || echo no)
    echo "[$(date -Is)] $ARM $B rc=$r $(( $(date +%s) - t ))s inputs=$n done=$d"
    [ "$LIMIT" = 0 ] && [ "$d" = no ] && echo "[$(date -Is)] INCOMPLETE $ARM $B (no DONE marker)"
  done
done
echo "[$(date -Is)] DT007_B_DONE arms=$ARMS batches=$BATCHES"
