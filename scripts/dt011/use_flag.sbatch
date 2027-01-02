#!/bin/bash
#SBATCH --job-name=dt011B
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-011-USE Part B (PLAN/DT-011-USE.md §3): per arm, use_flag.py on the 150 test notes, teacher-forced on the arm's own generations.
# The real run (OUT_ROOT = $A/DT-011/USE) checks the lock before every arm; a smoke sets OUT_ROOT=$A/DT-011/USE_smoke LIMIT=<n>.
#   ARMS="Qwen3-4B__mech__s0" sbatch -p rtx-batch,rtx-devel --export=ALL scripts/dt011/use_flag.sbatch
set -uo pipefail
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
REPO="${MISTILL_REPO:-${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}/repo-pub}"; cd "$REPO"
source slurm/site-aicr.sh 2>/dev/null || true
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
D="$DURABLE"; A="$D/artifacts"; source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; umask 077
ARMS="${ARMS:?space-separated run names}"; LIMIT="${LIMIT:-0}"; REAL="$A/DT-011/USE"; LOCK="$REAL/LOCK.json"; OUT_ROOT="${OUT_ROOT:-$REAL}"
model_of () { m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m"; }
stu_of () { case "$1" in SmolLM3-3B*) echo SmolLM3-3B ;; *) echo Qwen3-4B ;; esac; }
echo "[$(date -Is)] DT-011-USE B arms=$ARMS out=$OUT_ROOT limit=$LIMIT on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) src $(cat SOURCE_REV 2>/dev/null)"
for ARM in $ARMS; do
  M=$(model_of "$ARM"); s=$(stu_of "$ARM"); O1="$A/HD-S-${s}__${ARM#${s}__}/head_sets_contrast.json"; EV="$A/DT-001/eval/$ARM"
  [ -s "$M/config.json" ] && [ -s "$O1" ] && [ -s "$EV/predictions.jsonl" ] || { echo "[$(date -Is)] $ARM: model / own sets / eval missing (not run)"; continue; }
  if [ "$OUT_ROOT" = "$REAL" ]; then
    python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH before $ARM: not running"; exit 3; }
  fi
  O="$OUT_ROOT/B/$ARM"; [ -e "$O/DONE" ] && { echo "[$(date -Is)] $ARM: DONE already"; continue; }
  t=$(date +%s)
  PYTHONPATH="$HFPP" python scripts/dt011/use_flag.py --arm "$ARM" --model "$M" --data "$D/data/mimic4/dtk" --eval-dir "$EV" --own-sets "$O1" \
    --yarn-factor 2.0 --limit "$LIMIT" --out "$O"; r=$?
  echo "[$(date -Is)] $ARM rc=$r $(( $(date +%s) - t ))s files=$(ls "$O" 2>/dev/null | grep -c '\.json$') done=$([ -e "$O/DONE" ] && echo yes || echo no)"
done
echo "[$(date -Is)] DT011_B_DONE arms=$ARMS"
