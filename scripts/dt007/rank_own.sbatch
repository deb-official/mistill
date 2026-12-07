#!/bin/bash
#SBATCH --job-name=dt007rank
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-007 Stage B2 (PLAN/DT-007-EXPLAIN.md §4b item 2, pre-registered 2026-11-01 12:55 EST): the OWN CodiEsp head ranking for an arm that has
# none (the no-window MISTILL student), by the §6 protocol -- the ranking half of scripts/dt006/codiesp_transfer.sbatch's `mech` step,
# commands and flags verbatim: attribute_heads on b0 teacher-forced on the teacher's b0 traces (TR-b0), the NULL view, the trace-site
# contrast -> $A/DT-007/B2/own_rank/<arm>/HD-rank-b0/head_sets_contrast_trace.json. Skips on content.
#   ARMS=Qwen3-4B__mech_nowindow_t1__s0 sbatch -p rtx-batch --export=ALL scripts/dt007/rank_own.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; T=codiesp; S="$D/data/codiesp/screen"; RD="$S/b0"; TRB0="$A/DT-005/codiesp/TR-b0"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
export CODIESP_INVENTORY="$S/conf/inventory.json"                      # as the transfer launcher exported it
ARMS="${ARMS:?space-separated run names}"
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
echo "[$(date -Is)] DT-007 own ranking arms=$ARMS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
NR=$(wc -l < "$RD/manifest.jsonl")
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M (not run)"; continue; }
  HR="$A/DT-007/B2/own_rank/$ARM/HD-rank-b0"; mkdir -p "$(dirname "$HR")"
  if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
    t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$M" --data "$RD" --run-dir "$TRB0" --out "$HR" --mode full --yarn-factor 2.0 --split dev --event-mode char
    echo "[$(date -Is)] $ARM attribution rc=$? $(( $(date +%s) - t ))s"
  fi
  V="$HR.nullview"; python scripts/dt005/null_view.py "$HR" "$V"
  python scripts/read_attribution.py --contrast --run-dir "$V" --out "$HR/head_sets_contrast_trace.json" --site trace > "$HR/CONTRAST_trace.log" 2>&1; echo "[$(date -Is)] $ARM contrast rc=$?"
  echo "[$(date -Is)] $ARM: attr=$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)/$NR sets=$([ -s "$HR/head_sets_contrast_trace.json" ] && echo yes || echo no)"
  [ -s "$HR/head_sets_contrast_trace.json" ] || echo "[$(date -Is)] INCOMPLETE $ARM: no own head sets"
done
echo "[$(date -Is)] DT007_RANK_DONE arms=$ARMS"
