#!/bin/bash
#SBATCH --job-name=dt006k8
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 step 1b (PLAN/DT-006-SPLIT.md §4; the author's go 2026-10-29): the programming pilot's own-heads knock-in at k = 8, which the
# locked pilot pass (scripts/dt005/pilot_eval.sbatch, bins 29,40) never ran. RUN = a pilot run name or "base". The SAME assessment:
# the same model, b1 inputs, teacher traces (TR-b1), own head sets (the run's locked HD-rank-b02/head_sets_contrast_trace.json),
# knockin_bins.py flags and event mode -- only the bin list differs (8,40: k = 40 is re-run so the locked k = 40 numbers are
# replicated on this pass, same host class; the random set at a k depends on the bin list, so random@40 is a fresh draw).
# Writes a NEW directory, HD-assess-b1-k8, and CAUSAL-b1-k8_<kind>.json; the locked HD-assess-b1 and CAUSAL-b1_* are not touched.
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; P="$A/DT-005/pilot"; B="$A/DT-005/bigcodebench"; S="$D/data/bigcodebench/screen"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
RUN="${RUN:?run name or base}"; T=bigcodebench_tci_r1; BINS="${BINS:-8,40}"
M=$([ "$RUN" = base ] && echo "$D/models/Qwen3-4B" || echo "$P/runs/$RUN/final"); O="$P/eval/$RUN"
[ -s "$M/config.json" ] || { echo "no model at $M"; exit 2; }
HR="$O/HD-rank-b02"; HA="$O/HD-assess-b1-k8"
[ -s "$HR/head_sets_contrast_trace.json" ] || { echo "no locked head sets at $HR"; exit 2; }
[ -d "$O/HD-assess-b1" ] || { echo "no locked assess dir at $O/HD-assess-b1"; exit 2; }
tlog () { echo "{\"task\": \"dt006_k8\", \"tag\": \"$RUN\", \"step\": \"$1\", \"wall_s\": $2, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-006/TIMING.jsonl"; }
mkdir -p "$A/DT-006"
echo "[$(date -Is)] dt006 k8 $RUN bins $BINS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$M" --data "$S/b1" --run-dir "$B/TR-b1" --out "$HA" --sets "$HR/head_sets_contrast_trace.json" --yarn-factor 1.0 --split dev --bins "$BINS" --no-attr --site trace --event-mode char; echo "knockin rc=$?"; tlog assess_k8 $(( $(date +%s) - t ))
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --ks "$BINS" --out "$O/CAUSAL-b1-k8_$K"; echo "read $K rc=$?"; done
echo "[$(date -Is)] done: $(ls "$HA"/*/pass2.done 2>/dev/null | wc -l) inputs with pass2.done"
