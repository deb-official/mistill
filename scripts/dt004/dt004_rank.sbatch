#!/bin/bash
#SBATCH --job-name=dt004rk
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 5 (memo B2 §1b §4): the frozen rankings on `mq_rank` (all 102 questions, teacher-forced on the teacher's TR-011-rank traces).
# WHO=teacher -> HD-MQ (Qwen3-14B); WHO=student -> HD-MQ-base (untrained Qwen3-4B). Attribution (--mode full) -> the final-site contrast
# (`read_attribution --contrast --site final` -> head_sets_contrast_final.json, ranking_contrast[P2]) -> necessity + knock-in of the
# final-line set at final-line events and donors (the validation read). Trace-site events never enter the ranking (L3).
#   for w in teacher student; do sbatch -p rtx-batch -t 08:00:00 -J dt004rk_$w --export=ALL,WHO=$w scripts/dt004/dt004_rank.sbatch; done
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; source "$D/envs/mistill/bin/activate"
WHO="${WHO:?teacher|student}"; DATA="$D/data/musique/mq_rank"; TR="$A/TR-011-rank"; N=102
case "$WHO" in teacher) MODEL="$D/models/Qwen3-14B"; HD="$A/HD-MQ";; student) MODEL="$D/models/Qwen3-4B"; HD="$A/HD-MQ-base";; *) echo "WHO?"; exit 2;; esac
[ -f "$A/DT-004/LOCK.json" ] || { echo "no LOCK.json"; exit 2; }
echo "[$(date -Is)] DT-004 Stage-5 ranking WHO=$WHO on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) -> $HD"
if [ "$(ls "$HD/"*/attr.npz 2>/dev/null | wc -l)" -lt "$N" ]; then
  python scripts/attribute_heads.py --task musique --model "$MODEL" --data "$DATA" --run-dir "$TR" --out "$HD" --mode full --yarn-factor 1.0 --split train --limit "$N"; echo "attribution rc $?"
fi
python scripts/read_attribution.py --contrast --run-dir "$HD" --site final --out "$HD/head_sets_contrast_final.json" > "$HD/CONTRAST_final.log" 2>&1; echo "contrast rc $?"
grep -n "calibration\|BH at" "$HD/CONTRAST_final.log" | head -4
python scripts/knockin_bins.py --task musique --model "$MODEL" --data "$DATA" --run-dir "$TR" --out "$HD" --sets "$HD/head_sets_contrast_final.json" \
  --yarn-factor 1.0 --split train --limit "$N" --bins 8,40 --site final; echo "knockin rc $?"
python scripts/read_knockin.py --run-dir "$HD" --site final 2>&1 | grep -v Warning > "$HD/KNOCKIN_final.log"
echo "[$(date -Is)] $(ls "$HD/"*/attr.npz 2>/dev/null | wc -l) attributed, $(ls "$HD/"*/pass2.done 2>/dev/null | wc -l) with pass 2; DT004_RANK_DONE"
