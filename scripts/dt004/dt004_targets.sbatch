#!/bin/bash
#SBATCH --job-name=dt004tg
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 5 (memo B2 §1b §4; L3): the teacher's training targets on the 2,000 locked training questions (TR-011-train2k), one shard
# SHARD=i/n: KIND=logit -> DT-004/targets_mq (top-32 logits); KIND=mech -> DT-004/targets_mq_mech (the teacher's HD-MQ final-line top-40
# attention / write targets at FINAL-LINE decision events only, `--site final`; trace-site events never enter targets).
#   for k in logit mech; do for i in 0 1 2 3; do sbatch -p rtx-batch -t 06:00:00 -J dt004tg_${k}_$i --export=ALL,KIND=$k,SHARD=$i/4 scripts/dt004/dt004_targets.sbatch; done; done
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; source "$D/envs/mistill/bin/activate"
KIND="${KIND:?logit|mech}"; SHARD="${SHARD:?i/n}"; DATA="$D/data/musique/mq_train2k"; TR="$A/TR-011-train2k"; TEACHER="$D/models/Qwen3-14B"
[ -f "$A/DT-004/LOCK.json" ] || { echo "no LOCK.json"; exit 2; }
echo "[$(date -Is)] DT-004 targets KIND=$KIND SHARD=$SHARD on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
if [ "$KIND" = logit ]; then
  python scripts/precompute_targets.py --task musique --model "$TEACHER" --data "$DATA" --traces "$TR" --out "$A/DT-004/targets_mq" --topk 32 --yarn-factor 1.0 --split train --shard "$SHARD"
else
  python scripts/precompute_targets.py --task musique --mech --model "$TEACHER" --data "$DATA" --traces "$TR" --out "$A/DT-004/targets_mq_mech" \
    --head-sets "$A/HD-MQ/head_sets_contrast_final.json" --k 40 --yarn-factor 1.0 --split train --site final --shard "$SHARD"
fi
echo "[$(date -Is)] rc $?; DT004_TARGETS_DONE"
