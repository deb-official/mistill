#!/bin/bash
#SBATCH --job-name=dttgt
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §0.4: the teacher's top-k logit targets for every trace of a set (resumable, SHARD=i/n).
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
python scripts/precompute_targets.py --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:?}" --traces "$DURABLE/artifacts/${SRC_RUN:?}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-DT-000}/targets_${SRC_DATA}" --yarn-factor "${YARN_FACTOR:-4.0}" \
  --stop-after "${STOP_AFTER:-13500}" ${SHARD:+--shard "$SHARD"}
