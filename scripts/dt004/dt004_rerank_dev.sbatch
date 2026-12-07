#!/bin/bash
#SBATCH --job-name=dt004rerank
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_USE_FLASHINFER_SAMPLER=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; DATA="$D/data/musique/mq_dev/mq_train"; TR="$A/TR-011-dev"; HD="$A/HD-MQ-dev"; source "$D/envs/mistill/bin/activate"
echo "[$(date -Is)] re-rank HD-MQ-dev under adapter v1.3, commit $(git rev-parse --short HEAD)"
[ -d "$HD" ] && [ ! -d "$A/HD-MQ-dev_v12" ] && mv "$HD" "$A/HD-MQ-dev_v12"
python scripts/attribute_heads.py --task musique --model "$D/models/Qwen3-14B" --data "$DATA" --run-dir "$TR" --out "$HD" --mode full --yarn-factor 1.0 --split train --limit 50
python scripts/read_attribution.py --contrast --run-dir "$HD" --out "$HD/head_sets_contrast.json" > "$HD/CONTRAST.log" 2>&1; grep -n "CONTRAST P2\|BH at\|calibration" "$HD/CONTRAST.log" | head -6
python scripts/knockin_bins.py --task musique --model "$D/models/Qwen3-14B" --data "$DATA" --run-dir "$TR" --out "$HD" --sets "$HD/head_sets_contrast.json" --yarn-factor 1.0 --split train --limit 50 --bins 8,40
python scripts/read_knockin.py --run-dir "$HD" 2>&1 | grep -v Warning > "$HD/KNOCKIN.log"; grep -A12 "KNOCK-IN" "$HD/KNOCKIN.log" | grep "^ *\(8\|40\) " 
[ -f "$A/DT-004/eval/base_dev/mechanism.json" ] && mv "$A/DT-004/eval/base_dev/mechanism.json" "$A/DT-004/eval/base_dev/mechanism.v12.json" && mv "$A/DT-004/eval/base_dev/margins.jsonl" "$A/DT-004/eval/base_dev/margins.v12.jsonl"
python scripts/eval_mechanism.py --task musique --model "$D/models/Qwen3-4B" --data "$DATA" --traces "$TR" --split train --out "$A/DT-004/eval/base_dev" --yarn-factor 1.0
echo "[$(date -Is)] DT004_RERANK_DONE"
