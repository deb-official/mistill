#!/bin/bash
#SBATCH --job-name=dt004tb
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 3 (PLAN §5.4; lock-brief L6): ONE decoding repeat of the untrained Qwen3-4B on the rendered `mq_val` pool (the frozen
# order; the selection prefix is sized at the lock) -> DT-004/eval/tieband/base_r<REPEAT>/; seed = REPEAT x 100000 (per-example seed =
# seed + index, so repeats never share a seed). `mq_val` is the selection set, not a reserved slice (PLAN Stage 4 forbids mq_eval /
# mq_pairs / EF-MQ outputs only). Render first on CPU: build_musique_sets.py render --out $D/data/musique --sets mq_val.
# After all repeats: python scripts/dt004/tieband_read.py --data $D/data/musique/mq_val --runs $A/DT-004/eval/tieband/base_r{0..4} --md ...
#   for r in 0 1 2 3 4; do sbatch -p rtx-batch -t 04:00:00 -J dt004tb_$r --export=ALL,REPEAT=$r scripts/dt004/dt004_tieband.sbatch; done
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; R="${REPEAT:?0..4}"; VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
DATA="$D/data/musique/mq_val"; OUT="$A/DT-004/eval/tieband/base_r$R"; mkdir -p "$OUT"
[ -f "$DATA/manifest.jsonl" ] || { echo "render mq_val first (CPU)"; exit 2; }
echo "[$(date -Is)] tie-band repeat $R on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) -> $OUT"
python scripts/eval_student.py --task musique --model "$D/models/Qwen3-4B" --data "$DATA" --traces "$A/TR-011-none" --split train --out "$OUT" \
  --thinking --max-new-tokens 16384 --yarn-factor 1.0 --vllm-python "$VPY" --seed $((R * 100000))
echo "[$(date -Is)] repeat $R rc $?; $(python -c "import json;m=json.load(open('$OUT/metrics.json'));print('F1',round(m['answer_f1'],4),'valid',round(m['answer_valid_rate'],4),'n',m['n'])" 2>/dev/null); DT004_TIEBAND_DONE"
