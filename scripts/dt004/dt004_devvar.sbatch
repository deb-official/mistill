#!/bin/bash
#SBATCH --job-name=dt004dv
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 3 (PLAN §6 Stage 3, E11): the development variance a STUDENT-LIKE model gives for the lock's precision inputs. (1) The
# untrained Qwen3-4B's behaviour on the EF-MQ-dev2 pairs (vLLM, four conditions, N 4) -> REBUTTAL/B2/ef_mq_dev2_behav/base/ (P, D per
# pair; read with read_ef.py --task musique --behav). (2) The untrained student's own heads on the dev2 development questions,
# teacher-forced on the teacher's TR-011-dev2 traces (the HD-S convention): attribution -> the final-line contrast ranking ->
# necessity + knock-in of its own final-line P2 top-k at final-line events (the recovery instrument's per-question spread) ->
# HD-MQ-base-dev2/. Development only; no reserved split is touched.
#   sbatch -p rtx-batch -t 03:00:00 scripts/dt004/dt004_devvar.sbatch   (BEHAV_ONLY=1: step 1 only)
# MuSiQue pair sets have conditions original / flipped / irrelevant / control (ef_common.CONDS is the clinical list with `order`).
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; B="$A/REBUTTAL/B2"; STUDENT="$D/models/Qwen3-4B"
DATA="$D/data/musique/mq_dev2/mq_train"; TR="$A/TR-011-dev2"; HD="$A/HD-MQ-base-dev2"; N_RANK="${N_RANK:-60}"
echo "[$(date -Is)] DT-004 development variance on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
( source slurm/vllm_env.sh
  python scripts/rebuttal/ef_generate.py --model "$STUDENT" --yarn-factor 1.0 --data-root "$D/data/musique" --set-prefix ef_mq_dev2 \
    --n-samples 4 --out "$B/ef_mq_dev2_behav/base" --max-new-tokens 16384 --conds original,flipped,irrelevant,control ); echo "behaviour rc $?"
[ -n "${BEHAV_ONLY:-}" ] && { echo "[$(date -Is)] DT004_DEVVAR_DONE (behaviour only)"; exit 0; }
source "$D/envs/mistill/bin/activate"
if [ "$(ls "$HD/"*/attr.npz 2>/dev/null | wc -l)" -lt "$N_RANK" ]; then
  python scripts/attribute_heads.py --task musique --model "$STUDENT" --data "$DATA" --run-dir "$TR" --out "$HD" --mode full --yarn-factor 1.0 --split train --limit "$N_RANK"; echo "attribution rc $?"
fi
python scripts/read_attribution.py --contrast --run-dir "$HD" --site final --out "$HD/head_sets_contrast_final.json" > "$HD/CONTRAST_final.log" 2>&1; echo "contrast rc $?"
python scripts/knockin_bins.py --task musique --model "$STUDENT" --data "$DATA" --run-dir "$TR" --out "$HD" --sets "$HD/head_sets_contrast_final.json" \
  --yarn-factor 1.0 --split train --limit "$N_RANK" --bins 8,40 --site final; echo "knockin rc $?"
python scripts/read_knockin.py --run-dir "$HD" --site final 2>&1 | grep -v Warning > "$HD/KNOCKIN_final.log"
echo "[$(date -Is)] DT004_DEVVAR_DONE"
