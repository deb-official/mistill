#!/bin/bash
#SBATCH --job-name=dt2las
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# PLAN/DT-002-QWQ.md D6: the LAS simulator (Qwen3-1.7B, no thinking) retrained on the second teacher's training traces
# (TR-009, normalized: rationale_of reads the think block) -> artifacts/DT-002/las_sim/final, scored by every DT-002 arm
# (LAS_SIM=DT-002/las_sim/final in dt_eval_body.sh). Copy of slurm/dt_las_train.sbatch with the DT-002 sources.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
[ -f "$DURABLE/artifacts/${SRC_RUN:-TR-009}/NORMALIZED.json" ] || { echo "FATAL: ${SRC_RUN:-TR-009} not normalized"; exit 1; }
echo "[$(date -Is)] DT-002 LAS simulator on $(hostname) commit $(git rev-parse --short HEAD)"
python scripts/las_simulator.py train --model "$DURABLE/models/${SIM_MODEL:-Qwen3-1.7B}" --data "$DURABLE/data/mimic4/${SRC_DATA:-dtk}" \
  --traces "$DURABLE/artifacts/${SRC_RUN:-TR-009}" --out "$DURABLE/artifacts/${OUT_NAME:-DT-002}/las_sim" --epochs "${EPOCHS:-2}" --seed 0 ${EXTRA_ARGS:-}
echo "[$(date -Is)] exit"
