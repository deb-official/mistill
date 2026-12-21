#!/bin/bash
#SBATCH --job-name=dt014smk
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/saharoy_d_neu/dt014/root/slurmlogs/%x.%j.out
# DT-014 run A, GPU smoke (PLAN §A.4): one optimizer step on 8 training notes, both students, legacy and near-miss key, the
# real recipe (a_cell.sh SMOKE=1). Then scripts/dt014/a_smoke_check.py compares the step-1 lines (PLAN §A.4 criteria).
set -uo pipefail
# AICR by default; on Explorer: env MISTILL_DURABLE=/projects/MLIRLab/mistill/dt014/tree MISTILL_ROOT=/projects/MLIRLab/mistill/dt014/root
# sbatch --export=ALL --partition=gpu --gres=gpu:h200:1 --output=... (d_explorer.sh smoke)
export MISTILL_DURABLE=${MISTILL_DURABLE:-/scratch/saharoy_d_neu/dt014/tree} MISTILL_ROOT=${MISTILL_ROOT:-/scratch/saharoy_d_neu/dt014/root}
cd "$MISTILL_ROOT/repo"
for ST in ${STUDENTS:-SmolLM3-3B Qwen3-4B}; do
  for KEY in legacy nearmiss; do SMOKE=1 KEY=$KEY ST=$ST STAGE=train bash scripts/dt014/a_cell.sh; done
done
"$MISTILL_DURABLE/envs/mistill/bin/python" scripts/dt014/a_smoke_check.py --runs "$MISTILL_DURABLE/artifacts/DT-001/runs" \
  --students ${STUDENTS:-SmolLM3-3B Qwen3-4B} --out "$MISTILL_DURABLE/artifacts/DT-014/A_SMOKE.json"
