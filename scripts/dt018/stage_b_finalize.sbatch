#!/bin/bash
#SBATCH --job-name=dt018b-finalize
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/dt018/logs/%x.%A.out
#SBATCH --error=/scratch/%u/dt018/logs/%x.%A.err
set -euo pipefail
R=${DT018_ROOT:-/scratch/$USER/dt018}
export MISTILL_ROOT="$R" MISTILL_DURABLE="$R/tree"
cd "$R/repo"
: "${DT018_LOCK:?set DT018_LOCK to the verified Stage B launch lock}"
PY="$R/tree/envs/mistill/bin/python"
"$PY" scripts/dt018/stage_b.py check-lock --repo "$R/repo" --lock "$DT018_LOCK" --quick
"$PY" scripts/dt018/build_stage_b_cohort.py finalize \
  --candidate "$R/tree/data/mimic4/dt018b_candidates" \
  --candidate-screen "$R/tree/artifacts/DT-018/STAGE_B_COHORT_CANDIDATES.json" \
  --traces "$R/tree/artifacts/TR-018B" \
  --out "$R/tree/data/mimic4/dt018b" \
  --out-screen "$R/tree/artifacts/DT-018/STAGE_B_COHORT.json" \
  --dtk "$R/tree/data/mimic4/dtk" \
  --validation "$R/tree/data/mimic4/tr006k" \
  --targets "$R/tree/artifacts/DT-000/targets_dtk" \
  --prior-traces "$R/tree/artifacts/TR-008" \
  --csv "$R/tree/data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv" --final-notes 150
