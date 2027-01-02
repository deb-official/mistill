#!/bin/bash
#SBATCH --job-name=dt018b-prepare
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/dt018/logs/%x.%A.out
#SBATCH --error=/scratch/%u/dt018/logs/%x.%A.err
set -euo pipefail
R=${DT018_ROOT:-/scratch/$USER/dt018}
export MISTILL_ROOT="$R" MISTILL_DURABLE="$R/tree"
cd "$R/repo"
PY="$R/tree/envs/mistill/bin/python"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$R/logs" "$R/slurmlogs"
if [ ! -e "$R/tree/repo" ]; then
  ln -sfn "$R/repo" "$R/tree/repo"
fi
W=$(dirname "$(readlink -f "$R/tree/envs")")
mkdir -p "$R/tree/artifacts/RT-003"
if [ ! -e "$R/tree/artifacts/RT-003/retriever" ]; then
  ln -sfn "$W/artifacts/RT-003/retriever" "$R/tree/artifacts/RT-003/retriever"
fi
if [ ! -e "$R/tree/data/mimic4/raw" ]; then
  ln -sfn "$W/data/mimic4/raw" "$R/tree/data/mimic4/raw"
fi
SRC="$R/tree/data/mimic4/dt018b_src"
CAND="$R/tree/data/mimic4/dt018b_candidates"
if [ ! -f "$SRC/manifest.jsonl" ]; then
  "$PY" scripts/dt018/build_stage_b_cohort.py build \
    --csv "$W/data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv" \
    --dtk "$R/tree/data/mimic4/dtk" \
    --validation "$R/tree/data/mimic4/tr006k" \
    --targets "$R/tree/artifacts/DT-000/targets_dtk" \
    --traces "$R/tree/artifacts/TR-008" \
    --out "$SRC" --screen "$R/tree/artifacts/DT-018/STAGE_B_COHORT_CANDIDATES.json" \
    --candidates 180 --final-notes 150
fi
if [ ! -f "$CAND/manifest.jsonl" ]; then
  "$PY" scripts/build_mimic_shortlist_set.py \
    --src "$SRC" --out "$CAND" --retriever "$R/tree/artifacts/RT-003/retriever" \
    --arm linear+dense --topk 1000 --complete-top 200 --seed 0
fi
if [ ! -f "$CAND/cohort_inputs.sha256" ]; then
  "$PY" scripts/dt018/build_stage_b_cohort.py seal --candidate "$CAND" --source "$SRC" --candidates 180 \
    --screen "$R/tree/artifacts/DT-018/STAGE_B_COHORT_CANDIDATES.json"
fi
if [ ! -f "$R/tree/artifacts/DT-018/STAGE_B_FROZEN.json" ]; then
  "$PY" scripts/dt018/stage_b.py inventory --tree "$R/tree" --repo "$R/repo" \
    --out "$R/tree/artifacts/DT-018/STAGE_B_FROZEN.json"
fi
chmod -R go-rwx "$R/tree/data/mimic4/dt018b_src" "$CAND" "$R/tree/artifacts/DT-018/STAGE_B_"*.json
