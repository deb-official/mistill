#!/bin/bash
#SBATCH --job-name=rt003
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# RT-003 -- MIMIC first-stage retriever bake-off (DT-000 §0.0). Trains the supervised linear
# head on the MIMIC-IV train split (subjects of the characterization + DT corpora excluded),
# then reports recall@K for every arm on the 100 characterization notes (TR-006, nodx arm)
# and on the DT corpus. Any GPU: gte-large embedding of ~89k notes is the only real work.
# Idempotent: cached train features are reused; set REEMBED=1 to force.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
RDIR="${RDIR:-$DURABLE/artifacts/RT-003/retriever}"          # DT-003 EF-conf: RDIR=.../RT-003e/retriever with EXCLUDE_SUBJECTS=.../ef_conf_corpus/subjects.json
OUT="${OUT_DIR:-$DURABLE/artifacts/RT-003}"
mkdir -p "$OUT"
echo "[$(date -Is)] RT-003 on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
git rev-parse HEAD > "$OUT/code_commit.txt"
python scripts/mimic_retriever.py train \
  --csv "$DURABLE/data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv" \
  --inventory "$DURABLE/data/mimic4/tr006/inventory.json" \
  --encoder "$DURABLE/models/encoders/${ENCODER:-gte-large}" \
  --exclude-subjects "${EXCLUDE_SUBJECTS:-$DURABLE/data/mimic4/dt/subjects.json}" \
  --n-train "${N_TRAIN:-0}" --epochs "${EPOCHS:-40}" --seed "${SEED:-0}" \
  --out "$RDIR" ${REEMBED:+--reembed}
python scripts/mimic_retriever.py bakeoff --retriever "$RDIR" \
  --eval-set "$DURABLE/data/mimic4/tr006" --arm nodx \
  --out "$OUT/bakeoff_tr006.json" --rows "$OUT/bakeoff_tr006.rows.jsonl" | tee "$OUT/BAKEOFF_tr006.log"
python scripts/mimic_retriever.py bakeoff --retriever "$RDIR" \
  --eval-set "$DURABLE/data/mimic4/dt" \
  --out "$OUT/bakeoff_dt.json" --rows "$OUT/bakeoff_dt.rows.jsonl" | tee "$OUT/BAKEOFF_dt.log"
chmod -R go-rwx "$DURABLE/artifacts/RT-003" "$DURABLE/data/mimic4"
echo "[$(date -Is)] done"
