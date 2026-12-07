#!/bin/bash
#SBATCH --job-name=dt007F
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-007 Stage F (PLAN/DT-007-EXPLAIN.md §7b): per arm of a 7-8B student, the evidence-attention pass (mdace_evidence_heads_x.py =
# Stage E's E-B2 instrument with the student's event mode and prompt location) on Stage E's MDACE set ($D/data/mimic3/mdace/k),
# teacher-forced on Stage E's teacher traces, the student's own YaRN. Own heads: the arm's in-domain MIMIC ranking (HD-S-<arm>; the
# untrained model's HD-S-<student>). The real run (OUT_ROOT = $A/DT-007/F) checks the student's lock $A/DT-007/F/LOCK_<student>.json
# before EVERY pass; a smoke or the regression sets OUT_ROOT=$A/DT-007/F_smoke (or F_regress) and LIMIT=<n> (never read as a result).
# SHARD=i/n splits one arm's inputs.
#   ARMS="Llama-3.1-8B-Instruct__mech_l0.03__s0" sbatch -p rtx-devel,rtx-batch --export=ALL scripts/dt007/mdace_f.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; S="$D/data/mimic3/mdace/k"; B=mdace; TRT="$A/DT-007/E/teacher/GEN-mdace"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; umask 077
source scripts/dt007/stage_f_arms.sh
ARMS="${ARMS:?space-separated arm names}"; LIMIT="${LIMIT:-0}"; SHARD="${SHARD:-}"; REAL="$A/DT-007/F"; OUT_ROOT="${OUT_ROOT:-$REAL}"
echo "[$(date -Is)] DT-007 Stage F arms=$ARMS out=$OUT_ROOT limit=$LIMIT shard=${SHARD:-none} on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
[ -s "$TRT/PACK_SUMMARY.json" ] || { echo "[$(date -Is)] no teacher pack at $TRT (PACK_SUMMARY.json): not running"; exit 2; }
for ARM in $ARMS; do
  ST=$(f_student_of "$ARM"); f_flags "$ST" || { echo "[$(date -Is)] $ARM: unknown student $ST (not run)"; continue; }
  M=$(f_model_of "$D" "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M (not run)"; continue; }
  O1=$(f_own_of "$D" "$ARM"); [ -s "$O1" ] || { echo "[$(date -Is)] $ARM: no in-domain own sets at $O1 (not run)"; continue; }
  SUP="$A/HD-S-$ST/head_sets_contrast.json"; [ -s "$SUP" ] || { echo "[$(date -Is)] $ARM: no untrained head sets at $SUP (not run)"; continue; }
  PA=(--sup-sets "$SUP" --own-sets "$O1"); C=$(f_cfg_of "$D" "$ARM"); [ -n "$C" ] && PA+=(--run-config "$C")
  O="$OUT_ROOT/B2/$ARM/$B"
  if [ "$OUT_ROOT" = "$REAL" ]; then
    python scripts/dt007/lock.py check --lock "$REAL/LOCK_$ST.json" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH before $ARM ($REAL/LOCK_$ST.json): not running"; exit 3; }
  fi
  [ -e "$O/DONE" ] && { echo "[$(date -Is)] $ARM: DONE already"; continue; }
  t=$(date +%s)
  PYTHONPATH="$HFPP" python scripts/dt007/mdace_evidence_heads_x.py --arm "$ARM" --model "$M" --data "$S" --run-dir "$TRT" --yarn-factor "$F_YF" --event-mode "$F_EM" \
    --limit "$LIMIT" ${SHARD:+--shard "$SHARD"} --out "$O" "${PA[@]}"; r=$?
  n=$(ls "$O/" 2>/dev/null | grep -cE '^md_.*\.json$'); d=$([ -e "$O/DONE" ] && echo yes || echo no)
  echo "[$(date -Is)] $ARM b2 rc=$r $(( $(date +%s) - t ))s inputs=$n done=$d (YaRN $F_YF, events $F_EM)"
  [ "$LIMIT" = 0 ] && [ -z "$SHARD" ] && [ "$d" = no ] && echo "[$(date -Is)] INCOMPLETE $ARM (no DONE marker)"
done
echo "[$(date -Is)] DT007_F_DONE arms=$ARMS shard=${SHARD:-none}"
