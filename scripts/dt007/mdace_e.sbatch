#!/bin/bash
#SBATCH --job-name=dt007E
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-007 Stage E (PLAN/DT-007-EXPLAIN.md §7 items 6-7, pre-registered 2026-11-01 18:56 EST): per arm, E-B2 (mdace_evidence_heads.py) and
# E-D1 (mdace_evidence_delete.py) on the MDACE set ($D/data/mimic3/mdace/k), teacher-forced on the teacher's MDACE traces, YaRN x2 as
# B2 / D1. Own heads: the arm's in-domain MIMIC ranking (HD-S-Qwen3-4B__<arm>; the untrained model's HD-S-Qwen3-4B); own_cx (E-B2 only)
# = B2's CodiEsp ranking. The real run (OUT_ROOT = $A/DT-007/E) checks $A/DT-007/E/LOCK.json before EVERY pass; a smoke sets
# OUT_ROOT=$A/DT-007/E_smoke LIMIT=<n> (never read), optionally SMOKE_TRT=<a smoke pack of a few teacher traces> (refused in the real run).
# PASSES="b2 d1" (default) or one of them; SHARD=i/n splits one arm's inputs.
#   ARMS="Qwen3-4B__mech__s0 teacher" sbatch -p rtx-batch,rtx-devel --export=ALL scripts/dt007/mdace_e.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true          # as lock_d1 / read_d1: the site file when the submitter did not source it
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; S="$D/data/mimic3/mdace/k"; B=mdace; TRT="${SMOKE_TRT:-$A/DT-007/E/teacher/GEN-mdace}"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; umask 077
ARMS="${ARMS:?space-separated run names}"; PASSES="${PASSES:-b2 d1}"; LIMIT="${LIMIT:-0}"; SHARD="${SHARD:-}"; LOCK="$A/DT-007/E/LOCK.json"; REAL="$A/DT-007/E"
OUT_ROOT="${OUT_ROOT:-$REAL}"
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; teacher) echo "$D/models/Qwen3-14B" ;; *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
cfg_of () { c="$A/DT-001/runs/$1/config.json"; [ -s "$c" ] || c="$A/DT-000/runs/$1/config.json"; [ -s "$c" ] && echo "$c"; }
own_of () { case "$1" in base-Qwen3-4B) echo "$A/HD-S-Qwen3-4B/head_sets_contrast.json" ;; *) echo "$A/HD-S-Qwen3-4B__${1#Qwen3-4B__}/head_sets_contrast.json" ;; esac; }
owncx_of () { o="$A/DT-006/codiesp/transfer/$1/HD-rank-b0/head_sets_contrast_trace.json"; [ -s "$o" ] || o="$A/DT-007/B2/own_rank/$1/HD-rank-b0/head_sets_contrast_trace.json"; echo "$o"; }
echo "[$(date -Is)] DT-007 Stage E arms=$ARMS passes=$PASSES out=$OUT_ROOT limit=$LIMIT shard=${SHARD:-none} on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
if [ "$OUT_ROOT" = "$REAL" ]; then
  [ -n "${SMOKE_TRT:-}" ] && { echo "[$(date -Is)] SMOKE_TRT is for smokes only: not running"; exit 2; }
  [ -s "$TRT/PACK_SUMMARY.json" ] || { echo "[$(date -Is)] no teacher pack at $TRT (PACK_SUMMARY.json): not running"; exit 2; }
fi
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M (not run)"; continue; }
  if [ "$ARM" = teacher ]; then
    PA=(--teacher-config "$A/DT-001/targets_mech_dtk/mech_config.json"); PX=()
  else
    O1=$(own_of "$ARM"); [ -s "$O1" ] || { echo "[$(date -Is)] $ARM: no in-domain own sets at $O1 (not run)"; continue; }
    PA=(--sup-sets "$A/HD-S-Qwen3-4B/head_sets_contrast.json" --own-sets "$O1")
    C=$(cfg_of "$ARM"); [ -n "$C" ] && PA+=(--run-config "$C")
    PX=(--own-sets-cx "$(owncx_of "$ARM")")
  fi
  for P in $PASSES; do
    case "$P" in
      b2) PY=scripts/dt007/mdace_evidence_heads.py; O="$OUT_ROOT/B2/$ARM/$B"; EX=("${PX[@]}") ;;
      d1) PY=scripts/dt007/mdace_evidence_delete.py; O="$OUT_ROOT/D1/$ARM/$B"; EX=() ;;
      *) echo "[$(date -Is)] unknown pass $P"; exit 2 ;;
    esac
    if [ "$OUT_ROOT" = "$REAL" ]; then
      python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH before $ARM $P: not running"; exit 3; }
    fi
    [ -e "$O/DONE" ] && { echo "[$(date -Is)] $ARM $P: DONE already"; continue; }
    t=$(date +%s)
    PYTHONPATH="$HFPP" python $PY --arm "$ARM" --model "$M" --data "$S" --run-dir "$TRT" --yarn-factor 2.0 --limit "$LIMIT" ${SHARD:+--shard "$SHARD"} \
      --out "$O" "${PA[@]}" "${EX[@]}"; r=$?
    n=$(ls "$O/" 2>/dev/null | grep -cE '^md_.*\.json$'); d=$([ -e "$O/DONE" ] && echo yes || echo no)
    echo "[$(date -Is)] $ARM $P rc=$r $(( $(date +%s) - t ))s inputs=$n done=$d"
    [ "$LIMIT" = 0 ] && [ -z "$SHARD" ] && [ "$d" = no ] && echo "[$(date -Is)] INCOMPLETE $ARM $P (no DONE marker)"
  done
done
echo "[$(date -Is)] DT007_E_DONE arms=$ARMS passes=$PASSES shard=${SHARD:-none}"
