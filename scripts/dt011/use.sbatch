#!/bin/bash
#SBATCH --job-name=dt011A
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-011-USE Part A (PLAN/DT-011-USE.md §2): per arm, use_localize.py on CORPUS (mdace | codiesp), teacher-forced on the teacher's
# traces, YaRN x2 as DT-007 B2 / E. Own heads: MDACE -> the arm's in-domain ranking (HD-S-Qwen3-4B__<arm>), plus own_cx;
# CodiEsp -> the arm's CodiEsp ranking (B2's own sets). The real run (OUT_ROOT = $A/DT-011/USE) checks $A/DT-011/USE/LOCK.json
# before EVERY pass; a smoke sets OUT_ROOT=$A/DT-011/USE_smoke LIMIT=<n> (never read). EXTRA="--all-heads --grad" adds the baselines.
#   CORPUS=mdace ARMS="Qwen3-4B__mech__s0 teacher" sbatch -p rtx-batch,rtx-devel --export=ALL scripts/dt011/use.sbatch
set -uo pipefail
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
REPO="${MISTILL_REPO:-${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}/repo-pub}"; cd "$REPO"
source slurm/site-aicr.sh 2>/dev/null || true
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
D="$DURABLE"; A="$D/artifacts"; source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; umask 077
CORPUS="${CORPUS:?mdace or codiesp}"; ARMS="${ARMS:?space-separated run names}"; LIMIT="${LIMIT:-0}"; SHARD="${SHARD:-}"; EXTRA="${EXTRA:-}"
REAL="$A/DT-011/USE"; LOCK="$REAL/LOCK.json"; OUT_ROOT="${OUT_ROOT:-$REAL}"
case "$CORPUS" in
  mdace)   S="$D/data/mimic3/mdace/k"; TRT="$A/DT-007/E/teacher/GEN-mdace"; B=mdace; CX=(--corpus mdace) ;;
  codiesp) S="$D/data/codiesp/screen/test250"; TRT="$A/DT-006/codiesp/transfer/teacher/GEN-test250"; B=test250; CX=(--corpus codiesp --raw "$D/data/codiesp/raw" --split test) ;;
  *) echo "unknown CORPUS $CORPUS"; exit 2 ;;
esac
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; base-SmolLM3-3B) echo "$D/models/SmolLM3-3B" ;; teacher) echo "$D/models/Qwen3-14B" ;;
              *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
cfg_of () { c="$A/DT-001/runs/$1/config.json"; [ -s "$c" ] || c="$A/DT-000/runs/$1/config.json"; [ -s "$c" ] && echo "$c"; }
stu_of () { case "$1" in SmolLM3-3B*|base-SmolLM3-3B) echo SmolLM3-3B ;; *) echo Qwen3-4B ;; esac; }
own_mimic () { s=$(stu_of "$1"); case "$1" in base-*) echo "$A/HD-S-$s/head_sets_contrast.json" ;; *) echo "$A/HD-S-${s}__${1#${s}__}/head_sets_contrast.json" ;; esac; }
own_cx () { o="$A/DT-006/codiesp/transfer/$1/HD-rank-b0/head_sets_contrast_trace.json"; [ -s "$o" ] || o="$A/DT-007/B2/own_rank/$1/HD-rank-b0/head_sets_contrast_trace.json"; echo "$o"; }
echo "[$(date -Is)] DT-011-USE A corpus=$CORPUS arms=$ARMS out=$OUT_ROOT limit=$LIMIT shard=${SHARD:-none} extra='$EXTRA' on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) src $(cat SOURCE_REV 2>/dev/null)"
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M (not run)"; continue; }
  if [ "$ARM" = teacher ]; then
    PA=(--teacher-config "$A/DT-001/targets_mech_dtk/mech_config.json")
  else
    s=$(stu_of "$ARM")
    if [ "$CORPUS" = mdace ]; then O1=$(own_mimic "$ARM"); PA=(--own-sets "$O1" --own-sets-cx "$(own_cx "$ARM")"); else O1=$(own_cx "$ARM"); PA=(--own-sets "$O1"); fi
    [ -s "$O1" ] || { echo "[$(date -Is)] $ARM: no own sets at $O1 (not run)"; continue; }
    PA+=(--sup-sets "$A/HD-S-$s/head_sets_contrast.json")
    C=$(cfg_of "$ARM"); [ -n "$C" ] && PA+=(--run-config "$C")
  fi
  if [ "$OUT_ROOT" = "$REAL" ]; then
    python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH before $ARM: not running"; exit 3; }
  fi
  O="$OUT_ROOT/A/$ARM/$B"; [ -e "$O/DONE" ] && { echo "[$(date -Is)] $ARM: DONE already"; continue; }
  t=$(date +%s)
  PYTHONPATH="$HFPP" python scripts/dt011/use_localize.py "${CX[@]}" --arm "$ARM" --model "$M" --data "$S" --run-dir "$TRT" --yarn-factor 2.0 \
    --limit "$LIMIT" ${SHARD:+--shard "$SHARD"} --out "$O" "${PA[@]}" $EXTRA; r=$?
  n=$(ls "$O/" 2>/dev/null | grep -cE '\.json$'); echo "[$(date -Is)] $ARM rc=$r $(( $(date +%s) - t ))s files=$n done=$([ -e "$O/DONE" ] && echo yes || echo no) peak=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)"
done
echo "[$(date -Is)] DT011_A_DONE corpus=$CORPUS arms=$ARMS"
