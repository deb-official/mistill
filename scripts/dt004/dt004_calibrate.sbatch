#!/bin/bash
#SBATCH --job-name=dt004cal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 3: the MuSiQue TEACHER calibration (memo B2 §1.1a, bands of 2026-10-23 15:40 + the 2026-10-24 amendment, written before
# any calibration output): the 11 accepted EF-MQ-dev2 pairs (ledger decision == accept), four conditions, Qwen3-14B, YaRN off, HF
# generation N 4, cap 16,384, arms clean / sham / target / randheads (3 draws, protocol 2) on the HD-MQ-dev2 FINAL-LINE P2 top-40
# (head_sets_contrast_final.json), under REGIME (prefill | decode) -> REBUTTAL/B2/calib_teacher_<regime>/. Resumable per slot; CLAIM=1
# SLOT_ORDER=reverse lets several workers share the directory (ef_claims). SMOKE=1: 1 case, original + flipped, clean / sham / target,
# N 1, cap 1,024, into calib_smoke_<regime>/ (never the real directory, whose frozen key it would otherwise fix).
#   sbatch -p rtx-batch -t 24:00:00 --export=ALL,REGIME=prefill,STOP=84600,CLAIM=1,SLOT_ORDER=reverse scripts/dt004/dt004_calibrate.sbatch
#   (Explorer smoke) sbatch -p multigpu --gres=gpu:h200:1 -t 01:00:00 --export=ALL,REGIME=decode,SMOKE=1 scripts/dt004/dt004_calibrate.sbatch
# Read (after both regimes): python scripts/rebuttal/read_ef.py --task musique --cases $B/ef_mq_dev2/cases.jsonl --ledger $B/ef_mq_dev2/approval_ledger.csv
#   --accepted-only --hf prefill=$B/calib_teacher_prefill --hf decode=$B/calib_teacher_decode --hf-conds original,flipped --n-samples 4 --out ... --md ...
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MISTILL_KEYMASK_FAST=1
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; B="$A/REBUTTAL/B2"; REGIME="${REGIME:?prefill|decode}"; STOP="${STOP:-13500}"
source "$D/envs/mistill/bin/activate"
SETS="$A/HD-MQ-dev2/head_sets_contrast_final.json"; [ -f "$SETS" ] || { echo "no $SETS"; exit 2; }
if [ -n "${SMOKE:-}" ]; then
  OUT="$B/calib_smoke_$REGIME"; EXTRA=(--limit 1 --conds original,flipped --interventions clean,sham,target --n-samples 1 --max-new-tokens 1024)
else
  OUT="$B/calib_teacher_$REGIME"; EXTRA=(--conds original,flipped,irrelevant,control --interventions clean,sham,target,randheads --random-draws 3 --n-samples 4 --max-new-tokens 16384)
fi
mkdir -p "$OUT"
echo "[$(date -Is)] DT-004 calibration $REGIME${SMOKE:+ SMOKE} on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) stop $STOP -> $OUT"
python scripts/rebuttal/ef_intervene_generate.py --model "$D/models/Qwen3-14B" --yarn-factor 1.0 --data-root "$D/data/musique" --set-prefix ef_mq_dev2 \
  --cases "$B/ef_mq_dev2/cases.jsonl" --ledger "$B/ef_mq_dev2/approval_ledger.csv" --accepted-only "${EXTRA[@]}" \
  --draw-protocol 2 --regime "$REGIME" --prefill-chunk 1024 --prompt-cache fresh --set top40=@"$SETS":P2:40 \
  --out "$OUT" --stop-after "$STOP" ${CLAIM:+--claim} ${SLOT_ORDER:+--slot-order "$SLOT_ORDER"}
rc=$?
n=$(ls "$OUT"/*/*/*/generations/*.txt "$OUT"/clean/*/generations/*.txt 2>/dev/null | wc -l)
echo "[$(date -Is)] calibration $REGIME${SMOKE:+ SMOKE}: rc $rc; generation files $n (complete = 11 cases x 4 conds x 6 arms x 4 rows = 1056); DT004_CAL_CHUNK_DONE"
