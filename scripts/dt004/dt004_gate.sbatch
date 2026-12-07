#!/bin/bash
#SBATCH --job-name=dt004gate
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 8 (memo B2 §1b §10, L10 a): the TEACHER GATE on the final, frozen `EF-MQ` cohort — Qwen3-14B, the 16 accepted pairs (ledger
# decision == accept of the 17 built), four conditions, HF generation N 4, cap 16,384, YaRN off, arms clean / sham / target / randheads (3
# layer-matched draws, protocol 2) on the FROZEN teacher set `HD-MQ/head_sets_contrast_final.json` P2 top-40 (pinned in ARTIFACTS.lock.json),
# the locked prefill-inclusive evidence-key mask (chunk 1024, fresh cache) -> REBUTTAL/B2/gate_teacher_prefill/. Resumable per slot; CLAIM=1
# SLOT_ORDER=reverse lets several workers share the directory (ef_claims). The calibration launcher (`dt004_calibrate.sbatch`) with the final
# set and cohort; REGIME fixed to prefill (L10 a). Read: read_ef.py --task musique --cases $B/ef_mq/cases.jsonl --ledger $B/ef_mq/approval_ledger.csv
#   --accepted-only --hf prefill=$B/gate_teacher_prefill --hf-conds original,flipped --n-samples 4 ... against the §1b §10 bands (group-clustered).
#   sbatch -p rtx-batch -t 24:00:00 --export=ALL,STOP=84600,CLAIM=1,SLOT_ORDER=reverse scripts/dt004/dt004_gate.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MISTILL_KEYMASK_FAST=1
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; B="$A/REBUTTAL/B2"; REGIME=prefill; STOP="${STOP:-13500}"
source "$D/envs/mistill/bin/activate"
[ -f "$B/ef_mq/FROZEN.txt" ] || { echo "EF-MQ not frozen"; exit 2; }
SETS="$A/HD-MQ/head_sets_contrast_final.json"; [ -f "$SETS" ] || { echo "no $SETS"; exit 2; }
if [ -n "${SMOKE:-}" ]; then
  OUT="$B/gate_smoke_$REGIME"; EXTRA=(--limit 1 --conds original,flipped --interventions clean,sham,target --n-samples 1 --max-new-tokens 1024)
else
  OUT="$B/gate_teacher_$REGIME"; EXTRA=(--conds original,flipped,irrelevant,control --interventions clean,sham,target,randheads --random-draws 3 --n-samples 4 --max-new-tokens 16384)
fi
mkdir -p "$OUT"
echo "[$(date -Is)] DT-004 calibration $REGIME${SMOKE:+ SMOKE} on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) stop $STOP -> $OUT"
python scripts/rebuttal/ef_intervene_generate.py --model "$D/models/Qwen3-14B" --yarn-factor 1.0 --data-root "$D/data/musique" --set-prefix ef_mq \
  --cases "$B/ef_mq/cases.jsonl" --ledger "$B/ef_mq/approval_ledger.csv" --accepted-only "${EXTRA[@]}" \
  --draw-protocol 2 --regime "$REGIME" --prefill-chunk 1024 --prompt-cache fresh --set top40=@"$SETS":P2:40 \
  --out "$OUT" --stop-after "$STOP" ${CLAIM:+--claim} ${SLOT_ORDER:+--slot-order "$SLOT_ORDER"}
rc=$?
n=$(ls "$OUT"/*/*/*/generations/*.txt "$OUT"/clean/*/generations/*.txt 2>/dev/null | wc -l)
echo "[$(date -Is)] teacher gate $REGIME${SMOKE:+ SMOKE}: rc $rc; generation files $n (complete = 16 cases x 4 conds x 6 arms x 4 rows = 1536); DT004_GATE_CHUNK_DONE"
