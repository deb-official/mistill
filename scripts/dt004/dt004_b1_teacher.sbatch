#!/bin/bash
#SBATCH --job-name=dt004b1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 B1 (PLAN §1.3, Stage 3; memo B1 §1.1a of 2026-10-23): the TEACHER on the 19 accepted development cases under REGIME
# (prefill | decode): clean / sham / target / randheads (3 draws, protocol 2) on the HD-002 P2C top-40 and the named pair, N 4,
# both conditions. Resumable per slot; STOP (seconds) ends the job before the partition's wall (rtx-devel 4 h; rtx-batch 24 h) and
# a re-submission resumes (ef_draws.check_resume guards the frozen configuration). Development only; no student arm here.
# CLAIM=1 SLOT_ORDER=reverse (2026-10-23): extra workers share the directory with the SHARD jobs -- each slot is re-checked and claimed
# exclusively before it is generated (scripts/rebuttal/ef_claims.py); scripts/dt004/b1_watch.py guards the SHARD jobs' current slots,
# cancels a SHARD job whose next slot another worker finished, and cancels every job of a regime once its 1,672 files exist.
#   sbatch -p rtx-devel -t 04:00:00 --export=ALL,REGIME=prefill,STOP=13500 scripts/dt004/dt004_b1_teacher.sbatch
#   sbatch -p rtx-batch -t 24:00:00 --export=ALL,REGIME=decode,STOP=84600 scripts/dt004/dt004_b1_teacher.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MISTILL_KEYMASK_FAST=1
cd "$PROJ/repo"; D="$DURABLE"; A1="$D/artifacts/REBUTTAL/A1/pilot_dev30_au2"; REGIME="${REGIME:?prefill|decode}"; STOP="${STOP:-13500}"
OUT="$D/artifacts/REBUTTAL/B1/dev_teacher_$REGIME"; mkdir -p "$OUT"; source "$D/envs/mistill/bin/activate"
echo "[$(date -Is)] B1 teacher $REGIME on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) stop $STOP"
python scripts/rebuttal/ef_intervene_generate.py --model "$D/models/Qwen3-14B" --yarn-factor 4.0 --data-root "$D/data/mimic4" --set-prefix ef_pilot30a2 \
  --cases "$A1/cases.jsonl" --ledger "$A1/approval_ledger.csv" --accepted-only --conds original,flipped --n-samples 4 \
  --interventions clean,sham,target,randheads --random-draws 3 --draw-protocol 2 --regime "$REGIME" --prefill-chunk 1024 --prompt-cache fresh \
  --set top40=@"$D/artifacts/HD-002/head_sets_contrast.json":P2C:40 --set named=L30H11,L38H39 --max-new-tokens 16384 \
  --out "$OUT" --stop-after "$STOP" ${SHARD:+--shard "$SHARD"} ${CLAIM:+--claim} ${SLOT_ORDER:+--slot-order "$SLOT_ORDER"}
rc=$?
n=$(ls "$OUT"/*/*/*/generations/*.txt "$OUT"/clean/*/generations/*.txt 2>/dev/null | wc -l)
echo "[$(date -Is)] B1 teacher $REGIME: rc $rc; generation files $n (complete = 19 cases x 2 conds x 11 arms x 4 rows = 1672); DT004_B1_CHUNK_DONE"
