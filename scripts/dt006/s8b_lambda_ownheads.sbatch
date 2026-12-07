#!/bin/bash
#SBATCH --job-name=s8blown
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 Stage 1b-λ (2026-11-08): the own-heads chain on the λ-re-selected 8B arm -- ONE arm spread over the job's GPUs.
# Identical to scripts/dt006/s8b_ownheads_pair.sbatch (Stage 1b) in everything that touches a note: the same BODY, data, flags
# and env (HD-S = slurm/hd001_attribute.sbatch on the 100 ranking traces tr006k / TR-007, MODE=full; M4 = slurm/hd001_knockin.sbatch,
# --no-attr, bins 8,40, on the 150 test notes dtk / TR-008, SPLIT=test; YaRN 2.0, char events). Only the lane layout differs: the
# pair job ran LANES shards of one arm on ONE GPU; here LPG lanes per GPU on NGPU GPUs = NGPU*LPG shards, lane k on GPU k % NGPU with
# SHARD=k/(NGPU*LPG). Each note is still computed by one lane on one H200, so the layout cannot change a number.
#   STAGE=hds|m4  ARM=<cell>  LPG=<lanes per GPU> (hds 2: gradients; m4 3: the Stage 1b smoke's 93.5 GB peak)
# Resumable per note (attr.npz / pass2.done); STOP_AFTER from the job's own wall so a lane pauses on a note boundary.
set -uo pipefail
: "${ARM:?set ARM}"; : "${STAGE:?set STAGE=hds|m4}"
D="${MISTILL_DURABLE:?source slurm/site-explorer.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"; cd "$PROJ/repo"
NGPU=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
case "$STAGE" in hds) LPG="${LPG:-2}";; m4) LPG="${LPG:-3}";; *) echo "bad STAGE=$STAGE"; exit 2;; esac
T=$((NGPU * LPG))
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1); secs=0
if [ -n "$lim" ] && [ "$lim" != "UNLIMITED" ]; then d=0; [[ "$lim" == *-* ]] && { d=${lim%%-*}; lim=${lim#*-}; }
  IFS=: read -r a b c <<< "$lim"; [ -z "${c:-}" ] && { c=$b; b=$a; a=0; }; secs=$(( d*86400 + a*3600 + b*60 + c )); fi
export STOP_AFTER="${STOP_AFTER:-$(( secs > 3600 ? secs - 2400 : 0 ))}"
case "$STAGE" in
  hds) BODY=slurm/hd001_attribute.sbatch; export SRC_DATA="${SRC_DATA_HDS:-tr006k}" SRC_RUN="${SRC_RUN_HDS:-TR-007}" MODE=full LIMIT="${LIMIT:-0}"; unset SPLIT ;;
  m4)  BODY=slurm/hd001_knockin.sbatch;  export SRC_DATA=dtk SRC_RUN=TR-008 SPLIT="${SPLIT:-test}" LIMIT="${LIMIT:-0}" ;;
esac
ST="${ARM%%__*}"; SETSDIR="$D/artifacts/HD-S-$ARM"; CKPT=""
for R in DT-001 DT-000; do [ -f "$D/artifacts/$R/runs/$ARM/final/config.json" ] && { CKPT="$D/artifacts/$R/runs/$ARM/final"; break; }; done
case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
echo "[$(date -Is)] s8blown stage=$STAGE arm=$ARM gpus=$NGPU lanes/gpu=$LPG shards=$T stop_after=$STOP_AFTER visible=${CUDA_VISIBLE_DEVICES:-?} commit=${MISTILL_COMMIT:-?} on $(hostname) job $SLURM_JOB_ID"
[ -n "$CKPT" ] && [ -f "$CKPT/config.json" ] || { echo "[$ARM] no checkpoint"; exit 3; }
[ -f "$D/artifacts/$R/runs/$ARM/done" ] || { echo "[$ARM] no done marker in the run dir"; exit 3; }
if [ "$STAGE" = hds ]; then OUT="$(basename "$SETSDIR")"; XA=""
  [ -f "$SETSDIR/head_sets_contrast.json" ] && { echo "[$ARM] HD-S head sets exist -- nothing to do"; exit 0; }
else OUT="${PREFIX:-M6-}$ARM"; XA="--sets $SETSDIR/head_sets_contrast.json --no-attr --bins ${M4_BINS:-8,40}"
  [ -f "$SETSDIR/head_sets_contrast.json" ] || { echo "[$ARM] no head sets at $SETSDIR"; exit 4; }
fi
mkdir -p "$D/artifacts/$OUT"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv -l 120 > "$PROJ/slurmlogs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.nvsmi.log" 2>&1 &
NV=$!
pids=(); rc=0
for k in $(seq 0 $((T - 1))); do
  CUDA_VISIBLE_DEVICES=$((k % NGPU)) OUT_NAME="$OUT" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM EXTRA_ARGS="$XA" SHARD="$k/$T" \
    bash "$BODY" > "$PROJ/slurmlogs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.${ARM}.lane$k.log" 2>&1 & pids+=($!)
done
echo "[$(date -Is)] [$ARM] ckpt=$CKPT -> artifacts/$OUT ($T shards over $NGPU GPUs; extra: ${XA:-none})"
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
kill "$NV" 2>/dev/null
echo "[$(date -Is)] s8blown done rc=$rc"; exit $rc
