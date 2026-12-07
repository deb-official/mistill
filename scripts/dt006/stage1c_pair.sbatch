#!/bin/bash
#SBATCH --job-name=s1cown
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=220G
#SBATCH --time=14:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 Stage 1c (2026-11-09): COPY of scripts/dt006/s8b_ownheads_pair.sbatch (Stage 1b) for the other-family candidates; the one
# change is the per-student YaRN / event mode, taken from scripts/dt006/stage1c_cands.sh (Falcon3: YaRN 2.0). Stage 1b's text follows:
# DT-006 Stage 1b (2026-11-08): the own-heads chain on the 8B arms. One job, one or two arms, ONE GPU PER ARM
# (CUDA_VISIBLE_DEVICES pinned to the job's relative index), LANES shards of BODY per arm -- the layout of
# slurm/dt001_s6_chain.sh + slurm/hd001_multilane.sbatch folded into one job, so that the seven 8B models fit
# Explorer's multigpu QOS (4 running jobs, 8 GPUs per user) in one wave. The bodies, readers and every flag are
# the paper's (DT-001 §6): HD-S = slurm/hd001_attribute.sbatch on the 100 ranking traces (tr006k / TR-007);
# M4 = slurm/hd001_knockin.sbatch, --no-attr, bins 8,40, on the 150 test notes (dtk / TR-008, SPLIT=test).
#   STAGE=hds|m4  ARMS="A [B]"   (<student>__base = the undistilled model; its HD-S must already exist)
# Resumable per note (attr.npz / pass2.done); STOP_AFTER from the job's own wall so a lane pauses on a note boundary.
set -uo pipefail
: "${ARMS:?set ARMS}"; : "${STAGE:?set STAGE=hds|m4}"; LANES="${LANES:-3}"
D="${MISTILL_DURABLE:?source slurm/site-explorer.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"; cd "$PROJ/repo"; source scripts/dt006/stage1c_cands.sh
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1); secs=0
if [ -n "$lim" ] && [ "$lim" != "UNLIMITED" ]; then d=0; [[ "$lim" == *-* ]] && { d=${lim%%-*}; lim=${lim#*-}; }
  IFS=: read -r a b c <<< "$lim"; [ -z "${c:-}" ] && { c=$b; b=$a; a=0; }; secs=$(( d*86400 + a*3600 + b*60 + c )); fi
export STOP_AFTER="${STOP_AFTER:-$(( secs > 3600 ? secs - 2400 : 0 ))}"
case "$STAGE" in
  hds) BODY=slurm/hd001_attribute.sbatch; export SRC_DATA="${SRC_DATA_HDS:-tr006k}" SRC_RUN="${SRC_RUN_HDS:-TR-007}" MODE=full LIMIT="${LIMIT:-0}"; unset SPLIT ;;
  m4)  BODY=slurm/hd001_knockin.sbatch;  export SRC_DATA=dtk SRC_RUN=TR-008 SPLIT="${SPLIT:-test}" LIMIT="${LIMIT:-0}" ;;
  *)   echo "bad STAGE=$STAGE"; exit 2 ;;
esac
echo "[$(date -Is)] s1cown stage=$STAGE arms=[$ARMS] lanes=$LANES stop_after=$STOP_AFTER visible=${CUDA_VISIBLE_DEVICES:-?} commit=${MISTILL_COMMIT:-?} on $(hostname) job $SLURM_JOB_ID"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv -l 120 > "$PROJ/slurmlogs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.nvsmi.log" 2>&1 &
NV=$!
pids=(); rc=0; g=0
for A in $ARMS; do
  ST="${A%%__*}"
  case "$A" in
    *__base) CKPT="$D/models/$ST"; SETSDIR="$D/artifacts/HD-S-$ST" ;;
    *) SETSDIR="$D/artifacts/HD-S-$A"; CKPT=""
       for R in DT-001 DT-000; do [ -f "$D/artifacts/$R/runs/$A/final/config.json" ] && { CKPT="$D/artifacts/$R/runs/$A/final"; break; }; done ;;
  esac
  s1c_flags "$ST" || { rc=2; g=$((g+1)); continue; }
  if [ -z "$CKPT" ] || [ ! -f "$CKPT/config.json" ]; then echo "[$A] no checkpoint -- skipped"; rc=3; g=$((g+1)); continue; fi
  if [ "$STAGE" = hds ]; then
    OUT="$(basename "$SETSDIR")"; XA=""
    [ -f "$SETSDIR/head_sets_contrast.json" ] && { echo "[$A] HD-S head sets exist -- skipped"; g=$((g+1)); continue; }
  else
    OUT="${PREFIX:-M6-}$A"; XA="--sets $SETSDIR/head_sets_contrast.json --no-attr --bins ${M4_BINS:-8,40}"
    [ -f "$SETSDIR/head_sets_contrast.json" ] || { echo "[$A] no head sets at $SETSDIR -- skipped"; rc=4; g=$((g+1)); continue; }
  fi
  mkdir -p "$D/artifacts/$OUT"
  for i in $(seq 0 $((LANES - 1))); do
    CUDA_VISIBLE_DEVICES=$g OUT_NAME="$OUT" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM EXTRA_ARGS="$XA" SHARD="$i/$LANES" \
      bash "$BODY" > "$PROJ/slurmlogs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.${A}.lane$i.log" 2>&1 & pids+=($!)
  done
  echo "[$(date -Is)] [$A] gpu $g ckpt=$CKPT -> artifacts/$OUT ($LANES lanes; extra: ${XA:-none})"; g=$((g+1))
done
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
kill "$NV" 2>/dev/null
echo "[$(date -Is)] s1cown done rc=$rc"; exit $rc
