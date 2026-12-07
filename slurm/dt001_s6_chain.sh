#!/bin/bash
# DT-001 §6 on a cluster (Slurm): per arm, HD-S on its own checkpoint if missing, then M4 pass 2 WITHOUT
# pass 1 (--no-attr), the read side (M2 / M3) and, for LOCUS_ARMS, the locus pass (M5), every read on all
# notes of SPLIT (150 test notes). Each pass is one hd001_multilane.sbatch job (LANES shards on one GPU)
# followed by its readout; stages already complete are skipped, so re-running the chain resumes it.
#
#   source slurm/site-<aicr|explorer>.sh
#   ARMS="SmolLM3-3B__mech__s0 Qwen3-4B__vanilla__s1" LOCUS_ARMS="Qwen3-4B__vanilla__s1" bash slurm/dt001_s6_chain.sh
#
# PART / GRES default per site: Explorer gpu + gpu:h200:1 (one GPU per job; the multilane body keeps it
# busy), AICR rtx-batch + gpu:1. T is the per-job wall (default 06:00:00).
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D="$MISTILL_DURABLE"; cd "$MISTILL_ROOT/repo"
case "${MISTILL_SITE:-}" in
  explorer) P="${PART:-gpu}"; GR="${GRES:-gpu:h200:1}"; X=""; CP="${CPU_PART:-short}" ;;      # Explorer's CPU partition is `short`
  *)        P="${PART:-rtx-batch}"; GR="${GRES:-gpu:1}"; X="--exclude=${EXCLUDE:-a0009}"; CP="${CPU_PART:-cpu}" ;;
esac
# the readout bodies (*.aicr.sbatch) carry `#SBATCH --partition=cpu`; -p on the command line overrides it per site
RO="sbatch --parsable -p $CP"
T="${T:-06:00:00}"; LANES="${LANES:-3}"; PREFIX="${PREFIX:-M6-}"; SPLIT="${SPLIT:-test}"; LIMIT="${LIMIT:-0}"
STAGES="${STAGES:-hds m4 m2m3 m5}"; M4_BINS="${M4_BINS-8,40}"   # see lambda_dt001_chain.sh
export LANES SRC_DATA_HDS="${SRC_DATA_HDS:-tr006k}" SRC_RUN_HDS="${SRC_RUN_HDS:-TR-007}" MISTILL_COMMIT=$(git rev-parse --short HEAD)
n_split=$(awk -v s="$SPLIT" -F'"' '$0 ~ "\"split\": \""s"\"" {n++} END{print n+0}' "$D/data/mimic4/dtk/manifest.jsonl")
WANT=$n_split; [ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt "$WANT" ] && WANT=$LIMIT
want_stage () { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
count () { ls "$1"/*/"$2" 2>/dev/null | wc -l; }
SB="sbatch --parsable -p $P --gres=$GR $X --time=$T --cpus-per-task=${CPUS:-12} --mem=${MEM:-96G}"
dep () { [ -n "$1" ] && echo "--dependency=afterany:$1"; }

resolve () {
  local A="$1" ST="${1%%__*}"
  case "$A" in
    *__base) CKPT="$D/models/$ST"; SETSDIR="$D/artifacts/HD-S-$ST" ;;
    *) SETSDIR="$D/artifacts/HD-S-$A"; CKPT=""
       for R in DT-001 DT-000; do [ -f "$D/artifacts/$R/runs/$A/final/config.json" ] && { CKPT="$D/artifacts/$R/runs/$A/final"; break; }; done ;;
  esac
  case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
}

for A in ${ARMS:?set ARMS}; do
  resolve "$A"
  [ -n "$CKPT" ] && [ -f "$CKPT/config.json" ] || { echo "SKIP $A (no checkpoint under DT-001/runs or DT-000/runs)"; continue; }
  SETS="$SETSDIR/head_sets_contrast.json"; HDEP=""
  if [ ! -f "$SETS" ] && want_stage hds; then
    mkdir -p "$SETSDIR"
    j=$(OUT_NAME="$(basename "$SETSDIR")" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM SRC_DATA="$SRC_DATA_HDS" SRC_RUN="$SRC_RUN_HDS" \
        LIMIT=0 MODE=full EXTRA_ARGS="" BODY=slurm/hd001_attribute.sbatch $SB -J "hds_$A" slurm/hd001_multilane.sbatch | cut -d';' -f1)
    r=$(OUT_NAME="$(basename "$SETSDIR")" SRC_DATA="$SRC_DATA_HDS" $RO --dependency=afterany:$j -J "hdsr_$A" slurm/hd001_readout.aicr.sbatch | cut -d';' -f1)
    echo "$A: HD-S $j -> readout $r"; HDEP=$r
  fi
  OUT="$D/artifacts/$PREFIX$A"; mkdir -p "$OUT"
  COMMON=(OUT_NAME="$PREFIX$A" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM SRC_DATA=dtk SRC_RUN=TR-008 SPLIT="$SPLIT" LIMIT="$LIMIT")
  if want_stage m4; then
    if [ -s "$OUT/faithfulness2.json" ] && [ "$(count "$OUT" pass2.done)" -ge "$WANT" ]; then echo "$A: M4 done"; else
      j=""; [ "$(count "$OUT" pass2.done)" -lt "$WANT" ] && \
        j=$(env "${COMMON[@]}" EXTRA_ARGS="--sets $SETS --no-attr${M4_BINS:+ --bins $M4_BINS}" BODY=slurm/hd001_knockin.sbatch $SB $(dep "$HDEP") -J "m4_$A" slurm/hd001_multilane.sbatch | cut -d';' -f1)
      r=$(OUT_NAME="$PREFIX$A" WANT=$WANT $RO $(dep "${j:-$HDEP}") -J "m4r_$A" slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1)
      echo "$A: M4 ${j:-(pass 2 complete)} -> readout $r ($WANT notes)"
    fi
  fi
  if want_stage m2m3; then
    if [ -s "$OUT/readside.json" ] && [ "$(count "$OUT" read.done)" -ge "$WANT" ]; then echo "$A: M2M3 done"; else
      j=""; [ "$(count "$OUT" read.done)" -lt "$WANT" ] && \
        j=$(env "${COMMON[@]}" EXTRA_ARGS="--sets $SETS --split $SPLIT --no-attr" BODY=slurm/hd001_readside.sbatch $SB $(dep "$HDEP") -J "m2m3_$A" slurm/hd001_multilane.sbatch | cut -d';' -f1)
      r=$(OUT_NAME="$PREFIX$A" SETS="$SETS" WANT=$WANT $RO $(dep "${j:-$HDEP}") -J "m2m3r_$A" slurm/hd001_readside_readout.aicr.sbatch | cut -d';' -f1)
      echo "$A: M2M3 ${j:-(read side complete)} -> readout $r"
    fi
  fi
  if want_stage m5; then case " ${LOCUS_ARMS:-} " in *" $A "*)
    if [ -s "$OUT/locus.json" ] && [ "$(count "$OUT" locus.done)" -ge "$WANT" ]; then echo "$A: M5 done"; else
      j=""; [ "$(count "$OUT" locus.done)" -lt "$WANT" ] && \
        j=$(env "${COMMON[@]}" EXTRA_ARGS="--sets $SETS --split $SPLIT --no-attr" BODY=slurm/hd001_locus.sbatch $SB $(dep "$HDEP") -J "m5_$A" slurm/hd001_multilane.sbatch | cut -d';' -f1)
      r=$(OUT_NAME="$PREFIX$A" EXTRA_ARGS="--sets $SETS" $RO $(dep "${j:-$HDEP}") -J "m5r_$A" slurm/hd001_locus_readout.aicr.sbatch | cut -d';' -f1)
      echo "$A: M5 ${j:-(locus complete)} -> readout $r"
    fi ;; esac
  fi
done
