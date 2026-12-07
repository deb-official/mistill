#!/bin/bash
# M4 causal recovery (DT-000 §0.3): HD-001's necessity + knock-in bins run on each arm with
# THAT ARM'S OWN global top-8/40, on 20 test notes. The head sets come from HD-S-<arm>/
# (base students: hds_chain.sh; trained arms: hds_trained_chain.sh), so --sets is passed
# explicitly because --out is a fresh M4 dir rather than the attribution dir.
#
#   source slurm/site-aicr.sh && bash slurm/m4_chain.sh
#   ARMS="Qwen3-4B:base" bash slurm/m4_chain.sh
# Each entry is <student>:<arm>; "base" evaluates the undistilled model.
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D="$MISTILL_DURABLE"
P="${PART:-rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=8 --mem=96G"; LANES="${LANES:-2}"
export SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT="${LIMIT:-20}" MISTILL_COMMIT=$(git rev-parse --short HEAD)
DEFAULT="Qwen3-4B:base Qwen3-4B:vanilla__s0 Qwen3-4B:feature_kd__s0 SmolLM3-3B:base SmolLM3-3B:vanilla__s0 SmolLM3-3B:feature_kd__s0"
for E in ${ARMS:-$DEFAULT}; do
  ST="${E%%:*}"; ARM="${E##*:}"
  if [ "$ARM" = base ]; then MP="$D/models/$ST"; SETS="$D/artifacts/HD-S-$ST"; TAG="${ST}__base"
  else MP="$D/artifacts/DT-000/runs/${ST}__${ARM}/final"; SETS="$D/artifacts/HD-S-${ST}__${ARM}"; TAG="${ST}__${ARM}"
       [ -f "$D/artifacts/DT-001/runs/${ST}__${ARM}/final/config.json" ] && MP="$D/artifacts/DT-001/runs/${ST}__${ARM}/final"; fi   # DT-001 arms
  [ -f "$MP/config.json" ]                   || { echo "SKIP $TAG (no checkpoint)"; continue; }
  [ -f "$SETS/head_sets_contrast.json" ]     || { echo "SKIP $TAG (no head sets yet in $(basename $SETS))"; continue; }
  case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  export OUT_NAME="M4-$TAG" MODEL_NAME="$MP" YARN_FACTOR=$YF EVENT_MODE=$EM \
         EXTRA_ARGS="--sets $SETS/head_sets_contrast.json"
  [ -f "$D/artifacts/$OUT_NAME/faithfulness2.json" ] && { echo "SKIP $TAG (already done)"; continue; }
  mkdir -p "$D/artifacts/$OUT_NAME"
  # knockin_bins.py is HD-001 PASS 2: it enumerates notes from pass-1 attr.npz inside --out, so
  # attribution must run first into the same dir or it silently processes 0 notes and the
  # readout still writes a faithfulness2.json that looks like success.
  aids=""
  for i in $(seq 0 $((LANES - 1))); do
    # EXTRA_ARGS carries --sets, which only pass 2 understands: attribute_heads.py rejects it.
    j=$(SHARD=$i/$LANES MODE=full EXTRA_ARGS="" sbatch -p $P $G --time="${T_ATTR:-04:00:00}" -J "m4p1_$TAG" --parsable slurm/hd001_attribute.sbatch | cut -d';' -f1); aids="$aids:$j"
  done
  ids=""
  for i in $(seq 0 $((LANES - 1))); do
    j=$(SHARD=$i/$LANES sbatch -p $P $G --time="${T_KI:-06:00:00}" -J "m4_$TAG" --dependency=afterany:${aids#:} --parsable slurm/hd001_knockin.sbatch | cut -d';' -f1); ids="$ids:$j"
  done
  R=$(sbatch --parsable --dependency=afterany:${ids#:} -J "m4r_$TAG" slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1)
  echo "$TAG: pass1 ${aids#:} -> knockin ${ids#:} -> readout $R (artifacts/$OUT_NAME)"
done
