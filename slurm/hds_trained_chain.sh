#!/bin/bash
# Student-side head sets on TRAINED checkpoints (w^S per arm), the prerequisite for M4 causal
# recovery (DT-000 §0.3) and for M2/M3 in DT-001. Same attribution pass as hds_chain.sh, but
# MODEL_NAME is the arm's final/ rather than a base model name -- hd001_attribute.sbatch takes
# either (absolute path passes through). Output artifacts/HD-S-<run name>/.
#
#   source slurm/site-aicr.sh && bash slurm/hds_trained_chain.sh
#   ARMS="Qwen3-4B__vanilla__s0" bash slurm/hds_trained_chain.sh
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
P="${PART:-rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=4"; LANES="${LANES:-2}"
export SRC_DATA=tr006k SRC_RUN=TR-007 MISTILL_COMMIT=$(git rev-parse --short HEAD)
DEFAULT_ARMS="Qwen3-4B__vanilla__s0 Qwen3-4B__feature_kd__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__feature_kd__s0"
for A in ${ARMS:-$DEFAULT_ARMS}; do
  CKPT="$MISTILL_DURABLE/artifacts/DT-000/runs/$A/final"
  [ -f "$CKPT/config.json" ] || { echo "SKIP $A (no final/)"; continue; }
  case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  export OUT_NAME="HD-S-$A" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM
  [ -f "$MISTILL_DURABLE/artifacts/$OUT_NAME/head_sets_contrast.json" ] && { echo "SKIP $A (already done)"; continue; }
  mkdir -p "$MISTILL_DURABLE/artifacts/$OUT_NAME"
  ids=""
  for i in $(seq 0 $((LANES - 1))); do
    j=$(SHARD=$i/$LANES sbatch -p $P $G --time="${T_ATTR:-04:00:00}" -J "hdst_$A" --parsable slurm/hd001_attribute.sbatch | cut -d';' -f1); ids="$ids:$j"
  done
  R=$(sbatch --parsable --dependency=afterany:${ids#:} -J "hdstr_$A" slurm/hd001_readout.aicr.sbatch | cut -d';' -f1)
  echo "$A: attribution ${ids#:} -> readout $R (artifacts/$OUT_NAME)"
done
