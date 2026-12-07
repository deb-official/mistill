#!/bin/bash
# Student-side head sets (DT-000 §0.4, w^S): HD-001's attribution pass run on each BASE student,
# teacher-forced on the 100 validation traces (TR-007, shortlist prompts), then the contrast
# readout. Fixed for the whole run (stationary objective, disclosed). Same job files as HD-002
# with MODEL_NAME / YARN_FACTOR / EVENT_MODE per student; output artifacts/HD-S-<student>/.
#
#   source slurm/site-aicr.sh && bash slurm/hds_chain.sh            # both students
#   STUDENTS="Qwen3-4B" bash slurm/hds_chain.sh
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh}"
P="${PART:-rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=4 --exclude=${EXCLUDE:-a0009}"; LANES="${LANES:-2}"
export SRC_DATA=tr006k SRC_RUN=TR-007 MISTILL_COMMIT=$(git rev-parse --short HEAD)
for S in ${STUDENTS:-Qwen3-4B SmolLM3-3B}; do
  case "$S" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  export OUT_NAME="HD-S-$S" MODEL_NAME="$S" YARN_FACTOR=$YF EVENT_MODE=$EM
  mkdir -p "$MISTILL_DURABLE/artifacts/$OUT_NAME"
  ids=""
  for i in $(seq 0 $((LANES - 1))); do
    j=$(SHARD=$i/$LANES sbatch -p $P $G --time="${T_ATTR:-04:00:00}" -J "hds_$S" --parsable slurm/hd001_attribute.sbatch | cut -d';' -f1); ids="$ids:$j"
  done
  R=$(sbatch --parsable --dependency=afterany:${ids#:} slurm/hd001_readout.aicr.sbatch | cut -d';' -f1)
  echo "$S: attribution ${ids#:} -> readout $R (artifacts/$OUT_NAME)"
done
