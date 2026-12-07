#!/bin/bash
# dt002_hds_base.sh -- the base student's head pool on the second teacher's validation traces (PLAN/DT-002-QWQ.md Stage
# 1c; D5): HD-001's attribution pass on Qwen3-4B teacher-forced on TR-009v (tr006k shortlist prompts, QwQ's events in
# char mode, YaRN x2), then the contrast readout -> artifacts/HD-S-Qwen3-4B-qwq/head_sets_contrast.json (the student
# pool w^S of the mech_qwq arm). Copy of slurm/hds_chain.sh with the sources from the environment.
#   source slurm/site-aicr.sh && bash scripts/dt002/dt002_hds_base.sh
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh}"
P="${PART:-rtx-devel}"; G="--gres=gpu:1 --cpus-per-task=4 --exclude=${EXCLUDE:-a0009}"; LANES="${LANES:-2}"
export SRC_DATA="${SRC_DATA:-tr006k}" SRC_RUN="${SRC_RUN:-TR-009v}" MISTILL_COMMIT=$(git rev-parse --short HEAD)
[ -f "$MISTILL_DURABLE/artifacts/$SRC_RUN/NORMALIZED.json" ] || { echo "FATAL: $SRC_RUN not normalized"; exit 1; }
S="${STUDENT:-Qwen3-4B}"
export OUT_NAME="${OUT_NAME:-HD-S-$S-qwq}" MODEL_NAME="$S" YARN_FACTOR="${YARN_FACTOR:-2.0}" EVENT_MODE=char STOP_AFTER="${STOP_AFTER:-13500}"
mkdir -p "$MISTILL_DURABLE/artifacts/$OUT_NAME"
ids=""
for i in $(seq 0 $((LANES - 1))); do
  j=$(SHARD=$i/$LANES sbatch -p $P $G --time="${T_ATTR:-04:00:00}" -J "hdsq_$S" --parsable slurm/hd001_attribute.sbatch | cut -d';' -f1); ids="$ids:$j"
done
R=$(sbatch --parsable --dependency=afterany:${ids#:} slurm/hd001_readout.aicr.sbatch | cut -d';' -f1)
echo "$S on $SRC_RUN: attribution ${ids#:} -> readout $R (artifacts/$OUT_NAME)"
