#!/bin/bash
# dt002_hdqwq_short.sh -- add-on D1' (PLAN/DT-002-QWQ.md §6.3): QwQ-32B's head ranking on the TRAINING distribution — the
# HD-001 attribution pass through models/QwQ-32B-dt002 (D8) on TR-009v (the 100 shortlist validation notes, QwQ's own
# traces, char events, YaRN x4), then the contrast readout -> artifacts/HD-QWQ-short/head_sets_contrast.json. On
# Explorer: SHARDS single-H200 jobs (the 32B model + a 45k-token capture fit one 141 GB card; separate jobs, so a lane
# that finishes early idles no GPU of a running job) and the readout after all of them. Resumable per note.
#   source slurm/site-explorer.sh && bash scripts/dt002/dt002_hdqwq_short.sh          # SHARDS=4 LIMIT=0
#   STAGE=readout bash scripts/dt002/dt002_hdqwq_short.sh                              # just the readout
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; D=$MISTILL_DURABLE
export MODEL_NAME="${MODEL_NAME:-QwQ-32B-dt002}" SRC_DATA="${SRC_DATA:-tr006k}" SRC_RUN="${SRC_RUN:-TR-009v}" OUT_NAME="${OUT_NAME:-HD-QWQ-short}"
export YARN_FACTOR="${YARN_FACTOR:-4.0}" EVENT_MODE=char MODE=full LIMIT="${LIMIT:-0}" STOP_AFTER="${STOP_AFTER:-27000}" MISTILL_COMMIT=$(git rev-parse --short HEAD)
[ -f "$D/artifacts/$SRC_RUN/NORMALIZED.json" ] || { echo "FATAL: $SRC_RUN not normalized (D8)"; exit 1; }
grep -q _dt002_note "$D/models/$MODEL_NAME/tokenizer_config.json" || { echo "FATAL: $MODEL_NAME is not the trimmed-template dir"; exit 1; }
P="${P_HD:---partition=multigpu --gres=gpu:h200:1 --cpus-per-task=8 --mem=160G}"; SHARDS="${SHARDS:-4}"; T="${T_HD:-08:00:00}"
PC="${P_CPU:-$( [ "${MISTILL_SITE:-}" = explorer ] && echo "--partition=short" || echo "--partition=cpu" ) --cpus-per-task=4 --mem=24G}"   # the readout is a CPU step
mkdir -p "$D/artifacts/$OUT_NAME"
if [ "${STAGE:-attr}" = attr ]; then
  ids=""
  for i in $(seq 0 $((SHARDS - 1))); do
    j=$(SHARD=$i/$SHARDS sbatch --parsable $P --time="$T" -J "hdqwqS$i" slurm/hd001_attribute.sbatch | cut -d';' -f1); ids="$ids:$j"
  done
  R=$(sbatch --parsable $PC --time=01:00:00 --dependency=afterany:${ids#:} -J hdqwqS_read slurm/hd001_readout.aicr.sbatch | cut -d';' -f1)
  echo "$OUT_NAME: attribution ${ids#:} -> readout $R (artifacts/$OUT_NAME; readout needs 100/100 attr.npz)"
else
  sbatch $PC --time=01:00:00 -J hdqwqS_read slurm/hd001_readout.aicr.sbatch
fi
