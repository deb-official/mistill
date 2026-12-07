#!/bin/bash
# dt002_targets.sh [logit|mech|both] -- Stage 1c target passes for the second teacher (PLAN/DT-002-QWQ.md §6.2): the logit
# targets (slurm/dt_targets.sbatch) and the event-level mech targets (slurm/dt_targets_mech.sbatch) of every trainable
# TR-009 note through models/QwQ-32B-dt002 (D8) with HD-QWQ's pools (D1), char-mode events (D4), YaRN x4; outputs
# artifacts/DT-002/targets_dtk and targets_mech_dtk. Partition from P_TGT (default b200-devel: the fp32 top-32 log-softmax
# and the worst mech notes exceed the RTX's 95 GiB, PLAN §4); SHARDS lanes per pass (each resumable; STOP_AFTER under the
# 4-h cap). Gates: NORMALIZED.json present and the model dir's template trimmed.
#   source slurm/site-aicr.sh && bash scripts/dt002/dt002_targets.sh both
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; D=$MISTILL_DURABLE
W="${1:-both}"; P="${P_TGT:---partition=b200-devel --gres=gpu:1}"; SHARDS="${SHARDS:-2}"; T="${T_TGT:-04:00:00}"
[ -f "$D/artifacts/${SRC_RUN:-TR-009}/NORMALIZED.json" ] || { echo "FATAL: $D/artifacts/${SRC_RUN:-TR-009}/NORMALIZED.json missing (run tr009_normalize.py first)"; exit 1; }
grep -q "_dt002_note" "$D/models/QwQ-32B-dt002/tokenizer_config.json" || { echo "FATAL: models/QwQ-32B-dt002 is not the trimmed-template dir"; exit 1; }
export MODEL_NAME=QwQ-32B-dt002 SRC_DATA="${SRC_DATA:-dtk}" SRC_RUN="${SRC_RUN:-TR-009}" OUT_NAME="${OUT_NAME:-DT-002}" YARN_FACTOR=4.0 STOP_AFTER="${STOP_AFTER:-13500}"
export HD_RUN="${HD_RUN:-REBUTTAL/S2-C/HD-QWQ}" LOCUS_HD="${LOCUS_HD:-REBUTTAL/S2-C/HD-QWQ}" TGT_SUFFIX="${TGT_SUFFIX:-}" SPLIT="${SPLIT:-train}" K=40 TAU_SCALE=1.0 WINDOW=8 EVENT_MODE=char
# D1' (PLAN §6.3): HD_RUN=HD-QWQ-short TGT_SUFFIX=_short bash scripts/dt002/dt002_targets.sh mech   -> targets_mech_dtk_short (P1 window pool stays HD-QWQ's)
for i in $(seq 0 $((SHARDS - 1))); do
  if [ "$W" = logit ] || [ "$W" = both ]; then SHARD=$i/$SHARDS sbatch $P --time="$T" -J "dt2tgt$i" --mem=160G slurm/dt_targets.sbatch; fi
  if [ "$W" = mech ]  || [ "$W" = both ]; then SHARD=$i/$SHARDS sbatch $P --time="$T" -J "dt2mech$i" --mem=160G slurm/dt_targets_mech.sbatch; fi
done
echo "submitted ($W, $SHARDS shards, $P; HD_RUN=$HD_RUN suffix=${TGT_SUFFIX:-none}); outputs $D/artifacts/$OUT_NAME/targets_${SRC_DATA} and targets_mech_${SRC_DATA}${TGT_SUFFIX}; then: python scripts/dt002/check_targets_self.py --targets $D/artifacts/$OUT_NAME/targets_mech_${SRC_DATA} --logit-targets $D/artifacts/$OUT_NAME/targets_${SRC_DATA}"
