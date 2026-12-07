#!/bin/bash
# DT-007 Stage F (PLAN/DT-007-EXPLAIN.md §7b): submit one student's passes, one job per arm, after its lock exists and checks.
#   source slurm/site-aicr.sh && bash scripts/dt007/stage_f_submit.sh <student>      (PART, NICE, T_JOB optional)
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; ST="${1:?student}"; cd "$D/repo" || exit 3
source scripts/dt007/stage_f_arms.sh; f_arms "$ST" || exit 2
LOCK="$A/DT-007/F/LOCK_$ST.json"; [ -s "$LOCK" ] || { echo "no lock $LOCK: not submitting (run lock_f.sh first)"; exit 2; }
export MISTILL_COMMIT=$(git rev-parse --short HEAD)
for arm in $F_ARMS; do
  [ -e "$A/DT-007/F/B2/$arm/mdace/DONE" ] && { echo "$arm: DONE already"; continue; }
  j=$(ARMS="$arm" sbatch --parsable -p "${PART:-rtx-devel,rtx-batch}" --nice="${NICE:-5}" --time="${T_JOB:-01:15:00}" -J "dt007F_$arm" --export=ALL scripts/dt007/mdace_f.sbatch | cut -d';' -f1)
  echo "$arm: pass $j (commit $MISTILL_COMMIT; $(date -Is))"
done
