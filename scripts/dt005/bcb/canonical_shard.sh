#!/bin/bash
# DT-005 Stage A (programming), step 2: one shard (i of n) of the canonical check, round r1 then r2, each round a fresh
# container instance with its own fresh node-local /tmp (SANDBOX_WORK=/tmp/$USER/dt005bcb.<job>.<round>.s<i>, removed after). Run in `srun -p cpu -c 8` per shard.
set -uo pipefail
S=$HOME/dt005/bcb; RUN=${RUN:?}; I=$1; N=$2; W=${WORKERS:-6}
grep -q PREP_DONE "$RUN/prep.log" || { echo "prep not done"; exit 2; }
for R in r1 r2; do
  WK=/tmp/$USER/dt005bcb.${SLURM_JOB_ID:-x}.${R}.s$I
  t=$(date +%s); SANDBOX_WORK="$WK" bash "$S/sandbox.sh" "$RUN" python /sandbox/run_canonical.py --out "results_$R.s$I.jsonl" --workers "$W" --shard "$I/$N"
  rc=$?; rm -rf "$WK" 2>/dev/null; echo "{\"round\": \"$R\", \"shard\": \"$I/$N\", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - t )), \"workers\": $W, \"cpus\": ${SLURM_CPUS_PER_TASK:-0}, \"host\": \"$(hostname)\", \"job\": \"${SLURM_JOB_ID:-}\"}" >> "$RUN/timing.jsonl"
done
echo "[$(date -Is)] SHARD_DONE $I/$N"
