#!/bin/bash
# exec_runs.sh -- exec_screen.sh for any set of run dirs (the reassessment, record §4.9 (a)), ON AICR inside `srun -p cpu -c 8`: the same
# sandbox, containment probe (ABORT before any model code runs if /work, /scratch, /projects or the host home is visible inside), the
# official checker and limits; each run's records + EXEC.json are merged; the raw results go to <first run's parent>/EXEC_RESULTS_<label>.jsonl.
# Usage: exec_runs.sh <label> <run dir> [<run dir> ...]
set -uo pipefail
D=${AICR_DURABLE}; S=$D/repo/scripts/dt005/bcb; LABEL="${1:?label}"; shift; [ $# -ge 1 ] || { echo "no run dirs"; exit 2; }
RUN=/scratch/$USER/dt005_bcb_runs/gen_${LABEL}_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"
CAN=/scratch/$USER/dt005_bcb_runs/canonical_20261027
cp -r "$CAN/nltk_data" "$RUN/" && cp "$S/run_canonical.py" "$S/run_generated.py" "$S/probe_image.py" "$RUN/" || { echo "staging the run dir failed"; exit 2; }
bash "$S/sandbox.sh" "$RUN" python /sandbox/probe_image.py > "$RUN/probe.txt" 2>&1
if grep -q "^visible? /work" "$RUN/probe.txt" || grep -q "^visible? /scratch" "$RUN/probe.txt" || grep -q "^visible? /projects" "$RUN/probe.txt" \
   || grep -E -q "^visible\? /home \[.+\]" "$RUN/probe.txt" || ! grep -q "^invisible /work" "$RUN/probe.txt"; then
  echo "SANDBOX NOT CONTAINED -- aborting before any model code runs"; exit 3
fi
echo "containment probe OK"
"$D/envs/mistill/bin/python" "$S/exec_generated.py" prep --runs "$@" --bcb "$D/data/bigcodebench" --run "$RUN" || exit 2
WK=/tmp/$USER/dt005bcb.${SLURM_JOB_ID:-x}.gen_$LABEL
t=$(date +%s); SANDBOX_WORK="$WK" bash "$S/sandbox.sh" "$RUN" python /sandbox/run_generated.py --out results_gen.jsonl --workers "${WORKERS:-6}"; rc=$?
rm -rf "$WK" 2>/dev/null; echo "run_generated rc=$rc $(( $(date +%s) - t ))s"
"$D/envs/mistill/bin/python" "$S/exec_generated.py" merge --runs "$@" --run "$RUN"
cp "$RUN/results_gen.jsonl" "$(dirname "$1")/EXEC_RESULTS_$LABEL.jsonl"; echo "EXEC_RUNS_DONE $RUN"
