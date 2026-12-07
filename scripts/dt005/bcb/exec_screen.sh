#!/bin/bash
# DT-005 programming screen, ON AICR inside `srun -p cpu -c 8`: execute the teacher's and the untrained student's final programs of one
# batch in the sandbox and merge the results into their records. Steps: a fresh run dir under /scratch (the canonical run's NLTK data
# copied, never re-downloaded), the containment probe (ABORT if /work, /scratch, /projects or the host home is visible inside -- no
# model code runs before it passes), exec_generated.py prep (host side, static), run_generated.py inside the image (network off, the
# official checker and limits), exec_generated.py merge (records + EXEC.json). Usage: exec_screen.sh <artifacts task dir> <tag>
set -uo pipefail
D=${AICR_DURABLE}; S=$D/repo/scripts/dt005/bcb; T="${1:?artifacts/DT-005/bigcodebench}"; TAG="${2:?tag}"
RUN=/scratch/$USER/dt005_bcb_runs/gen_${TAG}_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"
CAN=/scratch/$USER/dt005_bcb_runs/canonical_20261027
cp -r "$CAN/nltk_data" "$RUN/" && cp "$S/run_canonical.py" "$S/run_generated.py" "$S/probe_image.py" "$RUN/" || { echo "staging the run dir failed"; exit 2; }
bash "$S/sandbox.sh" "$RUN" python /sandbox/probe_image.py > "$RUN/probe.txt" 2>&1
if grep -q "^visible? /work" "$RUN/probe.txt" || grep -q "^visible? /scratch" "$RUN/probe.txt" || grep -q "^visible? /projects" "$RUN/probe.txt" \
   || grep -E -q "^visible\? /home \[.+\]" "$RUN/probe.txt" || ! grep -q "^invisible /work" "$RUN/probe.txt"; then
  echo "SANDBOX NOT CONTAINED -- aborting before any model code runs"; exit 3
fi
echo "containment probe OK"
"$D/envs/mistill/bin/python" "$S/exec_generated.py" prep --runs "$T/TR-$TAG" "$T/ST-$TAG" --bcb "$D/data/bigcodebench" --run "$RUN" || exit 2
WK=/tmp/$USER/dt005bcb.${SLURM_JOB_ID:-x}.gen_$TAG
t=$(date +%s); SANDBOX_WORK="$WK" bash "$S/sandbox.sh" "$RUN" python /sandbox/run_generated.py --out results_gen.jsonl --workers "${WORKERS:-6}"; rc=$?
rm -rf "$WK" 2>/dev/null; echo "run_generated rc=$rc $(( $(date +%s) - t ))s"
"$D/envs/mistill/bin/python" "$S/exec_generated.py" merge --runs "$T/TR-$TAG" "$T/ST-$TAG" --run "$RUN"
cp "$RUN/results_gen.jsonl" "$T/EXEC_RESULTS_$TAG.jsonl"; echo "EXEC_SCREEN_DONE $RUN"
