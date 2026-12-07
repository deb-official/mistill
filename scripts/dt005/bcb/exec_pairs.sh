#!/bin/bash
# DT-005 programming screen, ON AICR inside `srun -p cpu -c 4`: validate the requirement-change pairs in the sandbox (containment probe first).
set -uo pipefail
D=${AICR_DURABLE}; S=$D/repo/scripts/dt005/bcb; P="${1:?pairs dir}"
RUN=/scratch/$USER/dt005_bcb_runs/pairs_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"
cp -r /scratch/$USER/dt005_bcb_runs/canonical_20261027/nltk_data "$RUN/" && cp "$S/run_canonical.py" "$S/run_pairs.py" "$S/probe_image.py" "$P/pairs.json" "$RUN/" || exit 2
bash "$S/sandbox.sh" "$RUN" python /sandbox/probe_image.py > "$RUN/probe.txt" 2>&1
if grep -q "^visible? /work" "$RUN/probe.txt" || grep -q "^visible? /scratch" "$RUN/probe.txt" || grep -q "^visible? /projects" "$RUN/probe.txt" \
   || grep -E -q "^visible\? /home \[.+\]" "$RUN/probe.txt" || ! grep -q "^invisible /work" "$RUN/probe.txt"; then echo "SANDBOX NOT CONTAINED"; exit 3; fi
WK=/tmp/$USER/dt005bcb.${SLURM_JOB_ID:-x}.pairs; SANDBOX_WORK="$WK" bash "$S/sandbox.sh" "$RUN" python /sandbox/run_pairs.py; rm -rf "$WK"
cp "$RUN/pair_results.jsonl" "$P/"; echo "EXEC_PAIRS_DONE $RUN"
