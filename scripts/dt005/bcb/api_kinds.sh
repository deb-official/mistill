#!/bin/bash
# DT-005 (record §6.5): the attribute kinds for bigcodebench_tci_r1, ON AICR inside `srun -p cpu` / sbatch -p cpu: a fresh run dir,
# the containment probe (ABORT before anything is imported if /work, /scratch, /projects or the host home is visible inside), then
# api_kinds.py inside the official image (imports and getattr only). Writes $D/data/bigcodebench/api_kinds.json (+ the scripts'
# sha256) and copies it beside api_inventory.json in every rendered batch dir (screen/*), which bigcodebench_tci_r1 reads.
set -uo pipefail
D=${AICR_DURABLE}; S=$D/repo/scripts/dt005/bcb; B=$D/data/bigcodebench
RUN=/scratch/$USER/dt005_bcb_runs/api_kinds_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"
cp "$B/api_inventory.json" "$S/api_kinds.py" "$S/probe_image.py" "$RUN/" || { echo "staging the run dir failed"; exit 2; }
bash "$S/sandbox.sh" "$RUN" python /sandbox/probe_image.py > "$RUN/probe.txt" 2>&1
if grep -q "^visible? /work" "$RUN/probe.txt" || grep -q "^visible? /scratch" "$RUN/probe.txt" || grep -q "^visible? /projects" "$RUN/probe.txt" \
   || grep -E -q "^visible\? /home \[.+\]" "$RUN/probe.txt" || ! grep -q "^invisible /work" "$RUN/probe.txt"; then
  echo "SANDBOX NOT CONTAINED -- aborting before anything is imported"; exit 3
fi
echo "containment probe OK"
t=$(date +%s); bash "$S/sandbox.sh" "$RUN" python /sandbox/api_kinds.py; rc=$?; echo "api_kinds rc=$rc $(( $(date +%s) - t ))s"
[ $rc -eq 0 ] && [ -s "$RUN/api_kinds.json" ] || exit 4
cp "$RUN/api_kinds.json" "$B/api_kinds.json"
(cd "$S" && sha256sum api_kinds.py api_kinds.sh sandbox.sh probe_image.py) > "$B/api_kinds.SCRIPTS.sha256"
for d in "$B"/screen/*/; do [ -f "$d/api_inventory.json" ] && cp "$B/api_kinds.json" "$d/api_kinds.json" && echo "copied to $d"; done
sha256sum "$B/api_kinds.json"; echo "API_KINDS_DONE $RUN"
