#!/bin/bash
# DT-005 Stage A (programming), step 1 of the sharded canonical check: the run directory, the sandbox inputs, the containment
# probe (ABORT if /work or /home is visible inside), the API inventory. Run in one `srun -p cpu -c 8`.
set -uo pipefail
D=${AICR_DURABLE}; S=$HOME/dt005/bcb; RUN=${RUN:?}
mkdir -p "$RUN"; echo "[$(date -Is)] prep on $(hostname) run=$RUN"
"$D/envs/mistill/bin/python" -I "$S/sandbox_inputs.py" "$D/data/bigcodebench" "$RUN" || exit 2
cp "$S/run_canonical.py" "$S/api_inventory.py" "$S/probe_image.py" "$RUN/"
bash "$S/sandbox.sh" "$RUN" python /sandbox/probe_image.py > "$RUN/probe.txt" 2>&1; echo "probe rc=$?"
grep -E "^(python|visible\?|invisible|bigcodebench)" "$RUN/probe.txt"
# /work, /scratch, /projects must be invisible; the home may exist only as the contained EMPTY directory
if grep -q "^visible? /work" "$RUN/probe.txt" || grep -q "^visible? /scratch" "$RUN/probe.txt" || grep -q "^visible? /projects" "$RUN/probe.txt" \
   || grep -E -q "^visible\? /home \[.+\]" "$RUN/probe.txt" || ! grep -q "^invisible /work" "$RUN/probe.txt"; then
  echo "SANDBOX NOT CONTAINED -- aborting before any task code runs"; exit 3
fi
t=$(date +%s); bash "$S/sandbox.sh" "$RUN" python /sandbox/api_inventory.py; echo "inventory rc=$? $(( $(date +%s) - t ))s"
# the NLTK resources the tasks name (nltk.download / nltk.corpus in prompts, solutions, tests), fetched by the image's own nltk
# with DNS on, into /sandbox/nltk_data (data only; no task code runs here)
SANDBOX_DNS=1 bash "$S/sandbox.sh" "$RUN" python -c "import nltk; [print(r, nltk.download(r, download_dir='/sandbox/nltk_data', quiet=True)) for r in ('stopwords', 'punkt', 'vader_lexicon', 'words', 'averaged_perceptron_tagger')]"
echo "nltk rc=$?"; ls "$RUN/nltk_data"/*
echo "[$(date -Is)] PREP_DONE"
