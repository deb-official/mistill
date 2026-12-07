#!/bin/bash
#SBATCH --job-name=dt005g2p
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 gate 2, the readers after a confirmation job (Explorer CPU; record §6.5), per task whose gate-2 job has written its summaries:
# the LOCKED knock-in reader with --ks 8,40,100 (gate2_confirm.sbatch, locked, calls it at its default 8 / 40 although the pass runs k =
# 100) -> CAUSAL_conf_<kind>_allk; coverage and raw margins (assay_margins.py) -> MARGINS_conf; the declared reading (conf_verdict.py) ->
# CONF_VERDICT. Native scores (EURLEX micro-F1, programming pass@1 in the sandbox) run on AICR after the sync.
#   TASKS="eurlex_to_r1 bigcodebench_tci_r1" sbatch --export=ALL scripts/dt005/gate2_post.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"; A="$DURABLE/artifacts/DT-005"; source "$DURABLE/envs/mistill/bin/activate"
echo "[$(date -Is)] gate 2 readers on $(hostname) commit $(git rev-parse --short HEAD)"
for t in ${TASKS:-eurlex_to_r1 bigcodebench_tci_r1}; do
  O="$A/$t"; [ -s "$O/CAUSAL_conf_P2C.json" ] || { echo "$t: no gate-2 summary yet"; continue; }
  for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$O/HD-assess-conf" --kind $K --ks 8,40,100 --out "$O/CAUSAL_conf_${K}_allk" > /dev/null; done
  python scripts/dt005/assay_margins.py --run-dir "$O/HD-assess-conf" --out "$O/MARGINS_conf" > /dev/null
  python scripts/dt005/conf_verdict.py --task-dir "$O"; echo "$t verdict rc=$?"
done
echo "[$(date -Is)] DT005_GATE2_POST_DONE"
