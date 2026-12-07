#!/bin/bash
#SBATCH --job-name=hd001ki-read
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
# Gate on 100/100 pass-2 notes, then the pass-2 readout. Chain: --dependency=afterany:<shards>
set -uo pipefail
D="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; RUN=$D/artifacts/${OUT_NAME:-HD-001}
source $D/envs/mistill/bin/activate; cd "${MISTILL_ROOT:-/scratch/$USER/mistill}/repo"
want=$(ls $RUN/*/attr.npz | wc -l); have=$(ls $RUN/*/pass2.done 2>/dev/null | wc -l)
echo "[$(date -Is)] gate: pass-2 $have/$want"
[ "$have" -ne "$want" ] && { echo "[gate] incomplete -- resubmit the missing shards and this job"; exit 1; }
python scripts/read_knockin.py --run-dir $RUN --out $RUN/faithfulness2.json | tee $RUN/KNOCKIN.log
echo "[$(date -Is)] readout done"
