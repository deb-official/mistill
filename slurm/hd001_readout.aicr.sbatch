#!/bin/bash
#SBATCH --job-name=hd001read
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; RUN=$D/artifacts/${OUT_NAME:-HD-001}
source $D/envs/mistill/bin/activate; cd $D/repo
want=$(wc -l < $D/data/mimic4/${SRC_DATA:-tr006}/manifest.jsonl); have=$(ls $RUN/*/attr.npz 2>/dev/null | wc -l)
echo "[$(date -Is)] gate: attributed $have/$want"
[ "$have" -ne "$want" ] && { echo "[gate] incomplete -- resubmit missing shards and this job"; exit 1; }
python scripts/read_attribution.py --run-dir $RUN --out $RUN/head_sets.json
python scripts/read_attribution.py --contrast --run-dir $RUN --out $RUN/head_sets_contrast.json | tee $RUN/PHASE_TABLE.log
echo "[$(date -Is)] readout done"
