#!/bin/bash
#SBATCH --job-name=hd001ki-read
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
# AICR twin of hd001_knockin_readout.sbatch: gate on pass-2 100/100, then the readout.
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; RUN=$D/artifacts/${OUT_NAME:-HD-001}
source $D/envs/mistill/bin/activate; cd $D/repo
# WANT: the note count a --no-attr run is expected to reach (all notes of the split); default: the pass-1 notes
want=${WANT:-$(ls $RUN/*/attr.npz 2>/dev/null | wc -l)}; have=$(ls $RUN/*/pass2.done 2>/dev/null | wc -l)
echo "[$(date -Is)] gate: pass-2 $have/$want"
{ [ "$have" -eq 0 ] || [ "$have" -lt "$want" ]; } && { echo "[gate] incomplete -- resubmit the missing lanes and this job"; exit 1; }
python scripts/read_knockin.py --run-dir $RUN --out $RUN/faithfulness2.json | tee $RUN/KNOCKIN.log
echo "[$(date -Is)] readout done"
