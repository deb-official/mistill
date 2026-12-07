#!/bin/bash
#SBATCH --job-name=hd001rs-read
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
# AICR twin of hd001_knockin_readout.sbatch: gate on read-side 100/100, then the readout.
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; RUN=$D/artifacts/${OUT_NAME:-HD-001}
source $D/envs/mistill/bin/activate; cd $D/repo
# The read side may cover MORE notes than pass 1 does: attr.npz is needed only for the
# (share, importance) column, so DT-001 reads all 150 test notes while only 20 carry a causal
# pass. The gate is therefore "at least pass-1's notes, and not zero", not equality.
want=${WANT:-$(ls $RUN/*/attr.npz 2>/dev/null | wc -l)}; have=$(ls $RUN/*/read.done 2>/dev/null | wc -l)
echo "[$(date -Is)] gate: read-side $have (pass-1 notes $want)"
{ [ "$have" -eq 0 ] || [ "$have" -lt "$want" ]; } && { echo "[gate] incomplete -- resubmit the missing lanes and this job"; exit 1; }
# `python | tee` leaves the pipeline's status behind and a trailing echo would exit 0 even after
# a traceback -- the "empty result that reports success" failure (LOGBOOK 2026-09-19). Check the
# status, and gate on the readout's CONTENT before claiming it is done.
set -o pipefail
python scripts/read_readout.py --run-dir $RUN --out $RUN/readside.json ${SETS:+--sets "$SETS"} | tee $RUN/READSIDE.log
rc=${PIPESTATUS[0]}
[ "$rc" -ne 0 ] && { echo "[$(date -Is)] readout FAILED rc=$rc"; exit "$rc"; }
python - "$RUN/readside.json" <<'EOF' || exit 1
import json, sys
j = json.load(open(sys.argv[1]))
n = max((j[k].get("n_notes", 0) for k in ("P1", "P2", "P2C") if k in j), default=0)
print(f"[gate] readside.json covers {n} notes")
raise SystemExit(0 if n > 0 else 1)
EOF
echo "[$(date -Is)] readout done"
