#!/bin/bash
#SBATCH --job-name=hd001pl-read
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
# Readout of the prose-locus pass (CPU). Writes LOCUS.log, locus.json, head_sets_locus.json
# into the HD-001 artifact directory.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
cd "$PROJ/repo"
OUT="$DURABLE/artifacts/${OUT_NAME:-HD-001}"
python scripts/read_locus.py --run-dir "$OUT" --out "$OUT/locus.json" --sets-out "$OUT/head_sets_locus.json" ${EXTRA_ARGS:-} | tee "$OUT/LOCUS.log"
