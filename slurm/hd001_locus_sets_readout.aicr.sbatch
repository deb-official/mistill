#!/bin/bash
#SBATCH --job-name=hd001pls-read
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
# Readout of prose-locus pass B (CPU): LOCUS_SETS.log + locus_sets.json in the artifact dir.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
cd "$PROJ/repo"
OUT="$DURABLE/artifacts/${OUT_NAME:-HD-001}"
python scripts/read_locus_sets.py --run-dir "$OUT" --out "$OUT/locus_sets.json" ${EXTRA_ARGS:-} | tee "$OUT/LOCUS_SETS.log"
