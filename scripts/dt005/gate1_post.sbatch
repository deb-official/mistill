#!/bin/bash
#SBATCH --job-name=dt005g1p
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 gate 1, the readers after the GPU jobs (CPU; record §6.5): (0) CHAR_LOCK.json's code hashes still match this checkout (gate 2
# refuses otherwise); (1) the base student's knock-in summary at the budgets its pass ran, k = 29 / 40 (pilot_eval.sbatch called the reader
# with its default 8 / 40 until 2026-10-28 05:40, so k = 29 was run but not summarised); (2) coverage and raw margins per model
# (assay_margins.py); (3) the r1 teacher - student comparison with the paired raw margins (r1_gap.py).
#   sbatch scripts/dt005/gate1_post.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"; A="$DURABLE/artifacts/DT-005"; source "$DURABLE/envs/mistill/bin/activate"
echo "[$(date -Is)] gate 1 readers on $(hostname) commit $(git rev-parse --short HEAD)"
python - "$A/CHAR_LOCK.json" "$PWD" <<'PY' || exit 3
import hashlib, json, sys
from pathlib import Path
lk = json.loads(Path(sys.argv[1]).read_text()); repo = Path(sys.argv[2])
bad = [f for f, h in lk["code_sha256"].items() if hashlib.sha256((repo / f).read_bytes()).hexdigest() != h]
print("CHAR_LOCK code hashes:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$A/pilot/eval/base/HD-assess-b1" --kind $K --ks 29,40 --out "$A/pilot/eval/base/CAUSAL-b1_$K" > /dev/null; done
for d in eurlex_to_r1 bigcodebench_tci_r1 pilot/eval/base; do python scripts/dt005/assay_margins.py --run-dir "$A/$d/HD-assess-b1" --out "$A/$d/MARGINS_b1" > /dev/null; echo "margins $d rc=$?"; done
python scripts/dt005/r1_gap.py --teacher "$A/bigcodebench_tci_r1" --student "$A/pilot/eval/base" --out "$A/pilot/R1_GAP"
echo "[$(date -Is)] DT005_GATE1_POST_DONE"
