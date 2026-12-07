#!/bin/bash
#SBATCH --job-name=dt007Bread
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage B, the guarded read (PLAN/DT-007-EXPLAIN.md §4): per batch in $BATCHES (default "conf b1"), refuse unless EVERY one of
# the 18 Stage B models has <arm>/<batch>/DONE (no partial model set ever reaches a result file), then the frozen reader
# scripts/dt007/evidence_heads_read.py under the lock -> DT-007/B_RESULT_<batch>.{json,md}. Never overwrites.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/read_b.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; R="$A/DT-007/B"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
ARMS="$ARMS base-Qwen3-4B Qwen3-4B__mech_nowindow_t1__s0 teacher"
rc=0
for B in ${BATCHES:-conf b1}; do
  out="$A/DT-007/B_RESULT_$B"
  [ -e "$out.json" ] && { echo "[$(date -Is)] exists, not overwritten: $out.json"; continue; }
  miss=""; for a in $ARMS; do [ -e "$R/$a/$B/DONE" ] || miss="$miss $a"; done
  if [ -n "$miss" ]; then echo "[$(date -Is)] $B INCOMPLETE (no DONE):$miss -- not reading"; rc=2; continue; fi
  python scripts/dt007/evidence_heads_read.py --root "$R" --batch "$B" --lock "$R/LOCK.json" --repo . --out "$out" > "$out.log" 2>&1; r=$?
  [ $r -ne 0 ] && rc=$r
  echo "[$(date -Is)] B_RESULT_$B rc=$r $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
done
echo "[$(date -Is)] DT007_B_READ_DONE rc=$rc"; exit $rc
