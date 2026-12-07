#!/bin/bash
#SBATCH --job-name=dt007B2read
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage B2, the guarded reads (PLAN/DT-007-EXPLAIN.md §4b): MODE=pooled (default) refuses unless EVERY one of the 18 models has
# B2/<arm>/test250/DONE, then the frozen B2 reader under the B2 lock -> DT-007/B2_RESULT_test250; MODE=perhead refuses unless the bf16
# MISTILL and CoT-KD seeds have B2ph/<arm>/test250/DONE, then the per-head reader -> DT-007/B2_PERHEAD_test250. Never overwrites.
#   cd ${AICR_DURABLE}/repo && MODE=pooled sbatch --export=ALL scripts/dt007/read_b2.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; B=test250; MODE="${MODE:-pooled}"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
ARMS="$ARMS base-Qwen3-4B Qwen3-4B__mech_nowindow_t1__s0 teacher"
if [ "$MODE" = pooled ]; then R="$A/DT-007/B2"; out="$A/DT-007/B2_RESULT_$B"; NEED="$ARMS"
else R="$A/DT-007/B2ph"; out="$A/DT-007/B2_PERHEAD_$B"; NEED=""; for s in 0 1 2; do NEED="$NEED Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s"; done; fi
[ -e "$out.json" ] && { echo "[$(date -Is)] exists, not overwritten: $out.json"; exit 0; }
miss=""; for a in $NEED; do [ -e "$R/$a/$B/DONE" ] || miss="$miss $a"; done
[ -n "$miss" ] && { echo "[$(date -Is)] $MODE INCOMPLETE (no DONE):$miss -- not reading"; exit 2; }
if [ "$MODE" = pooled ]; then
  python scripts/dt007/evidence_heads_b2_read.py --root "$R" --batch "$B" --lock "$R/LOCK.json" --repo . --out "$out" > "$out.log" 2>&1; rc=$?
else
  python scripts/dt007/lock.py check --lock "$A/DT-007/B2/LOCK.json" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH: not reading"; exit 3; }
  python scripts/dt007/perhead_read.py --root "$R" --batch "$B" --out "$out" > "$out.log" 2>&1; rc=$?
fi
echo "[$(date -Is)] $(basename "$out") rc=$rc $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
echo "[$(date -Is)] DT007_B2_READ_DONE mode=$MODE rc=$rc"; exit $rc
