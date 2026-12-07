#!/bin/bash
#SBATCH --job-name=dt007D1read
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage D1, the guarded read (PLAN/DT-007-EXPLAIN.md §6a): refuses unless EVERY one of the 18 models has D1/<arm>/test250/DONE, then
# the frozen reader under the D1 lock with the author's thresholds -> DT-007/D1_RESULT_test250.{json,md}. Never overwrites.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/read_d1.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; R="$A/DT-007/D1"; B=test250; out="$A/DT-007/D1_RESULT_$B"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
ARMS="$ARMS base-Qwen3-4B Qwen3-4B__mech_nowindow_t1__s0 teacher"
[ -e "$out.json" ] && { echo "[$(date -Is)] exists, not overwritten: $out.json"; exit 0; }
miss=""; for a in $ARMS; do [ -e "$R/$a/$B/DONE" ] || miss="$miss $a"; done
[ -n "$miss" ] && { echo "[$(date -Is)] D1 INCOMPLETE (no DONE):$miss -- not reading"; exit 2; }
python scripts/dt007/evidence_delete_read.py --root "$R" --batch "$B" --lock "$R/LOCK.json" --thresholds "$R/THRESHOLDS.json" --repo . --out "$out" > "$out.log" 2>&1; rc=$?
echo "[$(date -Is)] D1_RESULT_$B rc=$rc $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
echo "[$(date -Is)] DT007_D1_READ_DONE rc=$rc"; exit $rc
