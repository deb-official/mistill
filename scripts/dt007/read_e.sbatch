#!/bin/bash
#SBATCH --job-name=dt007Eread
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage E, the guarded read (PLAN/DT-007-EXPLAIN.md §7 item 8): refuses unless EVERY one of the 18 models has DONE in both passes
# (E/B2/<arm>/mdace and E/D1/<arm>/mdace), then scripts/dt007/mdace_read.py under the E lock with the author's D1 thresholds ->
# DT-007/E/E_RESULT_mdace.{json,md}. Never overwrites.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/read_e.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; R="$A/DT-007/E"; B=mdace; out="$R/E_RESULT_$B"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
ARMS="$ARMS base-Qwen3-4B Qwen3-4B__mech_nowindow_t1__s0 teacher"
[ -e "$out.json" ] && { echo "[$(date -Is)] exists, not overwritten: $out.json"; exit 0; }
miss=""; for a in $ARMS; do for p in B2 D1; do [ -e "$R/$p/$a/$B/DONE" ] || miss="$miss $p/$a"; done; done
[ -n "$miss" ] && { echo "[$(date -Is)] E INCOMPLETE (no DONE):$miss -- not reading"; exit 2; }
python scripts/dt007/mdace_read.py --b2-root "$R/B2" --d1-root "$R/D1" --batch "$B" --lock "$R/LOCK.json" --thresholds "$R/D1/THRESHOLDS.json" --repo . --out "$out" > "$out.log" 2>&1; rc=$?
echo "[$(date -Is)] E_RESULT_$B rc=$rc $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
echo "[$(date -Is)] DT007_E_READ_DONE rc=$rc"; exit $rc
