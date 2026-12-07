#!/bin/bash
#SBATCH --job-name=dt007A
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage A (PLAN/DT-007-EXPLAIN.md §3, pre-registered 2026-11-01 before any output): for every arm x batch, the frozen
# evidence-follow reader (scripts/dt005/codiesp/evidence_follow.py, DT-006 §3) -> A/<arm>/EVFOLLOW_<batch>.json and the per-unit records
# (scripts/dt007/a_units.py) -> A/<arm>/units_<batch>.{jsonl,summary.json}; then THE read per batch (scripts/dt007/a_read.py, which
# refuses unless every arm's per-unit counts equal the frozen reader's) -> DT-007/A_RESULT_<batch>.{json,md}. Every step skips an existing
# output (never overwritten); a missing run dir is reported, not fatal; every command's rc is logged and counted.
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/a_run.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; T="$A/DT-006/codiesp/transfer"; O="$A/DT-007/A"; S="$D/data/codiesp/screen"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
mkdir -p "$O"
QW=""; for s in 0 1 2; do QW="$QW Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
QW="$QW base-Qwen3-4B teacher"
SM="SmolLM3-3B__mech__s0 SmolLM3-3B__mech__s1 SmolLM3-3B__mech__s2 SmolLM3-3B__vanilla_bf16__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__vanilla__s1 SmolLM3-3B__mech_randheads_t1__s0 base-SmolLM3-3B"
echo "[$(date -Is)] DT-007 Stage A on $(hostname), commit $(git rev-parse --short HEAD)"
fails=0; done_n=0; skipped=""
run_of () {                                                   # the arm's packed run dir for a batch
  case "$1:$2" in teacher:conf) echo "$A/DT-005/codiesp/TR-conf" ;; teacher:*) echo "$T/teacher/GEN-$2" ;; *) echo "$T/$1/GEN-$2" ;; esac; }
for B in conf test250; do
  case "$B" in conf) SP=dev; ARMS="$QW $SM" ;; test250) SP=test; ARMS="$QW" ;; esac
  for arm in $ARMS; do
    R=$(run_of "$arm" "$B"); OA="$O/$arm"
    n=$(ls "$R"/examples/*/record.json 2>/dev/null | wc -l)
    if [ "$n" -eq 0 ]; then skipped="$skipped $arm:$B"; continue; fi
    mkdir -p "$OA"
    if [ ! -s "$OA/EVFOLLOW_$B.json" ]; then
      python scripts/dt005/codiesp/evidence_follow.py --raw "$D/data/codiesp/raw" --split "$SP" --data "$S/$B" --run "$R" --out "$OA/EVFOLLOW_$B.json" > "$OA/EVFOLLOW_$B.log" 2>&1
      r=$?; [ $r -ne 0 ] && { fails=$((fails + 1)); echo "[$(date -Is)] $arm $B evidence_follow rc=$r"; }
    fi
    if [ ! -s "$OA/units_$B.summary.json" ]; then
      python scripts/dt007/a_units.py --raw "$D/data/codiesp/raw" --split "$SP" --data "$S/$B" --run "$R" --out "$OA/units_$B" > "$OA/units_$B.log" 2>&1
      r=$?; [ $r -ne 0 ] && { fails=$((fails + 1)); echo "[$(date -Is)] $arm $B a_units rc=$r"; }
    fi
    [ -s "$OA/EVFOLLOW_$B.json" ] && [ -s "$OA/units_$B.summary.json" ] && done_n=$((done_n + 1))
  done
done
echo "[$(date -Is)] units: $done_n arm x batch complete, $fails failed commands; no run dir:${skipped:- none}"
[ $fails -eq 0 ] || { echo "[$(date -Is)] failures above: not reading"; exit 1; }
rc=0
for B in conf test250; do
  out="$A/DT-007/A_RESULT_$B"
  [ -e "$out.json" ] && { echo "exists, not overwritten: $out.json"; continue; }
  python scripts/dt007/a_read.py --root "$O" --batch "$B" --out "$out" > "$out.log" 2>&1; r=$?; [ $r -ne 0 ] && rc=$r
  echo "[$(date -Is)] A_RESULT_$B rc=$r $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
done
echo "[$(date -Is)] DT007_A_DONE rc=$rc"; exit $rc
