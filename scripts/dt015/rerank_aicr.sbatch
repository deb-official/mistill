#!/bin/bash
#SBATCH --job-name=dt015rr
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/dt015_code/logs/%x.%j.out
# DT-015 run E item (iii) on AICR cpu: the top-letter NULL re-ranking of HD-001 and HD-002 (rerank_null.py), after both NULL
# passes are complete (the script refuses otherwise). Lock checked first.
set -uo pipefail
R="${DT015_REPO:?}"; _site_local="$R/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
D=${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}; A=$D/artifacts; cd "$R"
export PYTHONPATH="$R/src:$R/scripts"
PY=$D/envs/mistill/bin/python
$PY scripts/dt007/lock.py check --lock $A/DT-015/LOCK_E.json --repo . || { echo "LOCK MISMATCH"; exit 3; }
for HD in HD-001 HD-002; do
  O=$A/DT-015/E_NULL/${HD}_rerank
  [ -f "$O/rerank.json" ] && { echo "exists $O"; continue; }
  P=""; [ "$HD" = HD-002 ] && P="--pools $A/DT-001/targets_mech_dtk/mech_config.json"
  $PY scripts/dt015/rerank_null.py --stored $A/$HD --null $A/DT-015/E_NULL/$HD --out $O $P || { echo "RERANK_FAILED $HD"; exit 1; }
done
echo "RERANK_DONE $(date -Is)"
