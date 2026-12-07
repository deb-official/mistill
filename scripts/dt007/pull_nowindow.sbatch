#!/bin/bash
#SBATCH --job-name=dt007pull
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage B (PLAN/DT-007-EXPLAIN.md §2): pull the Explorer-only weights of Qwen3-4B__mech_nowindow_t1__s0 (MISTILL without the P1
# window term) back to AICR and verify them two-sided by sha256 of every file (the DT-006 pull_smol / pull_randheads recipe; xfer node).
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/pull_nowindow.sbatch
set -uo pipefail
M=${AICR_DURABLE}; X=${EXPLORER_XFER}; XM=${EXPLORER_DURABLE}
RSH="ssh -i $HOME/.ssh/id_ed25519_explorer -o BatchMode=yes -o ServerAliveInterval=15"
R=DT-001/runs/Qwen3-4B__mech_nowindow_t1__s0/final; T=/tmp/$USER.dt007pull.$SLURM_JOB_ID
for i in 1 2 3 4 5 6; do
  rsync -a --partial -e "$RSH" $X:$XM/artifacts/$R/ $M/artifacts/$R/ && break
  echo "[$(date -Is)] rsync rc=$? attempt $i; retrying"; sleep 30
done
$RSH $X "cd $XM/artifacts/$R && find . -type f ! -name WEIGHTS_ON_EXPLORER.txt -exec sha256sum {} + | sort -k2" > $T.remote; r1=$?
(cd $M/artifacts/$R && find . -type f ! -name WEIGHTS_ON_EXPLORER.txt -exec sha256sum {} + | sort -k2) > $T.local
if [ $r1 -eq 0 ] && [ -s $T.remote ] && cmp -s $T.remote $T.local; then
  echo "[$(date -Is)] VERIFIED $(wc -l < $T.local) files sha256-equal on both sides; WEIGHTS_ON_EXPLORER.txt removed"; rm -f $M/artifacts/$R/WEIGHTS_ON_EXPLORER.txt
  echo "[$(date -Is)] DT007_PULL_DONE ok"
else
  echo "[$(date -Is)] MISMATCH (remote rc=$r1)"; diff $T.remote $T.local | head; echo "[$(date -Is)] DT007_PULL_DONE failed"; exit 1
fi
