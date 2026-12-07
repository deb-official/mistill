#!/bin/bash
# DT-005 pilot (ON THE LAPTOP; record §6.5): pull one run's evaluation directory from Explorer to AICR, verified by a hash over every file, then submit its
# sandbox scoring on AICR `cpu` (exec_runs.sh, as the base run 1563311). Refuses if AICR already holds scored records for the run
# (a re-pull would overwrite them with Explorer's unscored copies). Reads no outcome; the job log is never printed here.
#   bash scripts/dt005/pilot_sandbox.sh <run> <label>      e.g.  Qwen3-4B__vanilla_bcb__s1 vanilla_s1_gen
# Then, after the job: srun -p cpu ... python scripts/dt005/terminal_counts.py <AICR eval run dir> $D/data/bigcodebench (counts only).
set -uo pipefail
R="${1:?run}"; LB="${2:?label}"
XE=${EXPLORER_DURABLE}/artifacts/DT-005/pilot/eval/$R; AE=${AICR_DURABLE}/artifacts/DT-005/pilot/eval/$R
F="grep -v 'WARNING\|post-quantum\|store now\|upgraded'"
H='find . -type f -exec sha256sum {} + | sort -k2 | sha256sum | cut -c1-16; find . -type f | wc -l'
AI="ssh -o BatchMode=yes -o ConnectTimeout=40 -o ServerAliveInterval=30 aicr-jump"; EX="ssh -o BatchMode=yes -o ConnectTimeout=30 explorer"
if $AI "ls $AE/GEN-b*/EXEC.json" >/dev/null 2>&1; then echo "AICR already holds scored records for $R; not pulling"; exit 1; fi
a=$($AI "mkdir -p $AE && rsync -a -e \"ssh -i \$HOME/.ssh/id_ed25519_explorer -o BatchMode=yes\" ${EXPLORER_XFER}:$XE/ $AE/ && cd $AE && $H" 2>&1 | eval $F | tr '\n' ' ')
x=$($EX "cd $XE && $H" 2>&1 | eval $F | tr '\n' ' ')
[ -n "$a" ] && [ "$a" = "$x" ] || { echo "PULL NOT VERIFIED for $R: AICR [$a] Explorer [$x]"; exit 1; }
echo "pull verified for $R: [$a]"
id=$($AI "cd ${AICR_DURABLE}/repo && sbatch --parsable -p cpu -c 8 --mem=32G -t 02:00:00 -J dt005_exec_$LB -o /scratch/$USER/mistill/slurmlogs/%x.%j.out -e /scratch/$USER/mistill/slurmlogs/%x.%j.err --wrap 'cd ${AICR_DURABLE}/repo && WORKERS=6 bash scripts/dt005/bcb/exec_runs.sh $LB $AE/GEN-b0 $AE/GEN-b1 $AE/GEN-b2'" 2>&1 | eval $F | tail -1)
echo "sandbox job for $R: $id"
