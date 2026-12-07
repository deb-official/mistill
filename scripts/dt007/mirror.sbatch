#!/bin/bash
#SBATCH --job-name=dt007mirror
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007: mirror artifacts/DT-007 to Explorer through the xfer node (the DT-006 mirror recipe) and verify two-sided by file COUNT and the
# SUM OF FILE SIZES (find -printf %s; du -sb lies across filesystems, playbook rule 8) plus spot sha256 of the result files. Additive
# (no --delete); loops until a dry run shows nothing pending. Prints VERIFIED or MISMATCH (the watcher reads the latter).
#   cd ${AICR_DURABLE}/repo && sbatch scripts/dt007/mirror.sbatch
set -u; cd ${AICR_DURABLE}
E="ssh -i $HOME/.ssh/id_ed25519_explorer -o StrictHostKeyChecking=no -o BatchMode=yes"; X=${EXPLORER_XFER}
T=artifacts/DT-007; DST=${EXPLORER_DURABLE}/$T
$E $X "mkdir -p $DST"
for try in 1 2 3 4 5 6; do
  rsync -a -e "$E" $T/ $X:$DST/ && echo "push try $try rc=0"
  a=$(rsync -an --itemize-changes -e "$E" $T/ $X:$DST/ | grep -c "^[<>]f" || true); echo "dry-run pending: $a"
  [ "$a" = 0 ] && break; sleep 20
done
L=$(find $T -type f -printf "%s\n" | awk '{n++; s+=$1} END {print n, s}')
R=$($E $X "find $DST -type f -printf '%s\n' | awk '{n++; s+=\$1} END {print n, s}'")
F="A_RESULT_conf.json A_RESULT_test250.json B_RESULT_conf.json B_RESULT_b1.json B_POSTHOC_conf.json B_POSTHOC_b1.json B/LOCK.json"
LS=$(cd $T && sha256sum $F | cut -c1-16 | tr "\n" " "); RS=$($E $X "cd $DST && sha256sum $F" | cut -c1-16 | tr "\n" " ")
echo "aicr files/bytes $L | explorer $R"; echo "aicr sha $LS"; echo "expl sha $RS"
if [ "$L" = "$R" ] && [ "$LS" = "$RS" ] && [ "$a" = 0 ]; then echo "VERIFIED DT-007 tree equal on both sides ($L)"; else echo "MISMATCH DT-007 mirror"; exit 1; fi
