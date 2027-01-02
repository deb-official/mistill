#!/bin/bash
# DT-013 minimum plan on AICR (PLAN/DT-013-MCD.md §10). Run on the login node from the clone of the locked commit: it only submits.
#   bash scripts/dt013/aicr_launch.sh            (LOCK_ONLY=1: submit just the lock job)
# lock (cpu) -> stage 1 teacher + student (b200-batch,b200-devel, 4 h) -> arm 1 s0-s2, lenmatched s0, arm 2 s0 (b200-batch, 12 h) and
# arm 3 s0 (b200-batch, 24 h), each afterok on both stage-1 jobs; each training cell submits its own evaluation and chain.
set -euo pipefail
C=$(cd "$(dirname "$0")/../.." && pwd)
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
: "${AICR_PROJECT:?set AICR_PROJECT in slurm/site.local.sh}" "${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}"
export MISTILL_DURABLE="$AICR_DURABLE" MISTILL_ROOT=/scratch/$USER/dt013_run MISTILL_SITE=aicr MISTILL_CUDA_MODULE=cuda/13.1.1
mkdir -p "$MISTILL_ROOT/slurmlogs" "$MISTILL_ROOT/runs" /scratch/$USER/mistill/slurmlogs
ln -sfn "$C" "$MISTILL_ROOT/repo"
# stage 1 (teacher rows, ~8 GB est.) on scratch behind a symlink: /work was 94 % full at launch
mkdir -p "$MISTILL_ROOT/mcd_stage1" "$MISTILL_DURABLE/artifacts/DT-013"
[ -e "$MISTILL_DURABLE/artifacts/DT-013/mcd_stage1" ] || ln -s "$MISTILL_ROOT/mcd_stage1" "$MISTILL_DURABLE/artifacts/DT-013/mcd_stage1"
S=(sbatch --parsable -A "$AICR_PROJECT" --export=ALL)
CELL="$C/scripts/dt013/aicr_cell.sbatch"
if [ -f "$MISTILL_DURABLE/artifacts/DT-013/LOCK.json" ]; then LK=""; echo "lock exists"; else
  LK=$("${S[@]}" -p cpu -c 2 --mem 4G -t 00:20:00 -J dt013-lock -o "$MISTILL_ROOT/slurmlogs/%x.%j.out" --wrap "bash $C/scripts/dt013/lock_dt013.sh")
  echo "lock job $LK"; fi
[ -n "${LOCK_ONLY:-}" ] && exit 0
DEP=${LK:+--dependency=afterok:$LK}
T=$(KIND=stage1_teacher "${S[@]}" -p b200-batch,b200-devel -t 04:00:00 -J dt013-s1t $DEP "$CELL")
U=$(KIND=stage1_student "${S[@]}" -p b200-batch,b200-devel -t 04:00:00 -J dt013-s1s $DEP "$CELL")
echo "stage 1: teacher $T student $U"
for cell in "cotkd_mcd 0 12" "cotkd_mcd 1 12" "cotkd_mcd 2 12" "cotkd_mcd_lenmatched 0 12" "mcd_events 0 12" "mech_mcd 0 24"; do
  set -- $cell
  j=$(KIND=$1 SEED=$2 "${S[@]}" -p b200-batch -t "$3:00:00" -J "dt013-$1-s$2" --dependency=afterok:$T:$U "$CELL")
  echo "$1 s$2: $j"
done
