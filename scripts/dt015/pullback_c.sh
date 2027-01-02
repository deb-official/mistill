#!/bin/bash
# DT-015 run C pull-back (lead's decision 6), on AICR as a cpu job (compute nodes reach the boxes; DT-012 Part T's pattern):
# for each cell whose box log has "CELL_DONE <run>", copy and sha256-verify against the box
#   - the run dir without checkpoint.pt (new cells only) -> /scratch/$USER/dt015_runs/<run>; then artifacts/DT-001/runs/<run> without
#     final/, final/ as a symlink to scratch (/work is near full; scratch purges at 30 days by mtime), `done` last
#   - artifacts/DT-001/eval/<run> (new cells only), artifacts/HD-S-<run>, artifacts/M6-<run> -> /work, refusing to overwrite a dir
#     that already exists there unless it is identical
# and writes PULLED_OK <run> to its log; terminating the box is left to the operator after PULLED_OK (no idle burn).
#   CELLS="SmolLM3-3B__mech_attn__s1@203.0.113.10 ..." sbatch -p cpu -A ${AICR_PROJECT} -c 2 --mem 8G -t 23:00:00 -J dt015-pull \
#     -o /scratch/$USER/dt015_code/logs/%x.%j.out --export=ALL scripts/dt015/pullback_c.sh
# Also EXTRA="<ip>:<box path under artifacts>:<dest under artifacts>" pulls one more dir (the placebo set + its JSONs) once.
set -uo pipefail
: "${CELLS:=}"
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
A=${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}/artifacts; SR=/scratch/$USER/dt015_runs; BOX=/home/ubuntu/dt015/mistill
KEY="$HOME/.ssh/id_ed25519_lambda"; SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=30 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR)
RS=(rsync -a -e "ssh -i $KEY -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR")
stamp() { date '+%F %T %Z'; }; mkdir -p $SR
sums() { find . -type f ! -name 'checkpoint.pt*' -print0 | sort -z | xargs -0 sha256sum; }
# pull <host> <box dir> <local dir>: rsync, then compare sha256 lists; 0 = verified
pull() {
  local H=$1 SRC=$2 DST=$3; mkdir -p "$DST"
  "${RS[@]}" --exclude checkpoint.pt --exclude checkpoint.pt.tmp "ubuntu@$H:$SRC/" "$DST/" || { echo "[$(stamp)] RSYNC FAILED $SRC"; return 1; }
  "${SSH[@]}" "ubuntu@$H" "cd $SRC && $(declare -f sums); sums" > "$DST.box.sha256" 2>/dev/null
  (cd "$DST" && sums) > "$DST.here.sha256"
  [ -s "$DST.box.sha256" ] && cmp -s "$DST.box.sha256" "$DST.here.sha256" || { echo "[$(stamp)] VERIFY FAILED $SRC"; return 1; }
  echo "[$(stamp)] VERIFIED $DST ($(wc -l < "$DST.here.sha256") files)"; rm -f "$DST.box.sha256"
}
# to_work <host> <name under artifacts>: verified pull into a staging dir on scratch, then into /work (refuse to clobber a different dir)
to_work() {
  local H=$1 N=$2 T=$SR/stage/$2
  pull "$H" "$BOX/artifacts/$N" "$T" || return 1
  if [ -e "$A/$N" ]; then (cd "$A/$N" && sums) | cmp -s - "$T.here.sha256" && { echo "[$(stamp)] SAME $A/$N"; return 0; }
    echo "[$(stamp)] EXISTS AND DIFFERS $A/$N: not overwritten"; return 1; fi
  mkdir -p "$(dirname "$A/$N")" && rsync -a "$T/" "$A/$N/" && (cd "$A/$N" && sums) | cmp -s - "$T.here.sha256" && echo "[$(stamp)] COPIED $A/$N"
}
if [ -n "${EXTRA:-}" ]; then IFS=: read -r H S T <<< "$EXTRA"; to_work_x() { pull "$H" "$BOX/artifacts/$S" "$SR/stage/$T" && mkdir -p "$A/$T" \
  && rsync -a "$SR/stage/$T/" "$A/$T/" && (cd "$A/$T" && sums) | cmp -s - "$SR/stage/$T.here.sha256" && echo "[$(stamp)] COPIED $A/$T"; }; to_work_x; fi
t0=$(date +%s)
while [ -n "$CELLS" ]; do
  left=""
  for c in $CELLS; do
    RUN=${c%@*}; H=${c#*@}
    if ! "${SSH[@]}" "ubuntu@$H" "grep -q 'CELL_DONE $RUN' $BOX/logs/cell_$RUN.log" 2>/dev/null; then left="$left $c"; continue; fi
    ok=1; RW=$A/DT-001/runs/$RUN
    if [ ! -f "$RW/done" ]; then
      pull "$H" "$BOX/artifacts/DT-001/runs/$RUN" "$SR/$RUN" && mkdir -p "$RW" && rsync -a --exclude /final --exclude /done "$SR/$RUN/" "$RW/" \
        && ln -sfn "$SR/$RUN/final" "$RW/final" && [ -f "$RW/final/config.json" ] && cp "$SR/$RUN/done" "$RW/done" \
        && echo "[$(stamp)] RUN IN $RW (final: symlink to scratch, purge-safe until $(date -d '+29 days' +%F))" || ok=0
      to_work "$H" "DT-001/eval/$RUN" || ok=0
    fi
    to_work "$H" "HD-S-$RUN" || ok=0
    to_work "$H" "M6-$RUN" || ok=0
    [ $ok = 1 ] && echo "[$(stamp)] PULLED_OK $RUN from $H" || { echo "[$(stamp)] PULL INCOMPLETE $RUN (retry next round)"; left="$left $c"; }
  done
  CELLS=$(echo $left)
  [ -z "$CELLS" ] && { echo "[$(stamp)] ALL_PULLED"; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt $(( 22 * 3600 )) ] && { echo "[$(stamp)] WALL: resubmit with CELLS=\"$CELLS\""; exit 0; }
  sleep 600
done
