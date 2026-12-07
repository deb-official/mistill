#!/bin/bash
# DT-007 Stage F (PLAN/DT-007-EXPLAIN.md §7b): THE read of one student -- refuses unless every arm of the student has DONE, then
# scripts/dt007/mdace_read_f.py under the student's lock -> $A/DT-007/F/F_RESULT_<student>.{json,md}. Never overwrites.
#   source slurm/site-aicr.sh && srun -p cpu -c 2 --mem=8G -t 00:20:00 bash scripts/dt007/read_f.sh <student>
set -uo pipefail
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; R="$A/DT-007/F"; B=mdace; ST="${1:?student}"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
source scripts/dt007/stage_f_arms.sh; f_arms "$ST" || exit 2
out="$R/F_RESULT_$ST"; [ -e "$out.json" ] && { echo "[$(date -Is)] exists, not overwritten: $out.json"; exit 0; }
miss=""; for a in $F_ARMS; do [ -e "$R/B2/$a/$B/DONE" ] || miss="$miss $a"; done
[ -n "$miss" ] && { echo "[$(date -Is)] F INCOMPLETE for $ST (no DONE):$miss -- not reading"; exit 2; }
python scripts/dt007/mdace_read_f.py --root "$R/B2" --teacher-root "$A/DT-007/E/B2" --batch "$B" --student "$ST" --mistill "$F_MISTILL" --cotkd "$F_COTKD" --base "$F_BASE" \
  ${F_RAND:+--randheads "$F_RAND"} --seeds $F_SEEDS --lock "$R/LOCK_$ST.json" --repo . --out "$out" > "$out.log" 2>&1; rc=$?
cat "$out.log"; echo "[$(date -Is)] F_RESULT_$ST rc=$rc $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"; exit $rc
