#!/bin/bash
#SBATCH -p cpu -c 4 --mem=24G -t 00:40:00 -J dt005_a1rs -o ${AICR_DURABLE}/artifacts/DT-005/_logs/dt005_a1r_sheets_%j.log
# DT-005 (record §6.5): after box9's verified pull -- merge its a1r outputs into the canonical tree (never over an existing copy; containment
# by size), append its TIMING lines, then the A1 audit sheets of the r1 extractors on the fresh inputs: 40 sampled first-mention P2C
# events per task (<= 2 per input, seed 20261027), blank verdict columns; the AI draft is written separately (house rule U3). CPU only.
set -uo pipefail
D=${AICR_DURABLE}; A=$D/artifacts/DT-005; X=$A/_box/box9/artifacts/DT-005; cd $D/repo; source $D/envs/mistill/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "[$(date -Is)] $(hostname) repo $(git rev-parse --short HEAD)"
for p in eurlex/TR-a1r bigcodebench/TR-a1r eurlex/EVENTS_a1r_eurlex_to_r1.json bigcodebench/EVENTS_a1r_bigcodebench_tci_r1.json; do
  [ -e "$X/$p" ] || { echo "MISSING on the pull: $p"; exit 2; }
  [ -e "$A/$p" ] && { echo "exists, not overwritten: $p"; continue; }
  if [ -d "$X/$p" ]; then mkdir -p "$A/$p" && rsync -a --ignore-existing "$X/$p/" "$A/$p/"; else rsync -a --ignore-existing "$X/$p" "$A/$p"; fi
  m=$(comm -23 <(cd "$X/$(dirname $p)" && find "$(basename $p)" -type f -printf '%p %s\n' | sort) <(cd "$A/$(dirname $p)" && find "$(basename $p)" -type f -printf '%p %s\n' | sort) | wc -l)
  echo "merged $p: missing/different $m"; [ "$m" -eq 0 ] || exit 3
done
[ -f "$X/TIMING.jsonl" ] && { grep -F -x -v -f "$A/TIMING.jsonl" "$X/TIMING.jsonl" >> "$A/TIMING.jsonl"; echo "TIMING lines appended"; }
python scripts/dt005/event_audit_sheet_a1.py --task eurlex_to_r1 --site trace --data $D/data/eurlex57k/screen/a1r --run $A/eurlex/TR-a1r \
  --model $D/models/Qwen3-14B --out $A/eurlex_to_r1/audit_a1r_trace --n 40 --per-input 2
python scripts/dt005/event_audit_sheet_a1.py --task bigcodebench_tci_r1 --site trace --data $D/data/bigcodebench/screen/a1r --run $A/bigcodebench/TR-a1r \
  --model $D/models/Qwen3-14B --out $A/bigcodebench_tci_r1/audit_a1r_trace --n 40 --per-input 2
for f in $A/eurlex/EVENTS_a1r_eurlex_to_r1.json $A/bigcodebench/EVENTS_a1r_bigcodebench_tci_r1.json; do
  python -c "import json,sys; t=json.load(open(sys.argv[1]))['table']; print(sys.argv[1].split('/')[-1], {k: t[k] for k in ('n_inputs','scoreable','inputs_with_P2C','P2C_total','P2_total') if k in t})" "$f"
done
echo "[$(date -Is)] A1R_SHEETS_DONE"
