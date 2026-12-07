#!/bin/bash
# The task read (reported beside the own-heads outcome, deciding nothing) of DT-008 / DT-009 cells, on the cluster that
# holds their evaluations -- the block scripts/read_ablations.sh runs for every tier-A' cell: read_dt.py --compact against
# MISTILL's seed-averaged notes (micro-F1, LAS, valid rate, M1), with bf16 CoT-KD s0 added (both plans name it).
# Evaluations are not copied between clusters (their generations are model text over the notes); each cell is read where
# it was evaluated, against the reference evaluations on that cluster. Run inside `srun -p cpu` / `srun -p short`:
#
#   bash scripts/dt009/read_task.sh <out.md> <arm> [<arm> ...]       arm = the run name after the student, e.g. mech_randboth_t1__s0
set -uo pipefail
OUT="${1:?output file}"; shift; [ $# -ge 1 ] || { echo "name at least one arm"; exit 1; }
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
cd "${MISTILL_ROOT:?}/repo"; source "$MISTILL_DURABLE/envs/mistill/bin/activate"; A="$MISTILL_DURABLE/artifacts"; S=SmolLM3-3B
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for r in base__s0 vanilla__s0 vanilla__s1 vanilla__s2 feature_kd__s0; do
  d=$A/DT-000/eval/${S}__$r; [ -s "$d/metrics.json" ] && ln -s "$(cd "$d" && pwd)" "$T/"; done
for r in mech__s0 mech__s1 mech__s2 vanilla__s1 vanilla_bf16__s0 mech_randheads_t1__s0 mech_randpos_t1__s0 "$@"; do
  d=$A/DT-001/eval/${S}__$r; [ -s "$d/las.json" ] && [ -s "$d/mechanism.json" ] && [ ! -e "$T/${S}__$r" ] && ln -s "$(cd "$d" && pwd)" "$T/"; done
for r in "$@"; do [ -e "$T/${S}__$r" ] || echo "WARNING: ${S}__$r has no complete evaluation (metrics, LAS, mechanism) under DT-001/eval"; done
mkdir -p "$(dirname "$OUT")"
{ echo "# task read: $* ($(date '+%Y-%m-%d %H:%M %Z'), $(hostname -s), commit $(git rev-parse --short HEAD))"; echo
  ls "$T" | sed 's/^/linked: /'; echo; echo '```'
  PYTHONPATH=src python scripts/read_dt.py --eval-dir "$T" --reference mech --student "$S" \
    --compact micro_f1,LAS,answer_valid_rate,M1_P1,M1_P2,M1_P2C --order "${S}__base,${S}__vanilla,${S}__mech"
  echo '```'; } > "$OUT" 2>&1
echo "TASK READ WRITTEN: $OUT"
