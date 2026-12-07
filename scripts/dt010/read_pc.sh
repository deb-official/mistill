#!/bin/bash
# DT-010's pre-registered read of one positive-control cell, on AICR inside `srun -p cpu` (after `source slurm/site-aicr.sh`):
#
#   bash scripts/dt010/read_pc.sh <pc arm> <out.md>    e.g. SmolLM3-3B__mech_pcread__s0 artifacts/DT-010/reads/SmolLM3-3B__mech_pcread__s0.md
#
# OUTCOME: scripts/dt010/pc_outcome.py (PLAN/DT-010-POSITIVE-CONTROL.md Section 2; it also writes <out>.json). BESIDE,
# deciding nothing: the medians of every cell involved; the nine DT-008 / DT-009 cells minus the PC cell at P2C k = 40
# and k = 8 and for P2 at k = 40 (scripts/m4_paired.py); the PC cell minus each MISTILL seed (the same three); the PC
# cell's head rankings against MISTILL s0's (scripts/compare_hd.py: Spearman and top-8 / 16 / 40 overlap per phase); the
# other PC cell if it has been read; per-note dumps beside <out.md>. Refuses to overwrite a read.
set -uo pipefail
X="${1:?pc arm}"; OUT="${2:?output file}"
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh}"
cd "${MISTILL_ROOT:?}/repo"; source "$MISTILL_DURABLE/envs/mistill/bin/activate"; A="$MISTILL_DURABLE/artifacts"; S=SmolLM3-3B
[ -s "$A/M6-$X/faithfulness2.json" ] || { echo "NOT READ: $A/M6-$X/faithfulness2.json missing (chain not finished)"; exit 1; }
n=$(ls "$A/M6-$X"/*/pass2.done 2>/dev/null | wc -l)
[ "$n" -eq 150 ] || { echo "NOT READ: $n of 150 test notes have pass2.done"; exit 1; }
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists"; exit 1; }
NINE="mech_randboth_t1__s0 mech_randboth_t1__s1 mech_tuniA_t1__s0 mech_tuniA_t1__s1 mech_tuni_t1__s0 mech_trand0_t1__s0 mech_trand1_t1__s0 mech_trand0A_t1__s0 mech_trand1A_t1__s0"
P9=""; for c in $NINE; do P9="$P9${P9:+,}${S}__$c:$X"; done
MIS="$X:${S}__mech__s0,$X:${S}__mech__s1,$X:${S}__mech__s2"
mp() { python scripts/m4_paired.py --artifacts "$A" --prefix M6- --markdown "$@"; }
mkdir -p "$(dirname "$OUT")"
{
  echo "# $X: DT-010 positive-control read ($(date '+%Y-%m-%d %H:%M %Z'), $(hostname -s), commit $(git rev-parse --short HEAD))"
  echo; echo "## OUTCOME (scripts/dt010/pc_outcome.py; PLAN/DT-010-POSITIVE-CONTROL.md Section 2)"
  python scripts/dt010/pc_outcome.py --artifacts "$A" --pc "$X" --json "${OUT%.md}.json"
  echo; echo "## medians over the 150 test notes (faithfulness2.json knockin[k].global; the random floor beside)"
  python - "$A" "$X" "$S" $NINE <<'PY'
import json, sys
A, X, S, nine = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
cells = [X] + [f"{S}__{a}" for a in ["mech__s0", "mech__s1", "mech__s2"] + nine + ["mech_randheads_t1__s0", "base", "vanilla_bf16__s0"]]
for o in (f"{S}__mech_pcread__s0", f"{S}__mech_pctrain_t1__s0"):
    if o != X:
        cells.insert(1, o)
print("| cell | P2C k=40 | P2C k=8 | P2 k=40 | random floor (P2C k=40) |"); print("|---|---|---|---|---|")
for c in cells:
    try:
        j = json.load(open(f"{A}/M6-{c}/faithfulness2.json"))
        f = lambda kind, k, key="global": j[kind]["knockin"][str(k)][key]
        print(f"| {c} | {f('P2C', 40):.3f} | {f('P2C', 8):.3f} | {f('P2', 40):.3f} | {f('P2C', 40, 'random'):.3f} |")
    except Exception as e:
        print(f"| {c} | n/a ({type(e).__name__}) | | | |")
PY
  echo; echo "## the nine cells minus $X: P2C, k = 40 (the OUTCOME's comparisons, as m4_paired.py prints them)"; mp --kind P2C --k 40 --pairs "$P9"
  echo; echo "## beside: the nine cells minus $X: P2C, k = 8"; mp --kind P2C --k 8 --pairs "$P9"
  echo; echo "## beside: the nine cells minus $X: P2, k = 40"; mp --kind P2 --k 40 --pairs "$P9"
  echo; echo "## beside: $X minus each MISTILL seed: P2C, k = 40"; mp --kind P2C --k 40 --pairs "$MIS"
  echo; echo "## beside: $X minus each MISTILL seed: P2C, k = 8"; mp --kind P2C --k 8 --pairs "$MIS"
  echo; echo "## beside: $X minus each MISTILL seed: P2, k = 40"; mp --kind P2 --k 40 --pairs "$MIS"
  echo; echo "## beside: the head rankings of $X against MISTILL s0's stored HD-S (scripts/compare_hd.py, rankings only)"
  echo '```'; python scripts/compare_hd.py --a "$A/HD-S-$X" --b "$A/HD-S-${S}__mech__s0" --label-a "$X" --label-b "MISTILL s0 (stored)" 2>&1 | sed -n '1,5p'; echo '```'
  for o in "${S}__mech_pcread__s0" "${S}__mech_pctrain_t1__s0"; do
    if [ "$o" != "$X" ] && [ -s "$A/M6-$o/faithfulness2.json" ]; then
      echo; echo "## beside: $X minus the other positive control, $o: P2C, k = 40 and k = 8"
      mp --kind P2C --k 40 --pairs "$X:$o"; mp --kind P2C --k 8 --pairs "$X:$o"
    fi
  done
} > "$OUT" 2>&1
for k in 40 8; do
  python scripts/m4_paired.py --artifacts "$A" --prefix M6- --kind P2C --k "$k" --pairs "$X:${S}__mech__s0" \
    --dump "$(dirname "$OUT")/dump_${X}_P2C_k$k.json" >> "$OUT" 2>&1
done
echo "READ WRITTEN: $OUT"
