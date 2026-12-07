#!/bin/bash
# The pre-registered own-heads read of one DT-008 / DT-009 cell, on the cluster that holds its M6 cell (run it inside
# `srun -p cpu` on AICR or `srun -p short` on Explorer, after `source slurm/site-<cluster>.sh`):
#
#   bash scripts/dt009/read_cell.sh <arm> <out.md>       e.g. SmolLM3-3B__mech_tuniA_t1__s0 artifacts/DT-009/reads/...
#
# OUTCOME (both plans): P2C at k = 40 against each MISTILL seed (mech__s0, s1, s2), each pair the arm minus the seed
# (scripts/m4_paired.py; a cell is below / above when all three pairs have more notes lower / higher with sign-test
# p < 0.05, level otherwise). BESIDE, deciding nothing: the same at k = 8 and for P2 at k = 40; P2C at k = 40 and 8
# against RandHeads s0, RandPos s0, the untrained student, bf16 CoT-KD s0 and CoT-KD s0 / s1; the M2 lift where the cell
# has a read side (DT-008's chains run m2m3, DT-009's do not). It also writes the arm's per-note P2C k = 40 and k = 8
# means (--dump) beside <out.md>, so cells on the two clusters can be paired from the small files.
set -uo pipefail
X="${1:?arm}"; OUT="${2:?output file}"
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
cd "${MISTILL_ROOT:?}/repo"; source "$MISTILL_DURABLE/envs/mistill/bin/activate"; A="$MISTILL_DURABLE/artifacts"; S=SmolLM3-3B
[ -s "$A/M6-$X/faithfulness2.json" ] || { echo "NOT READ: $A/M6-$X/faithfulness2.json missing (chain not finished)"; exit 1; }
mkdir -p "$(dirname "$OUT")"
MIS="$X:${S}__mech__s0,$X:${S}__mech__s1,$X:${S}__mech__s2"
REF="$X:${S}__mech_randheads_t1__s0,$X:${S}__mech_randpos_t1__s0,$X:${S}__base,$X:${S}__vanilla_bf16__s0,$X:${S}__vanilla__s0,$X:${S}__vanilla__s1"
mp() { python scripts/m4_paired.py --artifacts "$A" --prefix M6- --markdown "$@"; }
{
  echo "# $X: own-heads read ($(date '+%Y-%m-%d %H:%M %Z'), $(hostname -s), commit $(git rev-parse --short HEAD))"
  echo; echo "## medians over the 150 test notes (faithfulness2.json knockin[k].global; the random floor beside)"
  python - "$A" "$X" "$S" <<'PY'
import json, sys
A, X, S = sys.argv[1:4]
cells = [X] + [f"{S}__{a}" for a in ("mech__s0", "mech__s1", "mech__s2", "mech_randheads_t1__s0", "mech_randpos_t1__s0", "base", "vanilla_bf16__s0", "vanilla__s0", "vanilla__s1")]
print("| cell | P2C k=40 | P2C k=8 | P2 k=40 | random floor (P2C k=40) |"); print("|---|---|---|---|---|")
for c in cells:
    try:
        j = json.load(open(f"{A}/M6-{c}/faithfulness2.json"))
        f = lambda kind, k, key="global": j[kind]["knockin"][str(k)][key]
        print(f"| {c} | {f('P2C', 40):.3f} | {f('P2C', 8):.3f} | {f('P2', 40):.3f} | {f('P2C', 40, 'random'):.3f} |")
    except Exception as e:
        print(f"| {c} | n/a ({type(e).__name__}) | | | |")
PY
  echo; echo "## OUTCOME: P2C, k = 40, against each MISTILL seed"; mp --kind P2C --k 40 --pairs "$MIS"
  echo; echo "## beside: P2C, k = 8, against each MISTILL seed"; mp --kind P2C --k 8 --pairs "$MIS"
  echo; echo "## beside: P2, k = 40, against each MISTILL seed"; mp --kind P2 --k 40 --pairs "$MIS"
  for k in 40 8; do echo; echo "## beside: P2C, k = $k, against the reference cells"; mp --kind P2C --k "$k" --pairs "$REF"; done
  echo; echo "## beside: P2, k = 40, against the reference cells"; mp --kind P2 --k 40 --pairs "$REF"
  if [ -s "$A/M6-$X/readside.json" ]; then
    echo; echo "## beside: M2 lift, P2C, against each MISTILL seed"; mp --kind P2C --m2 --pairs "$MIS"
    echo; echo "## beside: read-side shares at P2C (scripts/read_shares.py)"; echo '```'
    python scripts/read_shares.py --kind P2C "$A/M6-$X" "$A/M6-${S}__mech__s0" "$A/M6-${S}__mech__s1" "$A/M6-${S}__mech__s2" "$A/M6-${S}__mech_randheads_t1__s0" "$A/M6-${S}__base" "$A/M6-${S}__vanilla_bf16__s0"
    echo '```'
  else echo; echo "(no readside.json yet: the M2 lift and the shares are read when the m2m3 stage has run)"; fi
} > "$OUT" 2>&1
for k in 40 8; do
  python scripts/m4_paired.py --artifacts "$A" --prefix M6- --kind P2C --k "$k" --pairs "$X:${S}__mech__s0" \
    --dump "$(dirname "$OUT")/dump_${X}_P2C_k$k.json" >> "$OUT" 2>&1
done
echo "READ WRITTEN: $OUT"
