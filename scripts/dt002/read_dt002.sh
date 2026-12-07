#!/bin/bash
# read_dt002.sh -- the DT-002 reads (PLAN/DT-002-QWQ.md §7): the task / LAS / M1 table over artifacts/DT-002/eval with the
# vanilla bf16 arm as the paired reference and QwQ's test micro-F1 from TR-009's READOUT.json; the own-heads knock-in
# table (M6q- cells) against HD-QWQ; the note-clustered paired test. CPU (srun -p cpu on AICR).
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; D=$MISTILL_DURABLE; cd "$(dirname "$0")/../.."
TF=$(python3 -c "import json;print(round(json.load(open('$D/artifacts/TR-009/READOUT.json'))['teacher_test']['micro_f1'],4))" 2>/dev/null || echo 0)
echo "## task / LAS / M1 (DT-002/eval; teacher test micro-F1 $TF)"
python scripts/read_dt.py --eval-dir "$D/artifacts/DT-002/eval" --reference vanilla_bf16_qwq --teacher-f1 "$TF" \
  --order Qwen3-4B__base,Qwen3-4B__vanilla_bf16_qwq,Qwen3-4B__mech_qwq ${READ_DT_ARGS:-}
echo; echo "## own-heads knock-in (M6q-; each arm's own global sets, TR-009 test notes; median over notes of the per-note mean)"
python scripts/read_m4.py --artifacts "$D/artifacts" --prefix M6q- --teacher "$D/artifacts/REBUTTAL/S2-C/HD-QWQ" --markdown ${READ_M4_ARGS:-} || true
# The pre-registered primary readout (PLAN §1): own-heads P2C knock-in recovery at k = 40, MISTILL − vanilla (bf16), the
# note as the unit (per-note mean of the seed-matched differences; sign and Wilcoxon over notes). Seeds: every s<N> with
# both cells present. k = 8 and the − base comparisons are descriptive.
SEEDS="${SEEDS:-$(for s in 0 1 2; do [ -s "$D/artifacts/M6q-Qwen3-4B__mech_qwq__s$s/faithfulness2.json" ] && [ -s "$D/artifacts/M6q-Qwen3-4B__vanilla_bf16_qwq__s$s/faithfulness2.json" ] && printf "%s " $s; done)}"
PAIRS=$(for s in $SEEDS; do printf "Qwen3-4B__mech_qwq__s%s:Qwen3-4B__vanilla_bf16_qwq__s%s," $s $s; done); PAIRS=${PAIRS%,}
echo; echo "## PRIMARY (PLAN §1): MISTILL − vanilla, own-heads P2C ki@40, note-clustered (seeds: ${SEEDS:-none})"
[ -n "$PAIRS" ] && python scripts/m4_paired.py --artifacts "$D/artifacts" --prefix M6q- --pairs "$PAIRS" --kind P2C --k 40 --cluster-notes || echo "(cells missing)"
echo; echo "## descriptive: k = 8, the other phases, and each arm − base"
if [ -n "$PAIRS" ]; then
  python scripts/m4_paired.py --artifacts "$D/artifacts" --prefix M6q- --pairs "$PAIRS" --kind P2C --k 8 --cluster-notes || true
  for kind in P1 P2; do python scripts/m4_paired.py --artifacts "$D/artifacts" --prefix M6q- --pairs "$PAIRS" --kind $kind --k 40 --cluster-notes || true; done
fi
[ -s "$D/artifacts/M6q-Qwen3-4B__base/faithfulness2.json" ] && for a in mech_qwq vanilla_bf16_qwq; do
  P=$(for s in $SEEDS; do printf "Qwen3-4B__%s__s%s:Qwen3-4B__base," $a $s; done); P=${P%,}
  [ -n "$P" ] && python scripts/m4_paired.py --artifacts "$D/artifacts" --prefix M6q- --pairs "$P" --kind P2C --k 40 --cluster-notes || true
done
