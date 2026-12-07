#!/bin/bash
# DT-006 Stage 1c: the descriptive test-task read of a passing candidate (the memo's reading (3): test micro-F1 of both arms,
# one eval each), with the paper's Table 2 reader. Links the two arms' complete 150-note test evals (metrics + las + mechanism)
# into a temporary directory, as paper_numbers.py does, and runs read_dt.py against CoT-KD (bf16): the compact Table 2 columns
# with the paired per-note micro-F1 difference, then the grouped tables with every paired metric. Descriptive only.
# Pre-registration: stamp reviews/results/DT-006-8B-otherfamily.md; lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json.
#   source slurm/site-aicr.sh && CAND=Llama-3.1-8B-Instruct LSTAR=0.03 srun -p cpu -c 2 --mem=8G -t 00:20:00 \
#     bash scripts/dt006/stage1c_read_task.sh > $MISTILL_DURABLE/artifacts/REBUTTAL/DT-006-STAGE1C/read_task_<cand>.md
set -euo pipefail
D="${MISTILL_DURABLE:?source the site file of the cluster first}"; A=$D/artifacts
: "${CAND:?set CAND}"; : "${LSTAR:?set LSTAR to the pick in the memo}"
cd $D/repo; source $D/envs/mistill/bin/activate
C="${CAND}__vanilla_bf16__s0"; M="${CAND}__mech_l${LSTAR}__s0"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for r in $C $M; do
  d=$A/DT-001/eval/$r
  for f in metrics.json las.json mechanism.json; do [ -s $d/$f ] || { echo "$r: no $f -- not read"; exit 3; }; done
  python - "$d/metrics.json" <<'PY' || { echo "$r: not a complete 150-note test eval -- not read"; exit 3; }
import json, sys
m = json.load(open(sys.argv[1]))
sys.exit(0 if m.get("split") == "test" and m.get("n") == 150 else 1)
PY
  ln -s "$d" $T/$r
done
echo "# DT-006 Stage 1c test-task read: $CAND, MISTILL(lambda $LSTAR) s0 against CoT-KD (bf16) s0"
echo "# $(date '+%F %T %Z'); commit $(git rev-parse --short HEAD); read_dt.py sha256 $(sha256sum scripts/read_dt.py | cut -c1-16); src/mistill/metrics.py sha256 $(sha256sum src/mistill/metrics.py | cut -c1-16)"
echo
echo "## compact: Table 2 columns, Delta = paired per-note micro-F1 against CoT-KD (bf16)"
PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference vanilla_bf16 --student $CAND \
  --compact micro_f1,macro_f1,tail_macro_f1,PSP@15,answer_valid_rate,teacher_trace_ppl_median,LAS,M1_P2C \
  --order ${CAND}__vanilla_bf16,${CAND}__mech_l${LSTAR}
echo
echo "## grouped tables and every paired metric"
PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference vanilla_bf16 --student $CAND --markdown \
  --order ${CAND}__vanilla_bf16,${CAND}__mech_l${LSTAR} --out $A/REBUTTAL/DT-006-STAGE1C/read_task_${CAND}.json
