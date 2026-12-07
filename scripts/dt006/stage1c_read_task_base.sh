#!/bin/bash
# DT-006 Stage 1c, lock amendment 18 (descriptive): the test-task read of a passing candidate against its UNTRAINED model, the form of the
# paper's DT-000 base rows (Qwen3-4B untrained 0.104, SmolLM3-3B 0.003). stage1c_read_task.sh's body with a third run, <cand>__base__s0
# (the untrained model's test eval; read only if its verify_val_icd.py record PASSes), and --reference base: each trained arm's paired
# per-note difference against the untrained model, with the compact Table 2 columns and every paired metric. Descriptive only.
# Pre-registration: stamp reviews/results/DT-006-8B-otherfamily.md; lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json (amendment 18).
#   source slurm/site-aicr.sh && CAND=Llama-3.1-8B-Instruct LSTAR=0.03 srun -p cpu -c 2 --mem=8G -t 00:20:00 \
#     bash scripts/dt006/stage1c_read_task_base.sh > $MISTILL_DURABLE/artifacts/REBUTTAL/DT-006-STAGE1C/read_task_base_<cand>.md
set -euo pipefail
D="${MISTILL_DURABLE:?source the site file of the cluster first}"; A=$D/artifacts
: "${CAND:?set CAND}"; : "${LSTAR:?set LSTAR to the pick in the memo}"
cd $D/repo; source $D/envs/mistill/bin/activate
B="${CAND}__base__s0"; C="${CAND}__vanilla_bf16__s0"; M="${CAND}__mech_l${LSTAR}__s0"
python - "$A/DT-001/eval/_verify/${B}_test.json" <<'PY' || { echo "$B: no PASSing verify record -- not read"; exit 3; }
import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("verdict") == "PASS" else 1)
except OSError:
    sys.exit(1)
PY
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for r in $B $C $M; do
  d=$A/DT-001/eval/$r
  for f in metrics.json las.json mechanism.json; do [ -s $d/$f ] || { echo "$r: no $f -- not read"; exit 3; }; done
  python - "$d/metrics.json" <<'PY' || { echo "$r: not a complete 150-note test eval -- not read"; exit 3; }
import json, sys
m = json.load(open(sys.argv[1]))
sys.exit(0 if m.get("split") == "test" and m.get("n") == 150 else 1)
PY
  ln -s "$d" $T/$r
done
echo "# DT-006 Stage 1c test-task read against the UNTRAINED model (lock amendment 18, descriptive): $CAND, untrained / CoT-KD (bf16) s0 / MISTILL(lambda $LSTAR) s0"
echo "# $(date '+%F %T %Z'); commit $(git rev-parse --short HEAD); read_dt.py sha256 $(sha256sum scripts/read_dt.py | cut -c1-16); src/mistill/metrics.py sha256 $(sha256sum src/mistill/metrics.py | cut -c1-16)"
echo
echo "## compact: Table 2 columns, Delta = paired per-note micro-F1 against the untrained model"
PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference base --student $CAND \
  --compact micro_f1,macro_f1,tail_macro_f1,PSP@15,answer_valid_rate,teacher_trace_ppl_median,LAS,M1_P2C \
  --order ${CAND}__base,${CAND}__vanilla_bf16,${CAND}__mech_l${LSTAR}
echo
echo "## grouped tables and every paired metric against the untrained model"
PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference base --student $CAND --markdown \
  --order ${CAND}__base,${CAND}__vanilla_bf16,${CAND}__mech_l${LSTAR} --out $A/REBUTTAL/DT-006-STAGE1C/read_task_base_${CAND}.json
