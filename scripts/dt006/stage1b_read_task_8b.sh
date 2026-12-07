#!/bin/bash
# DT-006 Qwen3-8B, lock PLAN/locks/DT-006-8B-OWNHEADS.lock.json amendment_1 (descriptive): the 8B test-task reads with the paper's Table 2
# reader (scripts/read_dt.py, unchanged; per note the seed-averaged difference, bootstrap 95% CI, Wilcoxon p).
#   REF=vanilla_bf16  MISTILL(0.1) and RandHeads(0.1) against CoT-KD (bf16), both seeds. POST-HOC: Stage 1 read the seed means on
#                     2026-10-31 (MISTILL 0.140, CoT-KD 0.155, RandHeads 0.128); the paired statistic was never computed.
#   REF=base          every trained arm against the untrained model's test eval (Qwen3-8B__base__s0), the form of Stage 1c's
#                     amendment-18 reads (Llama-3.1-8B 0.020, DeepSeek-R1-Distill-Llama-8B 0.065 untrained).
# Guards: every compared eval has a PASSing verify_val_icd.py record (stage1b_verify_test_8b.sh) and is a complete 150-note test eval;
# no result file is overwritten. Output: artifacts/REBUTTAL/DT-006-8B/read_task_8b_<REF>.{md,json}.
#   source slurm/site-aicr.sh && REF=vanilla_bf16 srun -p cpu -c 2 --mem=8G -t 00:20:00 bash scripts/dt006/stage1b_read_task_8b.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source the site file of the cluster first}"; A=$D/artifacts
: "${REF:?set REF to vanilla_bf16 or base}"
S=Qwen3-8B
cd $D/repo; source $D/envs/mistill/bin/activate
RUNS="${S}__vanilla_bf16__s0 ${S}__vanilla_bf16__s1 ${S}__mech_l0.1__s0 ${S}__mech_l0.1__s1 ${S}__mech_randheads_pool0_l0.1__s0 ${S}__mech_randheads_pool0_l0.1__s1"
ORDER="${S}__vanilla_bf16,${S}__mech_l0.1,${S}__mech_randheads_pool0_l0.1"
case "$REF" in
  vanilla_bf16) ;;
  base) RUNS="${S}__base__s0 $RUNS"; ORDER="${S}__base,$ORDER" ;;
  *) echo "REF must be vanilla_bf16 or base"; exit 2 ;;
esac
O=$A/REBUTTAL/DT-006-8B/read_task_8b_${REF}
for x in md json; do [ -e "$O.$x" ] && { echo "$O.$x exists -- no result file is overwritten"; exit 3; }; done
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for r in $RUNS; do
  python - "$A/DT-001/eval/_verify/${r}_test.json" <<'PY' || { echo "$r: no PASSing verify record -- not read"; exit 3; }
import json, sys
try:
    sys.exit(0 if json.load(open(sys.argv[1])).get("verdict") == "PASS" else 1)
except OSError:
    sys.exit(1)
PY
  d=$A/DT-001/eval/$r
  for f in metrics.json las.json mechanism.json; do [ -s $d/$f ] || { echo "$r: no $f -- not read"; exit 3; }; done
  python - "$d/metrics.json" <<'PY' || { echo "$r: not a complete 150-note test eval -- not read"; exit 3; }
import json, sys
m = json.load(open(sys.argv[1]))
sys.exit(0 if m.get("split") == "test" and m.get("n") == 150 else 1)
PY
  ln -s "$d" $T/$r
done
{
  echo "# DT-006 Qwen3-8B test-task read (lock PLAN/locks/DT-006-8B-OWNHEADS.lock.json amendment_1, descriptive): reference $REF; arms $ORDER; seeds averaged per note"
  [ "$REF" = vanilla_bf16 ] && echo "# POST-HOC: the seed means were read in Stage 1 (2026-10-31); this paired statistic was computed after them."
  echo "# $(date '+%F %T %Z'); commit $(git rev-parse --short HEAD); read_dt.py sha256 $(sha256sum scripts/read_dt.py | cut -c1-16); src/mistill/metrics.py sha256 $(sha256sum src/mistill/metrics.py | cut -c1-16)"
  echo
  echo "## compact: Table 2 columns, Delta = paired per-note micro-F1 against $REF (seed-averaged per note)"
  PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference $REF --student $S \
    --compact micro_f1,macro_f1,tail_macro_f1,PSP@15,answer_valid_rate,teacher_trace_ppl_median,LAS,M1_P2C --order $ORDER
  echo
  echo "## grouped tables and every paired metric against $REF"
  PYTHONPATH=src python scripts/read_dt.py --eval-dir $T --reference $REF --student $S --markdown --order $ORDER --out $O.json
} > $O.md
echo "wrote $O.md ($(sha256sum $O.md | cut -c1-16)) and $O.json ($(sha256sum $O.json | cut -c1-16))"
