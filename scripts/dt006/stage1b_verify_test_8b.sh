#!/bin/bash
# DT-006 Qwen3-8B, lock PLAN/locks/DT-006-8B-OWNHEADS.lock.json amendment_1 (descriptive): verify_val_icd.py on one Qwen3-8B test eval
# before any task read uses it -- the six trained arms' Stage 1 test evals (jobs 1594736-41, log prefix s1e) and the untrained model's
# (log prefix s1btest). Decoding as every Qwen3-8B eval: vLLM, T 0.6, top-p 0.95, top-k 20, 16,384 new tokens, eval seed 0, YaRN 2.0.
# Writes the record artifacts/DT-001/eval/_verify/<run>_test.json (never overwrites one) and exits 0 on PASS.
#   source slurm/site-aicr.sh && srun -p cpu -c 2 --mem=8G -t 00:15:00 bash scripts/dt006/stage1b_verify_test_8b.sh <run> <jobid> <log prefix>
set -euo pipefail
D="${MISTILL_DURABLE:?source the site file of the cluster first}"; A=$D/artifacts
R="$1"; J="$2"; P="$3"
L=/scratch/$USER/mistill/slurmlogs
case "$R" in
  Qwen3-8B__base__s0) MODEL=$D/models/Qwen3-8B ;;
  Qwen3-8B__vanilla_bf16__s[01]|Qwen3-8B__mech_l0.1__s[01]|Qwen3-8B__mech_randheads_pool0_l0.1__s[01]) MODEL=$A/DT-001/runs/$R/final ;;
  *) echo "not a Qwen3-8B test eval of amendment_1: $R"; exit 2 ;;
esac
REC=$A/DT-001/eval/_verify/${R}_test.json
[ -e "$REC" ] && { echo "$REC exists -- no record is overwritten"; exit 3; }
for f in "$L/${P}_${R}.${J}.out" "$L/${P}_${R}.${J}.err"; do [ -f "$f" ] || { echo "missing log $f"; exit 3; }; done
cd $D/repo; source $D/envs/mistill/bin/activate
set +e
python scripts/dt006/verify_val_icd.py --eval-dir $A/DT-001/eval/$R --data $D/data/mimic4/dtk --split test --seed 0 --yarn-factor 2.0 \
  --model "$MODEL" --m1 --log "$L/${P}_${R}.${J}.out" --log "$L/${P}_${R}.${J}.err" --record "$REC" > /dev/null 2>&1
rc=$?
set -e
python - "$REC" "$R" "$rc" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"{sys.argv[2]}: verify rc={sys.argv[3]} verdict {r['verdict']} | failed {r.get('failed')} | n {r.get('n')} | split_ids {r.get('split_ids')} "
      f"| seed/meta/token mismatches {r.get('seed_mismatch')} {r.get('meta_decoding_mismatch')} {r.get('token_mismatch')}")
if r["verdict"] == "PASS":
    print(f"{sys.argv[2]}: micro_f1 {r['micro_f1']:.4f} answer_valid_rate {r['answer_valid_rate']:.3f} M1 P2C {r.get('m1_p2c')}")
PY
exit $rc
