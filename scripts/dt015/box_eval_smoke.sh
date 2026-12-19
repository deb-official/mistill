#!/bin/bash
# DT-015 vLLM eval-environment smoke on a C box, before any training there (lead's decision 6): base SmolLM3-3B, 2 test notes,
# the same dt_eval_body.sh call box_cell_c.sh makes; writes to artifacts/DT-015/smoke_eval (never read as a result).
set -uo pipefail
D=$HOME/dt015/mistill; cd $D/repo; L=$D/logs; mkdir -p $L
export MISTILL_DURABLE="$D" MISTILL_ROOT="$D" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false \
       PYTHONPATH="$D/repo/src:$D/repo/scripts"
source "$D/envs/mistill/bin/activate"
rm -rf "$D/artifacts/DT-015/smoke_eval/eval/base_smol"
env CUDA_VISIBLE_DEVICES=0 SLURM_JOB_ID="smoke$$" OUT_ROOT=DT-015/smoke_eval RUN_NAME=base_smol MODEL_PATH="$D/models/SmolLM3-3B" SRC_DATA=dtk SRC_RUN=TR-008 \
    SPLIT=test THINKING=1 EVENT_MODE=token YARN_FACTOR=1.0 STOP_AFTER=0 LIMIT=2 bash slurm/dt_eval_body.sh > $L/eval_smoke.log 2>&1
rc=$?; E=$D/artifacts/DT-015/smoke_eval/eval/base_smol
grep -q "falling back to HF generate" $L/eval_smoke.log && echo "SMOKE_EVAL_FAILED HF fallback" && exit 1
for f in metrics.json las.json mechanism.json; do [ -f $E/$f ] || { echo "SMOKE_EVAL_FAILED missing $f rc=$rc"; exit 1; }; done
echo "SMOKE_EVAL_OK rc=$rc $(date '+%F %T %Z')"
