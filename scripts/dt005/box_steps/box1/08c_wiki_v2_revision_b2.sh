#!/bin/bash
# DT-005 step: Wikipedia's documented revision (wikiseealso_v2) on FRESH inputs screen_pool[130:180] (b2) + the assessment batch
# re-rendered (b1v2), rendered on the box (every Wikipedia input lives here) -> Stage B on b2 -> the audit sheet
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home
D=$HOME/mistill; W=$D/data/wikiseealso; cd $D/repo; source $D/envs/mistill/bin/activate
for f in queries_screen_pool.jsonl.gz labels_trnlead.jsonl.gz retrieval_title_screen_pool_top1000.jsonl.gz; do test -s $W/screen_v1/$f || { echo "missing $f"; exit 2; }; done
for spec in "b2 130 50" "b1v2 50 80"; do set -- $spec
  [ -s $W/screen_v2/$1/manifest.jsonl ] || python scripts/dt005/render_screen.py --task wikiseealso_v2 --pool $W/screen_v1 --rep title --k 200 --doc-tokens 1500 \
     --offset $2 --n $3 --tok $D/models/Qwen3-14B --out $W/screen_v2/$1 | grep -E "prompt_version|adapter|prompt_tokens|truncated|gold_"
  test -s $W/screen_v2/$1/manifest.jsonl || { echo "render $1 failed"; exit 2; }
done
TASK=wikiseealso_v2 TAG=b2 DATA=$W/screen_v2/b2 bash scripts/dt005/dt005_stageb.sbatch
python scripts/dt005/event_audit_sheet.py --task wikiseealso_v2 --data $W/screen_v2/b2 --run $D/artifacts/DT-005/wikiseealso_v2/TR-b2 \
  --model $D/models/Qwen3-14B --out $D/artifacts/DT-005/wikiseealso_v2/audit_b2 --n 40 --per-input 2
