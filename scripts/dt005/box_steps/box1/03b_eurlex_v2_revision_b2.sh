#!/bin/bash
# DT-005 step: EURLEX's one documented revision (eurlex_v2 = prompt v2 + ls-v2), on FRESH inputs screen_pool[130:180] (b2), plus the
# assessment batch b1 re-rendered under v2 (b1v2, for a v2 Stage C) -> Stage B on b2 -> the audit sheet (40, <= 2 / input)
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home
D=$HOME/mistill; E=$D/data/eurlex57k; cd $D/repo; source $D/envs/mistill/bin/activate
for spec in "b2 130 50" "b1v2 50 80"; do set -- $spec
  [ -s $E/screen_v2/$1/manifest.jsonl ] || python scripts/dt005/render_screen.py --task eurlex_v2 --raw $E/raw --source-split dev \
     --pool-list $E/split_dev_v1/screen_pool.txt --ranking $E/retrieval_v1/screen_pool_top500.jsonl --taxonomy $E/taxonomy/eurovoc_4.24.json \
     --k 150 --doc-tokens 3000 --offset $2 --n $3 --tok $D/models/Qwen3-14B --out $E/screen_v2/$1 | grep -E "prompt_version|adapter|prompt_tokens|truncated|gold_"
done
TASK=eurlex_v2 TAG=b2 DATA=$E/screen_v2/b2 bash scripts/dt005/dt005_stageb.sbatch
python scripts/dt005/event_audit_sheet.py --task eurlex_v2 --data $E/screen_v2/b2 --run $D/artifacts/DT-005/eurlex_v2/TR-b2 \
  --model $D/models/Qwen3-14B --out $D/artifacts/DT-005/eurlex_v2/audit_b2 --n 40 --per-input 2
