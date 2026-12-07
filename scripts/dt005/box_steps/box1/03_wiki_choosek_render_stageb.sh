#!/bin/bash
# DT-005 step: the frozen K rule on ret_val -> render the Wikipedia b0 (50) / b1 (80) batches at that K and representation
# (article cut at 1,500 tokens) -> Wikipedia Stage B on b0
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home
D=$HOME/mistill; W=$D/data/wikiseealso; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $W/screen_v1/retrieval_results.json || { echo "no retrieval results"; exit 2; }
python scripts/dt005/wiki/choose_k.py --data $W/screen_v1 --tok $D/models/Qwen3-14B || exit 2
K=$(python -c "import json; print(json.load(open('$W/screen_v1/K_CHOICE.json'))['chosen']['K'])"); REP=$(python -c "import json; print(json.load(open('$W/screen_v1/K_CHOICE.json'))['chosen']['rep'])")
echo "K=$K REP=$REP"
for spec in "b0 0 50" "b1 50 80"; do set -- $spec
  [ -s $W/screen/$1/manifest.jsonl ] || python scripts/dt005/render_screen.py --task wikiseealso --pool $W/screen_v1 --rep $REP --k $K --doc-tokens 1500 \
     --offset $2 --n $3 --tok $D/models/Qwen3-14B --out $W/screen/$1 | grep -E "prompt_tokens|truncated|gold_"
done
TASK=wikiseealso TAG=b0 DATA=$W/screen/b0 bash scripts/dt005/dt005_stageb.sbatch
