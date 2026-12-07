#!/bin/bash
#SBATCH -p cpu -c 4 --mem=48G -t 01:00:00 -J dt005_gprep -o ${AICR_DURABLE}/artifacts/DT-005/_logs/dt005_gates_prep_%j.log
# DT-005 (the author's gates, 2026-10-28; record §6.5): inputs for gates 1-4, all model-free -- the b0 + b2 ranking view (data + the teacher's
# runs, symlinks); the fresh characterization-confirmation renders, allocated before any output (EURLEX screen_pool[220:320] -> conf;
# programming heldout_v1 "confirmation" [32:132] -> conf); the frozen pilot training set (KodCode render, the declared rule, [0:2000] ->
# kodcode/train2k). No model runs.
set -uo pipefail
D=${AICR_DURABLE}; A=$D/artifacts/DT-005; E=$D/data/eurlex57k; B=$D/data/bigcodebench; cd $D/repo; source $D/envs/mistill/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "[$(date -Is)] $(hostname) repo $(git rev-parse --short HEAD)"
[ -s $B/screen/b02/manifest.jsonl ] || python scripts/dt005/combine_batches.py --data-out $B/screen/b02 --data $B/screen/b0 $B/screen/b2 \
  --run-out $A/bigcodebench/TR-b02 --runs $A/bigcodebench/TR-b0 $A/bigcodebench_v2/TR-b2
[ -s $E/screen/conf/manifest.jsonl ] || python scripts/dt005/render_screen.py --task eurlex --raw $E/raw --source-split dev \
  --pool-list $E/split_dev_v1/screen_pool.txt --ranking $E/retrieval_v1/screen_pool_top500.jsonl --taxonomy $E/taxonomy/eurovoc_4.24.json \
  --k 150 --doc-tokens 3000 --offset 220 --n 100 --tok $D/models/Qwen3-14B --out $E/screen/conf | grep -E "prompt_tokens|truncated|gold_"
[ -s $B/screen/conf/manifest.jsonl ] || python scripts/dt005/bcb/render_bcb.py --bcb $B --canonical $A/code/canonical --tok $D/models/Qwen3-14B \
  --take heldout_v1:confirmation --out $B/screen/conf | grep -E '"n"|prompt_tokens'
[ -s $B/kodcode/train2k/manifest.jsonl ] || python scripts/dt005/bcb/render_kodcode.py --bcb $B --tok $D/models/Qwen3-14B --offset 0 --n 2000 \
  --out $B/kodcode/train2k | grep -E '"n"|subsets|prompt_tokens|below_max_cos' -A2 | head -12
wc -l $B/screen/b02/manifest.jsonl $E/screen/conf/manifest.jsonl $B/screen/conf/manifest.jsonl $B/kodcode/train2k/manifest.jsonl
cmp <(head -100 $B/kodcode/train2k/manifest.jsonl | python -c "import sys,json;[print(json.loads(l)['example_id']) for l in sys.stdin]") \
    <(python -c "import sys,json;[print(json.loads(l)['example_id']) for l in open('$B/kodcode/smoke/manifest.jsonl')]") && echo "train2k[0:100] = the smoke set"
sha256sum $B/kodcode/train2k/manifest.jsonl $E/screen/conf/manifest.jsonl $B/screen/conf/manifest.jsonl
echo "[$(date -Is)] GATES_PREP_DONE"
