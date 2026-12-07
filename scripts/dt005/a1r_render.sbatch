#!/bin/bash
#SBATCH -p cpu -c 4 --mem=16G -t 00:30:00 -J dt005_a1r -o ${AICR_DURABLE}/artifacts/DT-005/_logs/dt005_a1r_render_%j.log
# DT-005 (record §6.5): the fresh A1 audit inputs of the r1 extractors, as declared before any output -- the held-out order and allocation
# (bcb/heldout_order.py), programming a1r = usable dev [180:198] + heldout_v1 dev_audit_r1 (32), EURLEX a1r = screen_pool[180:220].
# CPU only: renders, no model runs.
set -uo pipefail
D=${AICR_DURABLE}; A=$D/artifacts/DT-005; E=$D/data/eurlex57k; B=$D/data/bigcodebench; cd $D/repo; source $D/envs/mistill/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "[$(date -Is)] $(hostname) repo $(git rev-parse --short HEAD)"
[ -s $B/split_v1/heldout_order_v1.json ] || python -I scripts/dt005/bcb/heldout_order.py --bcb $B --canonical $A/code/canonical
sha256sum $B/split_v1/heldout_order_v1.json
[ -s $B/screen/a1r/manifest.jsonl ] || python scripts/dt005/bcb/render_bcb.py --bcb $B --canonical $A/code/canonical --tok $D/models/Qwen3-14B \
  --take dev:180:198 --take heldout_v1:dev_audit_r1 --out $B/screen/a1r | grep -E '"n"|take|prompt_tokens'
[ -s $E/screen/a1r/manifest.jsonl ] || python scripts/dt005/render_screen.py --task eurlex --raw $E/raw --source-split dev \
  --pool-list $E/split_dev_v1/screen_pool.txt --ranking $E/retrieval_v1/screen_pool_top500.jsonl --taxonomy $E/taxonomy/eurovoc_4.24.json \
  --k 150 --doc-tokens 3000 --offset 180 --n 40 --tok $D/models/Qwen3-14B --out $E/screen/a1r | grep -E "prompt_version|adapter|prompt_tokens|truncated|gold_"
wc -l $B/screen/a1r/manifest.jsonl $E/screen/a1r/manifest.jsonl; ls $B/screen/a1r/api_kinds.json
echo "[$(date -Is)] A1R_RENDER_DONE"
