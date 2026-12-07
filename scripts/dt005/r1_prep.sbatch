#!/bin/bash
#SBATCH -p cpu -c 8 --mem=32G -t 01:30:00 -J dt005_r1 -o ${AICR_DURABLE}/artifacts/DT-005/_logs/dt005_r1_%j.log
# DT-005 (record §6.5): the declared first-mention revisions on AICR CPU -- the adapter tests with the real tokenizer, the attribute
# kinds from the evaluation image (bcb/api_kinds.sh: containment probe first), then the population change on the existing
# development runs (r1_population.py). No model runs.
set -uo pipefail
D=${AICR_DURABLE}; A=$D/artifacts/DT-005; cd $D/repo; source $D/envs/mistill/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "[$(date -Is)] $(hostname) repo $(git rev-parse --short HEAD)"
python tests/test_task_labelset.py | tail -1
BCB_TOK=$D/models/Qwen3-14B python tests/test_task_bigcodebench.py | tail -3
bash scripts/dt005/bcb/api_kinds.sh || { echo "api_kinds failed"; exit 4; }
python scripts/dt005/r1_population.py --artifacts $A --data $D/data --tok $D/models/Qwen3-14B --out $A/R1_POPULATION; echo "population rc=$?"
echo "[$(date -Is)] R1_PREP_DONE"
