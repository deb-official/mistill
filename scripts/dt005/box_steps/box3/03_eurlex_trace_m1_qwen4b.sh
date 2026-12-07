#!/bin/bash
# DT-005 step (box3, additional test 2026-10-27 06:52): EURLEX at the TRACE site (eurlex_t = eurlex ls-v1 + events at each concept's first
# naming in the reasoning, the clinical site; code e41ff67, tests 12 / 12): M1 (teacher-forced margin agreement at the teacher's events) on
# b0 / b1 for Qwen3-4B (moved from box4 to idle box3, 06:56). Reading fixed before the run (record 4.8): room if M1 at P2C@trace <= 0.85, none if >= 0.95. Outputs carried for the
# pull under bigcodebench_tci/_carry/eurlex_t/ (merged into artifacts/DT-005/eurlex_t/ on AICR).
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; A=$D/artifacts/DT-005/eurlex; O=$D/artifacts/DT-005/bigcodebench_tci/_carry/eurlex_t; cd $D/repo; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn; mkdir -p $O
for S in Qwen3-4B; do
  MODE=$([ "$S" = SmolLM3-3B ] && echo token || echo char)
  for B in b0 b1; do
    test -s $A/TR-$B/PACK.json -a -s $D/models/$S/config.json || { echo "$S $B: inputs not staged"; continue; }
    [ -f $O/M1-$S-$B/mechanism.json ] || PYTHONPATH=$HFPP python scripts/eval_mechanism.py --task eurlex_t --model $D/models/$S --data $D/data/eurlex57k/screen/$B --traces $A/TR-$B --split dev --out $O/M1-$S-$B --event-mode $MODE
    python3 -c "import json; j=json.load(open('$O/M1-$S-$B/mechanism.json')); print('M1 $S $B', {k: (j[k]['n_events'], round(j[k]['frac_positive'], 3), round(j[k]['median_margin'], 2)) for k in j if isinstance(j[k], dict) and j[k].get('n_events')})"
  done
done
echo "[$(date -Is)] DT005_EURLEX_T_M1_DONE"
