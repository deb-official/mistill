#!/bin/bash
# DT-005 step: the EURLEX P2C audit sheet (40 sampled events, <= 2 per input, seed 20261027) from the Stage-B teacher traces
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; cd $D/repo; source $D/envs/mistill/bin/activate
python scripts/dt005/event_audit_sheet.py --task eurlex --data $D/data/eurlex57k/screen/b0 --run $D/artifacts/DT-005/eurlex/TR-b0 \
  --model $D/models/Qwen3-14B --out $D/artifacts/DT-005/eurlex/audit_b0 --n 40 --per-input 2
