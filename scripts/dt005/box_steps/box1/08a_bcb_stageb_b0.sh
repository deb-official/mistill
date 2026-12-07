#!/bin/bash
# DT-005 step: programming (BigCodeBench) Stage B on b0 (dev_order[0:50] minus the two canonical non-passers): teacher + untrained student
# traces, pack, events (execution of the programs happens on AICR in the sandbox, after the pull-back), then the P2C audit sheet
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; B=$D/data/bigcodebench/screen/b0; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $B/manifest.jsonl && test -s $B/api_inventory.json || { echo "b0 not staged"; exit 2; }
TASK=bigcodebench TAG=b0 DATA=$B bash scripts/dt005/dt005_stageb.sbatch
python scripts/dt005/event_audit_sheet.py --task bigcodebench --data $B --run $D/artifacts/DT-005/bigcodebench/TR-b0 \
  --model $D/models/Qwen3-14B --out $D/artifacts/DT-005/bigcodebench/audit_b0 --n 40 --per-input 2
