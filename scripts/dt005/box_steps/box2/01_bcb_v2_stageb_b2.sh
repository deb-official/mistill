#!/bin/bash
# DT-005 step (box2): the programming screen's one documented revision (bigcodebench_v2) on FRESH tasks dev_order[130:180] (b2):
# Stage B (teacher + untrained student, pack, events) + the audit sheet; execution on AICR after the pull
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; B=$D/data/bigcodebench/screen/b2; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $B/manifest.jsonl || { echo "b2 not staged"; exit 2; }
TASK=bigcodebench_v2 TAG=b2 DATA=$B bash scripts/dt005/dt005_stageb.sbatch
n=$(ls $D/artifacts/DT-005/bigcodebench_v2/TR-b2/generations | wc -l); echo "teacher generations $n"; [ "$n" -ge 50 ] || exit 4
python scripts/dt005/event_audit_sheet.py --task bigcodebench_v2 --data $B --run $D/artifacts/DT-005/bigcodebench_v2/TR-b2 \
  --model $D/models/Qwen3-14B --out $D/artifacts/DT-005/bigcodebench_v2/audit_b2 --n 40 --per-input 2
