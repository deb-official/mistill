#!/bin/bash
# DT-005 step: EURLEX's documented revision on the FRESH batch b2 (rendered on AICR under eurlex_v2 = prompt v2 + ls-v2, staged):
# Stage B (teacher + untrained student, pack, events) -> the audit sheet (40, <= 2 per input, seed 20261027)
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; E=$D/data/eurlex57k; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $E/screen_v2/b2/manifest.jsonl || { echo "b2 not staged"; exit 2; }
TASK=eurlex_v2 TAG=b2 DATA=$E/screen_v2/b2 bash scripts/dt005/dt005_stageb.sbatch
python scripts/dt005/event_audit_sheet.py --task eurlex_v2 --data $E/screen_v2/b2 --run $D/artifacts/DT-005/eurlex_v2/TR-b2 \
  --model $D/models/Qwen3-14B --out $D/artifacts/DT-005/eurlex_v2/audit_b2 --n 40 --per-input 2
