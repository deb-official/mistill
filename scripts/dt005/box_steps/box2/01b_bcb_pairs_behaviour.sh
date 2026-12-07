#!/bin/bash
# DT-005 step (box2, additional test): teacher + untrained student on the 5 requirement-change pairs (original and derived prompts x 4
# samples) -- does the API choice change with the requirement? (execution + reading on AICR after the pull)
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; B=$D/data/bigcodebench/pairs_dev_v1/screen; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $B/manifest.jsonl || { echo "pairs not staged"; exit 2; }
TASK=bigcodebench TAG=pairs DATA=$B bash scripts/dt005/dt005_stageb.sbatch
