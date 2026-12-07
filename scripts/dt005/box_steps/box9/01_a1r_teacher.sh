#!/bin/bash
# DT-005 record §6.5 (your §7.4: audit the r1 extractor revisions on fresh inputs): the teacher's traces with the frozen Stage B decoding on
# EURLEX a1r = screen_pool[180:220] and programming a1r = usable dev [180:198] + heldout_v1 dev_audit_r1 (32), packed, with the r1 event
# coverage (eurlex_to_r1 / bigcodebench_tci_r1). Teacher only; the A1 audit sheets are built on AICR after the pull-back.
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; cd $D/repo; source $D/envs/mistill/bin/activate
for p in eurlex57k/screen/a1r/candidates.json bigcodebench/screen/a1r/api_kinds.json; do test -s $D/data/$p || { echo "$p not staged"; exit 2; }; done
ROLES=TR TASK=eurlex TAG=a1r DATA=$D/data/eurlex57k/screen/a1r EVENTS_TASK=eurlex_to_r1 bash scripts/dt005/dt005_stageb.sbatch
ROLES=TR TASK=bigcodebench TAG=a1r DATA=$D/data/bigcodebench/screen/a1r EVENTS_TASK=bigcodebench_tci_r1 bash scripts/dt005/dt005_stageb.sbatch
