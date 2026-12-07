#!/bin/bash
# DT-005 gate 1 on a rented box (the AICR copies 1559651-1559653 are cancelled while still pending if this box starts first): the b0 + b2
# view, then gate1_teacher.sbatch for EURLEX and programming, then the untrained Qwen3-4B's r1 own-heads ranking / assessment / M1 (the
# r1 teacher-student comparison; pilot_eval.sbatch RUN=base).
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home
D=$HOME/mistill; A=$D/artifacts/DT-005; B=$D/data/bigcodebench; cd $D/repo; source $D/envs/mistill/bin/activate
python scripts/dt005/combine_batches.py --data-out $B/screen/b02 --data $B/screen/b0 $B/screen/b2 --run-out $A/bigcodebench/TR-b02 --runs $A/bigcodebench/TR-b0 $A/bigcodebench_v2/TR-b2
TASK=eurlex bash scripts/dt005/gate1_teacher.sbatch
TASK=bigcodebench bash scripts/dt005/gate1_teacher.sbatch
RUN=base STEPS="rank assess m1" bash scripts/dt005/pilot_eval.sbatch
