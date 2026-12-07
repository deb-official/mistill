#!/bin/bash
# DT-005 step (additional test 1): the untrained Qwen3-4B's headroom at EURLEX's contrastive events (M1 + its own-heads assay)
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box
D=$HOME/mistill; cd $D/repo
test -s $D/artifacts/DT-005/eurlex/HD-rank-b0/head_sets_contrast.json || { echo "EURLEX Stage C did not run; headroom skipped"; exit 3; }
KI_LIMIT=40 TASK=eurlex RTAG=b0 ATAG=b1 STUDENT=Qwen3-4B DATA_ROOT=$D/data/eurlex57k/screen bash scripts/dt005/dt005_headroom.sbatch
