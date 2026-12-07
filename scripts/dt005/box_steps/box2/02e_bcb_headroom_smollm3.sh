#!/bin/bash
# DT-005 step (box2, additional test 1, cross-family): the untrained SmolLM3-3B's headroom at programming's contrastive / API events
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box
D=$HOME/mistill; cd $D/repo
test -s $D/models/SmolLM3-3B/config.json || { echo "SmolLM3 not staged"; exit 2; }
KI_LIMIT=40 TASK=bigcodebench RTAG=b0 ATAG=b1 STUDENT=SmolLM3-3B DATA_ROOT=$D/data/bigcodebench/screen bash scripts/dt005/dt005_headroom.sbatch
