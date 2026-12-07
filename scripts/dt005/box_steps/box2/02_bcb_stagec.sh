#!/bin/bash
# DT-005 step (box2): programming Stage C on the STRUCTURAL (v1) events -- heads ranked on b0's teacher traces (staged from AICR),
# knock-in / necessity on the disjoint b1 (first 40 inputs)
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box
D=$HOME/mistill; cd $D/repo
test -s $D/artifacts/DT-005/bigcodebench/TR-b0/PACK.json || { echo "TR-b0 not staged"; exit 2; }
KI_LIMIT=40 TASK=bigcodebench RTAG=b0 ATAG=b1 DATA_ROOT=$D/data/bigcodebench/screen bash scripts/dt005/dt005_stagec.sbatch
