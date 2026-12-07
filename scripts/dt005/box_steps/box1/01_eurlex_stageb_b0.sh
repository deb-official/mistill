#!/bin/bash
# DT-005 step: EURLEX Stage B (b0, 50 inputs): teacher + untrained student traces, pack, events
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box
cd $HOME/mistill/repo && TASK=eurlex TAG=b0 DATA=$HOME/mistill/data/eurlex57k/screen/b0 bash scripts/dt005/dt005_stageb.sbatch
