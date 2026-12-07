#!/bin/bash
# DT-005 step (box2): the programming P2C assay with the CLINICAL donor rule (bigcodebench_ci: P2 <-> P2C donors) on ALL 80 assessment
# inputs, heads ranked on b0 (the same head_sets_contrast.json) -> HD-assess-b1-ci -> the reader
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$HOME/mistill; A=$D/artifacts/DT-005/bigcodebench; cd $D/repo; source $D/envs/mistill/bin/activate
test -s $A/HD-rank-b0/head_sets_contrast.json || exit 2
PYTHONPATH=$PWD/scripts/dt005/hf_nocudnn python scripts/knockin_bins.py --task bigcodebench_ci --model $D/models/Qwen3-14B --data $D/data/bigcodebench/screen/b1 \
  --run-dir $A/TR-b1 --out $A/HD-assess-b1-ci --sets $A/HD-rank-b0/head_sets_contrast.json --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site final
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir $A/HD-assess-b1-ci --kind $K --out $A/CAUSAL_b1ci_$K; done
