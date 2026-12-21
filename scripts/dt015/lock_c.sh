#!/bin/bash
# DT-015 LOCK_C (PLAN/DT-015-PLACEBO-R6.md §2 + amendments 1-3): written ONCE on one box (layout ~/dt015/mistill, identical on
# every box), copied to the others and checked there before each stage; before the placebo pass and any C training.
set -euo pipefail
D=$HOME/dt015/mistill; A=$D/artifacts; cd $D/repo
CODE=$(ls scripts/dt015/placebo.py scripts/dt015/train_placebo.py scripts/dt015/match_check.py scripts/dt015/read_c.py scripts/dt015/box_cell_c.sh scripts/dt015/box_pass.sh scripts/dt015/hub_c.sh scripts/dt015/pullback_c.sh \
  scripts/dt015/box_setup.sh scripts/dt015/lock_c.sh scripts/dt007/lock.py scripts/dt012/read_t.py scripts/train_student.py scripts/precompute_targets.py \
  scripts/attribute_heads.py scripts/read_attribution.py scripts/read_knockin.py scripts/knockin_bins.py scripts/eval_student.py scripts/eval_mechanism.py scripts/vllm_generate.py scripts/las_simulator.py \
  scripts/m4_paired.py scripts/read_mech.py scripts/boot_corpus_f1.py slurm/*.sh slurm/*.sbatch src/mistill/*.py src/mistill/tasks/*.py \
  tests/test_dt015.py tests/test_dt015_check.py PLAN/DT-015-PLACEBO-R6.md)
IN="$A/DT-001/targets_mech_dtk/mech_config.json $D/data/mimic4/dtk/manifest.jsonl $A/HD-002/head_sets_contrast.json $A/HD-002/head_sets_locus.json
 $A/HD-S-SmolLM3-3B/head_sets_contrast.json $A/DT-000/las_sim/final/config.json $A/DT-001/runs/SmolLM3-3B__mech_attn__s0/config.json"
mkdir -p $A/DT-015
$D/envs/mistill/bin/python scripts/dt007/lock.py write --out $A/DT-015/LOCK_C.json --repo . --rule "PLAN/DT-015-PLACEBO-R6.md §2 + amendments 1-3 (run C), before the placebo pass and any C training" --code $CODE --inputs $IN
sha256sum $A/DT-015/LOCK_C.json
