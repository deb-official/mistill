#!/bin/bash
# DT-012 lock (PLAN/DT-012-CONTROLS.md §7): written ONCE per box after staging and before its first training. The code every cell runs
# or imports (repo-relative) and the inputs that define the cells (absolute). lock.py never rewrites an existing lock.
#   bash scripts/dt012/lock_dt012.sh
set -euo pipefail
cd ~/mistill/repo; source ~/mistill/envs/mistill/bin/activate
D=~/mistill; A=$D/artifacts
CODE=$(ls scripts/dt012/*.sh scripts/dt007/lock.py scripts/train_student.py scripts/eval_student.py scripts/eval_mechanism.py scripts/vllm_generate.py \
  scripts/las_simulator.py scripts/attribute_heads.py slurm/*.sh slurm/*.sbatch \
  src/mistill/*.py PLAN/DT-012-CONTROLS.md)
IN="$A/DT-001/targets_mech_dtk/mech_config.json $D/data/mimic4/dtk/manifest.jsonl $D/data/mimic4/tr006k/manifest.jsonl
 $A/HD-S-SmolLM3-3B/head_sets_contrast.json $A/HD-S-Qwen3-4B/head_sets_contrast.json $A/DT-000/las_sim/final/config.json"
mkdir -p $A/DT-012
python scripts/dt007/lock.py write --out $A/DT-012/LOCK.json --repo . --rule "PLAN/DT-012-CONTROLS.md Parts P, S, I (pre-registered 2026-12-15)" --code $CODE --inputs $IN
python -c "import json;d=json.load(open('$A/DT-012/LOCK.json'));print('LOCKED', d['created'], len(d['code_sha256']), 'code', len(d['input_sha256']), 'inputs')"
