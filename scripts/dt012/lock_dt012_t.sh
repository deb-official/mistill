#!/bin/bash
# DT-012 Part T lock (PLAN/DT-012-T.md §4): written ONCE, in the own tree ($DT012T_ROOT, default ~/dt012t/mistill; every box uses
# the same layout, so the one lock file is copied to each box and checked there), after the target sets, the RandHeads-L pools and the guards
# exist and before the first Part T training. The code every cell runs or imports (repo-relative) and the inputs that define
# the cells (absolute). lock.py never rewrites an existing lock. NOT run until the author has fixed the OPEN choices of §2.
#   bash scripts/dt012/lock_dt012_t.sh
set -euo pipefail
D="${DT012T_ROOT:-$HOME/dt012t/mistill}"; A=$D/artifacts; T=$A/DT-012
cd "$D/repo"; source "$D/envs/mistill/bin/activate"
CODE=$(ls scripts/dt012/box_cell_t.sh scripts/dt012/box_queue_t.sh scripts/dt012/lambda_pullback_t.sh scripts/dt012/t_build.sh scripts/dt012/build_t_targets.py scripts/dt012/t_teacher_pass.py \
  scripts/dt007/lock.py scripts/dt009/target_divergence.py scripts/dt009/splice_kept.py scripts/precompute_targets.py \
  scripts/train_student.py scripts/eval_student.py scripts/eval_mechanism.py scripts/vllm_generate.py scripts/las_simulator.py \
  scripts/attribute_heads.py slurm/*.sh slurm/*.sbatch src/mistill/*.py src/mistill/tasks/*.py tests/test_dt012_t.py PLAN/DT-012-T.md PLAN/DT-012-AMENDMENTS.md)
IN="$A/DT-001/targets_mech_dtk/mech_config.json $D/data/mimic4/dtk/manifest.jsonl $A/HD-002/head_sets_contrast.json $A/HD-002/head_sets_locus.json
 $A/HD-S-SmolLM3-3B/head_sets_contrast.json $A/HD-S-Qwen3-4B/head_sets_contrast.json $A/DT-000/las_sim/final/config.json"
for f in $T/targets_mech_dtk_*/mech_config.json $T/divergence_*.json $T/pools/*.json $T/tattn_ranking.json; do [ -f "$f" ] && IN="$IN $f"; done
python scripts/dt007/lock.py write --out $T/LOCK_T.json --repo . --rule "PLAN/DT-012-T.md (Part T, pre-registered before its first training)" --code $CODE --inputs $IN
python -c "import json;d=json.load(open('$T/LOCK_T.json'));print('LOCKED', d['created'], len(d['code_sha256']), 'code', len(d['input_sha256']), 'inputs')"
