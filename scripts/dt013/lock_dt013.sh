#!/bin/bash
# DT-013 lock (PLAN/DT-013-MCD.md §4, §10): written ONCE, from the clone the cells run, before stage 1's first output. The code every
# cell runs or imports (repo-relative) and the inputs that define the cells (absolute), as DT-012's lock. lock.py never rewrites a lock.
#   MISTILL_DURABLE=/work/.../mistill bash scripts/dt013/lock_dt013.sh        (on AICR: inside a cpu job, scripts/dt013/aicr_launch.sh)
set -euo pipefail
cd "$(dirname "$0")/../.."
D="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; A=$D/artifacts
source "$D/envs/mistill/bin/activate"
CODE=$(ls scripts/dt013/*.py scripts/dt013/*.sh scripts/dt013/*.sbatch third_party/mcd/*.py third_party/mcd/LICENSE third_party/mcd/NOTICE \
  scripts/dt007/lock.py scripts/train_student.py scripts/eval_student.py scripts/eval_mechanism.py scripts/vllm_generate.py \
  scripts/las_simulator.py scripts/attribute_heads.py slurm/*.sh slurm/*.sbatch src/mistill/*.py PLAN/DT-013-MCD.md)
IN="$A/DT-001/targets_mech_dtk/mech_config.json $D/data/mimic4/dtk/manifest.jsonl $A/HD-S-Qwen3-4B/head_sets_contrast.json
 $A/DT-000/las_sim/final/config.json $A/DT-001/runs/Qwen3-4B__vanilla_bf16__s0/config.json $A/DT-001/runs/Qwen3-4B__mech__s0/config.json
 $D/models/Qwen3-4B/config.json $D/models/Qwen3-14B/config.json"
mkdir -p "$A/DT-013"
python scripts/dt007/lock.py write --out "$A/DT-013/LOCK.json" --repo . \
  --rule "PLAN/DT-013-MCD.md (pre-registered 2026-12-16; alpha by the §5.3 rule on smoke jobs 2206654 / 2207757)" --code $CODE --inputs $IN
python -c "import json,hashlib;p='$A/DT-013/LOCK.json';d=json.load(open(p));print('LOCKED', d['created'], d['code_commit'][:7], len(d['code_sha256']), 'code', len(d['input_sha256']), 'inputs, sha256', hashlib.sha256(open(p,'rb').read()).hexdigest())"
