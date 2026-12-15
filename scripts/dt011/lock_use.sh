#!/bin/bash
# DT-011-USE lock (PLAN/DT-011-USE.md §5): written ONCE per box after the smoke, before any real output. The code (repo-relative) and
# every input file the box's arms read (absolute). lock.py never rewrites an existing lock.
#   ARMS="..." bash scripts/dt011/lock_use.sh
set -euo pipefail
cd ~/mistill/repo; source ~/mistill/envs/mistill/bin/activate
D=~/mistill; A=$D/artifacts
CODE=$(ls scripts/dt011/*.py scripts/dt011/*.sh scripts/dt007/evidence_heads.py scripts/dt007/mdace_io.py scripts/dt007/mdace_evidence_heads.py scripts/dt007/lock.py \
  scripts/dt006/codiesp_transfer_read.py scripts/attribute_heads.py scripts/train_student.py src/mistill/*.py src/mistill/tasks/*.py PLAN/DT-011-USE.md)
IN="$D/data/mimic3/mdace/k/evidence.json $D/data/mimic3/mdace/k/manifest.jsonl $D/data/mimic3/mdace/k/BUILD.json $A/DT-007/E/teacher/GEN-mdace/PACK_SUMMARY.json
 $A/DT-001/targets_mech_dtk/mech_config.json $D/data/codiesp/screen/test250/manifest.jsonl $A/DT-006/codiesp/transfer/teacher/GEN-test250/PACK.json"
[ -s $D/data/mimic4/dtk/manifest.jsonl ] && IN="$IN $D/data/mimic4/dtk/manifest.jsonl"
[ -s $A/HD-S-Qwen3-4B/head_sets_contrast.json ] && IN="$IN $A/HD-S-Qwen3-4B/head_sets_contrast.json"
for a in ${ARMS:?}; do
  for f in $A/HD-S-$a/head_sets_contrast.json $A/DT-006/codiesp/transfer/$a/HD-rank-b0/head_sets_contrast_trace.json $A/DT-007/B2/own_rank/$a/HD-rank-b0/head_sets_contrast_trace.json \
           $A/DT-001/runs/$a/config.json $A/DT-000/runs/$a/config.json $A/DT-001/eval/$a/predictions.jsonl $A/DT-000/eval/$a/predictions.jsonl; do
    [ -s $f ] && IN="$IN $f"
  done
done
python scripts/dt007/lock.py write --out $A/DT-011/USE/LOCK.json --repo . --rule "PLAN/DT-011-USE.md (pre-registered 2026-12-15)" --code $CODE --inputs $IN
python -c "import json;d=json.load(open('$A/DT-011/USE/LOCK.json'));print('LOCKED', d['created'], len(d['code_sha256']), 'code', len(d['input_sha256']), 'inputs')"
