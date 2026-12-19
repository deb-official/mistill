#!/bin/bash
# DT-015 run C, on the hub box once all six pass shards are gathered: placebo.py check -> placebo_check.json and match_check.py
# (12 CPU shards, merged) -> placebo_match.json, both must PASS (lead's decision 2; a FAIL stops run C); then a sha256 manifest of the set.
set -uo pipefail
D=$HOME/dt015/mistill; A=$D/artifacts; cd $D/repo; L=$D/logs; mkdir -p $L $A/DT-015/match_parts
PY=$D/envs/mistill/bin/python; stamp () { date '+%F %T %Z'; }; P=$A/DT-015/targets_mech_dtk_placebo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
       PYTHONPATH="$D/repo/src:$D/repo/scripts"
$PY scripts/dt007/lock.py check --lock $A/DT-015/LOCK_C.json --repo . > $L/lockcheck_hub.log 2>&1 || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }
echo "[$(stamp)] HUB_START notes=$(ls $P/*.mech.pt | wc -l)"
$PY scripts/dt015/placebo.py check --ranked $A/DT-001/targets_mech_dtk --placebo $P --out $A/DT-015/placebo_check.json > $L/placebo_check.log 2>&1
echo "[$(stamp)] CHECK rc=$? verdict=$($PY -c "import json;print(json.load(open('$A/DT-015/placebo_check.json'))['verdict'])")"
N=12; parts=""
for i in $(seq 0 $((N-1))); do
  $PY scripts/dt015/match_check.py --ranked $A/DT-001/targets_mech_dtk --placebo $P --data $D/data/mimic4/dtk --traces $A/TR-008 \
      --student $D/models/SmolLM3-3B --seeds 0,1,2 --shard $i/$N --out $A/DT-015/match_parts/part$i.json > $L/match_$i.log 2>&1 &
  parts="$parts${parts:+,}$A/DT-015/match_parts/part$i.json"
done; wait
$PY scripts/dt015/match_check.py --merge "$parts" --out $A/DT-015/placebo_match.json > $L/match_merge.log 2>&1
echo "[$(stamp)] MATCH rc=$? verdict=$($PY -c "import json;print(json.load(open('$A/DT-015/placebo_match.json'))['verdict'])")"
(cd $P && sha256sum mech_config.json *.mech.pt) > $A/DT-015/placebo_set.sha256
echo "[$(stamp)] HUB_DONE manifest=$(sha256sum < $A/DT-015/placebo_set.sha256 | cut -c1-16) files=$(wc -l < $A/DT-015/placebo_set.sha256)"
