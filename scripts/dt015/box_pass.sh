#!/bin/bash
# DT-015 run C placebo pass, one shard per box (PLAN §2.1, amendment 3; G = 16): checks LOCK_C, then writes its shard of
# artifacts/DT-015/targets_mech_dtk_placebo. Usage: SHARD=i/6 GPU=0 bash scripts/dt015/box_pass.sh
set -uo pipefail
D=$HOME/dt015/mistill; A=$D/artifacts; cd $D/repo; L=$D/logs; mkdir -p $L
PY=$D/envs/mistill/bin/python; stamp () { date '+%F %T %Z'; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       PYTHONPATH="$D/repo/src:$D/repo/scripts"
$PY scripts/dt007/lock.py check --lock $A/DT-015/LOCK_C.json --repo . > $L/lockcheck_pass.log 2>&1 || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }
echo "[$(stamp)] PASS_START shard ${SHARD:?}"
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY scripts/dt015/placebo.py pass --ranked $A/DT-001/targets_mech_dtk --data $D/data/mimic4/dtk --traces $A/TR-008 \
  --model $D/models/Qwen3-14B --students $D/models/SmolLM3-3B --head-sets $A/HD-002/head_sets_contrast.json \
  --locus-sets $A/HD-002/head_sets_locus.json --gap 16 --shard "$SHARD" --out $A/DT-015/targets_mech_dtk_placebo > $L/pass_${SHARD/\//of}.log 2>&1
rc=$?; echo "[$(stamp)] PASS_END shard $SHARD rc=$rc files=$(ls $A/DT-015/targets_mech_dtk_placebo/*.mech.pt 2>/dev/null | wc -l)"
