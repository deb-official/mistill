#!/bin/bash
# DT-011-USE on a rented box (PLAN/DT-011-USE.md §5; run log 2026-12-15): one lane = one GPU, its arms in order, each through
# Part A on MDACE, Part A on CodiEsp-X test250 (when the arm has a CodiEsp ranking) and Part B (when it has test generations).
# The lock is checked before EVERY pass; a pass with a DONE marker is skipped.
#   GPU=0 ARMS="Qwen3-4B__mech__s0 ..." bash scripts/dt011/lambda_lane.sh
set -uo pipefail
cd ~/mistill/repo; source ~/mistill/envs/mistill/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
export PYTHONPATH=$PWD/scripts/dt005/hf_nocudnn CUDA_VISIBLE_DEVICES="${GPU:?}"
D=~/mistill; A=$D/artifacts; R=$A/DT-011/USE; LOCK=$R/LOCK.json
GRAD_ARMS=" base-Qwen3-4B Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0 "
lock_ok () { python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(date -Is)] LOCK MISMATCH: stopping"; exit 3; }; }
model_of () { case "$1" in base-Qwen3-4B) echo $D/models/Qwen3-4B ;; teacher) echo $D/models/Qwen3-14B ;; *) m=$A/DT-001/runs/$1/final; [ -d $m ] || m=$A/DT-000/runs/$1/final; echo $m ;; esac; }
for ARM in ${ARMS:?}; do
  M=$(model_of $ARM); echo "[$(date -Is)] $ARM on GPU $GPU model $M"
  if [ $ARM = teacher ]; then PM=(--teacher-config $A/DT-001/targets_mech_dtk/mech_config.json); PC=("${PM[@]}")
  else
    OWN=$A/HD-S-Qwen3-4B__${ARM#Qwen3-4B__}/head_sets_contrast.json; [ $ARM = base-Qwen3-4B ] && OWN=$A/HD-S-Qwen3-4B/head_sets_contrast.json
    CX=$A/DT-006/codiesp/transfer/$ARM/HD-rank-b0/head_sets_contrast_trace.json; [ -s $CX ] || CX=$A/DT-007/B2/own_rank/$ARM/HD-rank-b0/head_sets_contrast_trace.json
    C=$A/DT-001/runs/$ARM/config.json; [ -s $C ] || C=$A/DT-000/runs/$ARM/config.json
    PM=(--sup-sets $A/HD-S-Qwen3-4B/head_sets_contrast.json --own-sets $OWN --own-sets-cx $CX); [ -s $C ] && PM+=(--run-config $C)
    PC=(--sup-sets $A/HD-S-Qwen3-4B/head_sets_contrast.json --own-sets $CX); [ -s $C ] && PC+=(--run-config $C)
  fi
  G=(); [[ "$GRAD_ARMS" == *" $ARM "* ]] && G=(--grad)
  O=$R/A/$ARM/mdace
  if [ ! -e $O/DONE ]; then lock_ok; t=$(date +%s)
    python scripts/dt011/use_localize.py --corpus mdace --arm $ARM --model $M --data $D/data/mimic3/mdace/k --run-dir $A/DT-007/E/teacher/GEN-mdace \
      --yarn-factor 2.0 --all-heads "${G[@]}" --out $O "${PM[@]}"; echo "[$(date -Is)] $ARM A-mdace rc=$? $(( $(date +%s) - t ))s done=$([ -e $O/DONE ] && echo y || echo n)"; fi
  if [ $ARM = teacher ] || [ -s "${CX:-}" ]; then O=$R/A/$ARM/test250
    if [ ! -e $O/DONE ]; then lock_ok; t=$(date +%s)
      python scripts/dt011/use_localize.py --corpus codiesp --arm $ARM --model $M --data $D/data/codiesp/screen/test250 --raw $D/data/codiesp/raw --split test \
        --run-dir $A/DT-006/codiesp/transfer/teacher/GEN-test250 --yarn-factor 2.0 --all-heads --out $O "${PC[@]}"; echo "[$(date -Is)] $ARM A-codiesp rc=$? $(( $(date +%s) - t ))s done=$([ -e $O/DONE ] && echo y || echo n)"; fi
  fi
  EV=$A/DT-001/eval/$ARM; [ -s $EV/predictions.jsonl ] || EV=$A/DT-000/eval/$ARM
  if [ $ARM != teacher ] && [ $ARM != base-Qwen3-4B ] && [ -s $EV/predictions.jsonl ]; then O=$R/B/$ARM
    if [ ! -e $O/DONE ]; then lock_ok; t=$(date +%s)
      python scripts/dt011/use_flag.py --arm $ARM --model $M --data $D/data/mimic4/dtk --eval-dir $EV --own-sets $OWN --yarn-factor 2.0 --out $O
      echo "[$(date -Is)] $ARM B rc=$? $(( $(date +%s) - t ))s done=$([ -e $O/DONE ] && echo y || echo n)"; fi
  fi
done
echo "[$(date -Is)] LANE_DONE GPU=$GPU"
