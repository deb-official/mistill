#!/bin/bash
# DT-015 Stage-1 smokes (PLAN/DT-015-PLACEBO-R6.md §4) on one box GPU, in order; GPU memory sampled every 2 s per step.
# Outputs under $D/artifacts/DT-015/smoke_*; a summary line per step: SMOKE <step> rc <rc> peak_MiB <m> seconds <s>.
#   setsid nohup bash ~/dt015/mistill/repo/scripts/dt015/box_smoke.sh > ~/dt015/mistill/logs/smoke.log 2>&1 < /dev/null &
set -uo pipefail
D="${DT015_ROOT:-$HOME/dt015/mistill}"; cd "$D/repo" || exit 2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       PYTHONPATH="$D/repo/src:$D/repo/scripts"
PY="$D/envs/mistill/bin/python"; A="$D/artifacts"; L="$D/logs"; GPU="${GPU:-0}"; N_PL="${N_PL:-8}"
STEPS="${STEPS:-placebo_pass placebo_check train_placebo train_attn null_top knockin_e}"
run () {  # run <name> <cmd...>: GPU memory peak by nvidia-smi sampling
  local name=$1; shift
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; sleep 2; done ) > "$L/mem_$name.txt" &
  local mp=$! t0=$(date +%s)
  "$@" > "$L/smoke_$name.log" 2>&1; local rc=$?
  kill $mp 2>/dev/null; wait $mp 2>/dev/null
  echo "SMOKE $name rc $rc peak_MiB $(sort -n "$L/mem_$name.txt" | tail -1) seconds $(( $(date +%s) - t0 )) ($(date -u +%H:%M:%SZ))"
}
for s in $STEPS; do case $s in
  placebo_pass)  run placebo_pass env CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/dt015/placebo.py pass --ranked "$A/DT-001/targets_mech_dtk" \
                   --data "$D/data/mimic4/dtk" --traces "$A/TR-008" --model "$D/models/Qwen3-14B" --students "$D/models/SmolLM3-3B" \
                   --head-sets "$A/HD-002/head_sets_contrast.json" --locus-sets "$A/HD-002/head_sets_locus.json" \
                   --gap "${GAP:-16}" --out "$A/DT-015/targets_mech_dtk_placebo" --limit "$N_PL" ;;
  placebo_check) run placebo_check "$PY" scripts/dt015/placebo.py check --ranked "$A/DT-001/targets_mech_dtk" \
                   --placebo "$A/DT-015/targets_mech_dtk_placebo" --out "$A/DT-015/smoke_placebo_check.json" ;;
  train_placebo) run train_placebo env GPUS=$GPU ARM_C=placebo SEED=0 SMOKE=1 bash scripts/dt015/box_cell_c.sh ;;
  train_attn)    run train_attn env GPUS=$GPU ARM_C=attn SEED=1 SMOKE=1 bash scripts/dt015/box_cell_c.sh ;;
  null_top)      run null_top env GPU=$GPU STEP=null HD=HD-001 SMOKE=1 LIMIT=1 bash scripts/dt015/box_e.sh ;;
  knockin_e)     run knockin_e env GPU=$GPU STEP=knock HD=HD-001 SMOKE=1 LIMIT=1 bash scripts/dt015/box_e.sh ;;
  *) echo "unknown step $s" ;;
esac; done
echo "SMOKES_DONE $(date -u +%H:%M:%SZ)"
