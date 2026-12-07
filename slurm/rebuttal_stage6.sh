#!/bin/bash
# Rebuttal Stage 6 (W3.2 student side): the near-miss prefix-edit pass on every student arm, on the 150 test notes
# teacher-forced on TR-008, with each arm's OWN top-2 P2C heads (HD-S-<arm>/head_sets_contrast.json) as the mediation
# set. One job per arm (~1 h on an RTX Pro 6000 for a 4B student); resumable per note. Qwen arms: char events,
# YaRN x2; SmolLM3 arms: token events, no YaRN. Checkpoints resolve from DT-001/runs then DT-000/runs; "base" arms
# are the untrained models.
#
#   source slurm/site-aicr.sh && bash slurm/rebuttal_stage6.sh                 # default arm list below
#   ARMS="Qwen3-4B__mech__s1 SmolLM3-3B__mech__s0" P=rtx-devel bash slurm/rebuttal_stage6.sh
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D=$MISTILL_DURABLE; cd "${MISTILL_ROOT:-/scratch/$USER/mistill}/repo"
P="${P:-rtx-devel}"; T="${T:-04:00:00}"; MEM="${MEM:-96G}"; OUT="${OUT:-$D/artifacts/REBUTTAL/W3.2}"
ARMS="${ARMS:-Qwen3-4B__mech__s1 Qwen3-4B__mech__s2 Qwen3-4B__vanilla_bf16__s1 Qwen3-4B__vanilla_bf16__s2
       Qwen3-4B__mech_fp32__s0 Qwen3-4B__mech_fp32__s1 Qwen3-4B__mech_fp32__s2
       Qwen3-4B__vanilla__s0 Qwen3-4B__vanilla__s1 Qwen3-4B__vanilla__s2
       SmolLM3-3B__mech__s0 SmolLM3-3B__mech__s1 SmolLM3-3B__vanilla_bf16__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__vanilla__s1 SmolLM3-3B__base}"
for A in $ARMS; do
  ST="${A%%__*}"
  case "$A" in
    *__base) M="$D/models/$ST"; SETS="$D/artifacts/HD-S-$ST/head_sets_contrast.json" ;;
    *) M=""; for R in DT-001 DT-000; do [ -f "$D/artifacts/$R/runs/$A/final/config.json" ] && { M="$D/artifacts/$R/runs/$A/final"; break; }; done
       SETS="$D/artifacts/HD-S-$A/head_sets_contrast.json" ;;
  esac
  [ -n "$M" ] && [ -f "$SETS" ] || { echo "SKIP $A (checkpoint $M / sets $SETS missing)"; continue; }
  case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  H=$(python3 -c "import json; j=json.load(open('$SETS')); print(','.join(j['P2C']['ranking_contrast'][:2]))")
  [ -f "$OUT/$A/.all_done" ] && { echo "skip $A (done)"; continue; }
  j=$(sbatch --parsable -p "$P" --gres=gpu:1 ${EXCLUDE:+--exclude=$EXCLUDE} -t "$T" --mem="$MEM" --cpus-per-task=8 -J "w32_$A" \
      -o "/scratch/$USER/mistill/slurmlogs/%x.%j.out" -e "/scratch/$USER/mistill/slurmlogs/%x.%j.err" \
      --wrap "source $D/envs/mistill/bin/activate; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$D/hf_home TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $D/repo; python scripts/prefix_edit.py --model $M --data $D/data/mimic4/dtk --run-dir $D/artifacts/TR-008 --split test --out $OUT/$A --mediate $H --max-p2c 20 --stop-after 12000 --yarn-factor $YF --event-mode $EM && [ \$(ls $OUT/$A/*/prefix_edit.done 2>/dev/null | wc -l) -ge 150 ] && touch $OUT/$A/.all_done" | cut -d';' -f1)
  echo "$A: mediate $H, model $(basename $(dirname $M))/$(basename $M) -> job $j"
done
