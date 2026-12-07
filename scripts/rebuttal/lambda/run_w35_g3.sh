#!/bin/bash
# ON THE BOX: W3.5 own-trace knock-in for 16 arms, 3 arms concurrently on GPUs 0-2, 3 lane shards per arm.
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; P=$D/envs/mistill/bin/python; cd $D/repo; L=$D/logs; mkdir -p $L
ARMS="Qwen3-4B__mech__s0 Qwen3-4B__mech__s1 Qwen3-4B__mech__s2 Qwen3-4B__vanilla_bf16__s0 Qwen3-4B__vanilla_bf16__s1 Qwen3-4B__vanilla_bf16__s2 Qwen3-4B__mech_fp32__s0 Qwen3-4B__mech_randheads_t1__s0 Qwen3-4B__vanilla__s0 Qwen3-4B__vanilla__s1 Qwen3-4B__vanilla__s2 Qwen3-4B__base SmolLM3-3B__mech__s0 SmolLM3-3B__mech__s1 SmolLM3-3B__vanilla_bf16__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__vanilla__s1"
run_arm() {  # <arm> <gpu>
  local A=$1 G=$2 ST=${1%%__*} CK SETS RUN OUT YF EM
  case "$A" in Qwen3-4B__base|Qwen3-4B__base__s0) CK=$D/models/Qwen3-4B; SETS=$D/artifacts/HD-S-Qwen3-4B/head_sets_contrast.json; RUN=$D/artifacts/REBUTTAL/W3.5/own_dt000/Qwen3-4B__base__s0; OUT=$D/artifacts/M6own-Qwen3-4B__base ;;
    *) CK=""; for R in DT-001 DT-000; do [ -f $D/artifacts/$R/runs/$A/final/config.json ] && { CK=$D/artifacts/$R/runs/$A/final; break; }; done; SETS=$D/artifacts/HD-S-$A/head_sets_contrast.json; RUN=""; for r in own own_dt000 own_smol; do [ -d $D/artifacts/REBUTTAL/W3.5/$r/$A/examples ] && RUN=$D/artifacts/REBUTTAL/W3.5/$r/$A; done; OUT=$D/artifacts/M6own-$A ;; esac
  [ -n "$CK" ] && [ -f "$SETS" ] && [ -n "$RUN" ] || { echo "[$(date +%T)] SKIP $A (ckpt/sets/run missing: $CK | $SETS | $RUN)"; return; }
  [ -s $OUT/faithfulness2.json ] && { echo "[$(date +%T)] $A already done"; return; }
  [ -e $OUT/.started ] && { echo "[$(date +%T)] $A already started elsewhere"; return; }
  mkdir -p $OUT; touch $OUT/.started
  case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  mkdir -p $OUT; echo "[$(date +%T)] START $A on GPU $G (run $RUN)"
  for i in 0 1 2; do CUDA_VISIBLE_DEVICES=$G $P scripts/knockin_bins.py --model $CK --data $D/data/mimic4/dtk --run-dir $RUN --out $OUT --sets $SETS --no-attr --bins 8,40 --split test --yarn-factor $YF --event-mode $EM --shard $i/3 > $L/w35g3_${A}.lane$i.log 2>&1 & done; wait
  WANT=$(ls -d $RUN/examples/*/ | wc -l); $P scripts/read_knockin.py --run-dir $OUT --out $OUT/faithfulness2.json > $OUT/KNOCKIN.log 2>&1
  echo "[$(date +%T)] DONE $A: $(ls $OUT/*/pass2.done 2>/dev/null | wc -l)/$WANT notes; f2 $( [ -s $OUT/faithfulness2.json ] && echo yes || echo NO)"
}
# simple 3-slot scheduler over GPUs 0,1,2
declare -a Q=($(echo $ARMS | tr " " "\n" | tac | tr "\n" " ")); n=${#Q[@]}; idx=0; pids=(); gpus=(3)
while [ $idx -lt $n ] || [ ${#pids[@]} -gt 0 ]; do
  while [ $idx -lt $n ] && [ ${#gpus[@]} -gt 0 ]; do g=${gpus[0]}; gpus=("${gpus[@]:1}"); A=${Q[$idx]}; idx=$((idx+1)); run_arm $A $g > $L/w35g3_${A}.log 2>&1 & pids+=("$!:$g"); done
  sleep 60; new=()
  for e in "${pids[@]}"; do p=${e%%:*}; g=${e##*:}; if kill -0 $p 2>/dev/null; then new+=("$e"); else gpus+=($g); fi; done; pids=("${new[@]}")
done
echo "[$(date +%T)] W3.5 ALL DONE"; touch $D/w35g3.all_done
