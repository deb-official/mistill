#!/bin/bash
# reassess_post.sh -- ON AICR inside `srun -p cpu -c 8`, after boxes 7 / 8: merge their pulls, pack the new free generations (each model's
# tokenizer, the Stage B packer), execute the new programs (+ the teacher's TR-b1) in the sandbox, then the readers: (a)+(b) native, (e)
# the head-budget table. Record §4.9. STEPS (default all) picks stages; MERGE overrides the merge arguments, e.g. while box 8 still runs:
#   STEPS="merge pack exec native kcurve" MERGE="box7 box8=eurlex/ST-*,bigcodebench/ST-*" bash scripts/dt005/reassess_post.sh
set -uo pipefail
STEPS=${STEPS:-merge pack exec native kcurve}; has() { [[ " $STEPS " == *" $1 "* ]]; }
D=${AICR_DURABLE}; A=$D/artifacts/DT-005; cd $D/repo; source $D/envs/mistill/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
has merge && (set -f; bash scripts/dt005/merge_reassess.sh ${MERGE:-box7 box8})   # set -f: the entry globs reach the merge unexpanded
has pack && for T in eurlex bigcodebench; do
  DS=$([ $T = eurlex ] && echo eurlex57k || echo bigcodebench)
  for R in ST-b1:Qwen3-4B:b1 ST-SmolLM3-3B-b0:SmolLM3-3B:b0 ST-SmolLM3-3B-b1:SmolLM3-3B:b1 ST-Qwen3-1.7B-b0:Qwen3-1.7B:b0 ST-Qwen3-1.7B-b1:Qwen3-1.7B:b1; do
    IFS=: read -r RUN M B <<< "$R"
    [ -d "$A/$T/$RUN/generations" ] || { echo "no generations: $T/$RUN"; continue; }
    python scripts/dt005/pack_screen.py --task $T --data $D/data/$DS/screen/$B --run $A/$T/$RUN --model $D/models/$M --max-new-tokens 16384 > $A/$T/$RUN/PACK.log 2>&1
    echo "pack $T/$RUN rc=$? $(ls $A/$T/$RUN/examples 2>/dev/null | wc -l) records"
  done
done
B=$A/bigcodebench
has exec && WORKERS=6 bash scripts/dt005/bcb/exec_runs.sh reassess $B/TR-b1 $B/ST-b1 $B/ST-SmolLM3-3B-b0 $B/ST-SmolLM3-3B-b1 $B/ST-Qwen3-1.7B-b0 $B/ST-Qwen3-1.7B-b1
has exec && for R in TR-b1 ST-b1 ST-SmolLM3-3B-b0 ST-SmolLM3-3B-b1 ST-Qwen3-1.7B-b0 ST-Qwen3-1.7B-b1; do echo "$R $(cat $B/$R/EXEC.json 2>/dev/null)"; done
if has native; then python scripts/dt005/reassess_native.py --artifacts $A --data $D/data --tok $D/models/Qwen3-14B --out $A/REASSESS_NATIVE > $A/REASSESS_NATIVE.log 2>&1; echo "native rc=$?"; fi
if has kcurve; then python scripts/dt005/kcurve_table.py $A $A/KCURVE_TABLE.md > /dev/null; echo "kcurve table rc=$?"; fi
echo REASSESS_POST_DONE
