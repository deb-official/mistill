#!/bin/bash
# ON THE BOX: W3.2 student prefix-edit pass for one arm on one GPU (3 lane shards), own top-2 P2C heads from its HD-S sets.
# usage: run_w32_arm.sh <arm> <gpu>   (needs artifacts/HD-S-<arm>/head_sets_contrast.json and the arm's final on the box)
A=$1; G=$2
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; P=$D/envs/mistill/bin/python; cd $D/repo; L=$D/logs; mkdir -p $L
CK=""; for R in DT-001 DT-000; do [ -f $D/artifacts/$R/runs/$A/final/config.json ] && { CK=$D/artifacts/$R/runs/$A/final; break; }; done
SETS=$D/artifacts/HD-S-$A/head_sets_contrast.json; OUT=$D/artifacts/REBUTTAL/W3.2/$A; mkdir -p $OUT
[ -n "$CK" ] && [ -s "$SETS" ] || { echo "missing ckpt ($CK) or sets ($SETS)"; exit 1; }
H=$($P -c "import json; j=json.load(open('$SETS')); print(','.join(j['P2C']['ranking_contrast'][:2]))")
case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
echo "[$(date +%T)] W3.2 pass $A on GPU $G, mediate $H"
for i in 0 1 2; do CUDA_VISIBLE_DEVICES=$G $P scripts/prefix_edit.py --model $CK --data $D/data/mimic4/dtk --run-dir $D/artifacts/TR-008 --split test --out $OUT --mediate $H --max-p2c 20 --yarn-factor $YF --event-mode $EM --shard $i/3 > $L/w32_${A}.lane$i.log 2>&1 & done; wait
n=$(ls $OUT/*/prefix_edit.done 2>/dev/null | wc -l); echo "[$(date +%T)] W3.2 $A done: $n/150"; [ $n -ge 150 ] && touch $OUT/.all_done
