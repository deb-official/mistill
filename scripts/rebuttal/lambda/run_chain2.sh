#!/bin/bash
# ON THE BOX: own-heads chain (HD-S if missing -> M4 -> M2M3) for one arm on one GPU, 3 lanes per pass; student-aware.
A=$1; G=$2
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; P=$D/envs/mistill/bin/python; cd $D/repo; L=$D/logs; mkdir -p $L
case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
CK=$D/artifacts/DT-001/runs/$A/final; SD=$D/artifacts/HD-S-$A; SETS=$SD/head_sets_contrast.json; OUT=$D/artifacts/M6-$A; mkdir -p $SD $OUT
echo "[$(date +%T)] chain $A on GPU $G (yarn $YF, events $EM)"
if [ ! -s $SETS ]; then
  for i in 0 1 2; do CUDA_VISIBLE_DEVICES=$G $P scripts/attribute_heads.py --model $CK --data $D/data/mimic4/tr006k --run-dir $D/artifacts/TR-007 --out $SD --mode full --limit 0 --yarn-factor $YF --event-mode $EM --shard $i/3 > $L/hds_${A}.lane$i.log 2>&1 & done; wait
  $P scripts/read_attribution.py --run-dir $SD --out $SD/head_sets.json > $SD/READOUT.log 2>&1; $P scripts/read_attribution.py --contrast --run-dir $SD --out $SETS > $SD/PHASE_TABLE.log 2>&1
  echo "[$(date +%T)] HD-S $A: $(ls $SD/*/attr.npz | wc -l)/100; sets $( [ -s $SETS ] && echo yes || echo NO)"
fi
[ -s $SETS ] || { echo "no sets; abort"; exit 1; }
if [ ! -s $OUT/faithfulness2.json ]; then
  for i in 0 1 2; do CUDA_VISIBLE_DEVICES=$G $P scripts/knockin_bins.py --model $CK --data $D/data/mimic4/dtk --run-dir $D/artifacts/TR-008 --out $OUT --sets $SETS --no-attr --bins 8,40 --split test --yarn-factor $YF --event-mode $EM --shard $i/3 > $L/m4_${A}.lane$i.log 2>&1 & done; wait
  $P scripts/read_knockin.py --run-dir $OUT --out $OUT/faithfulness2.json > $OUT/KNOCKIN.log 2>&1
  echo "[$(date +%T)] M4 $A: $(ls $OUT/*/pass2.done | wc -l)/150; f2 $( [ -s $OUT/faithfulness2.json ] && echo yes || echo NO)"
fi
if [ ! -s $OUT/readside.json ]; then
  for i in 0 1 2; do CUDA_VISIBLE_DEVICES=$G $P scripts/read_side.py --model $CK --data $D/data/mimic4/dtk --run-dir $D/artifacts/TR-008 --out $OUT --sets $SETS --split test --no-attr --yarn-factor $YF --event-mode $EM --shard $i/3 > $L/m2_${A}.lane$i.log 2>&1 & done; wait
  $P scripts/read_readout.py --run-dir $OUT --out $OUT/readside.json --sets $SETS > $OUT/READSIDE.log 2>&1
  echo "[$(date +%T)] M2M3 $A: $(ls $OUT/*/read.done | wc -l)/150; readside $( [ -s $OUT/readside.json ] && echo yes || echo NO)"
fi
echo "[$(date +%T)] CHAIN DONE $A"; touch $OUT/.chain_done
