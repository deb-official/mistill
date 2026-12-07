#!/bin/bash
# ON AICR: paired own-heads read of one lambda arm against the references. usage: w12_m4_paired_arm.sh <arm> [explorer]
# "explorer" = the arm's per-note dumps were copied to REBUTTAL/W1.2/dumps/explorer_<arm>_<kind>_k<k>.json; otherwise the cell is local.
A=$1; WHERE=${2:-local}; D=${AICR_DURABLE}; W=$D/artifacts/REBUTTAL/W1.2/dumps; mkdir -p $W
source $D/envs/mistill/bin/activate; cd $D/repo
REFS="Qwen3-4B__vanilla__s0:Qwen3-4B__vanilla__s1,Qwen3-4B__vanilla__s2:Qwen3-4B__mech__s0,Qwen3-4B__mech_fp32__s0:Qwen3-4B__mech_fp32__s1,Qwen3-4B__mech_fp32__s2:Qwen3-4B__vanilla_bf16__s0"
PAIRS="$A:Qwen3-4B__vanilla__s0,$A:Qwen3-4B__vanilla__s1,$A:Qwen3-4B__vanilla__s2,$A:Qwen3-4B__mech_fp32__s0,$A:Qwen3-4B__mech__s0,$A:Qwen3-4B__vanilla_bf16__s0"
POOL="$A:Qwen3-4B__vanilla__s0,$A:Qwen3-4B__vanilla__s1,$A:Qwen3-4B__vanilla__s2"
python - <<PY
import json; j=json.load(open("$D/artifacts/M6-$A/faithfulness2.json") if "$WHERE"=="local" else open("$W/explorer_${A}_faithfulness2.json"))
for p in ("P2C","P1"):
    k=j[p]["knockin"]; print(p, {b:(round(k[b]["global"],3), round(k[b]["random"],3)) for b in ("40","8") if b in k})
PY
for kind in P2C P1; do for k in 40 8; do
  echo "=== $A, $kind ki@$k"
  if [ "$WHERE" = local ]; then
    python scripts/m4_paired.py --artifacts $D/artifacts --prefix M6- --kind $kind --k $k --pairs $PAIRS 2>&1 | grep -vE "^$" | tail -6
    python scripts/m4_paired.py --artifacts $D/artifacts --prefix M6- --kind $kind --k $k --pairs $POOL --cluster-notes 2>&1 | tail -1
  else
    [ -f $W/aicr_refs_${kind}_k$k.json ] || python scripts/m4_paired.py --artifacts $D/artifacts --prefix M6- --kind $kind --k $k --pairs $REFS --dump $W/aicr_refs_${kind}_k$k.json >/dev/null 2>&1
    python scripts/m4_paired.py --artifacts $D/artifacts --from-dumps $W/explorer_${A}_${kind}_k$k.json,$W/aicr_refs_${kind}_k$k.json --kind $kind --k $k --pairs $PAIRS 2>&1 | grep -vE "^$" | tail -6
    python scripts/m4_paired.py --artifacts $D/artifacts --from-dumps $W/explorer_${A}_${kind}_k$k.json,$W/aicr_refs_${kind}_k$k.json --kind $kind --k $k --pairs $POOL --cluster-notes 2>&1 | tail -1
  fi
done; done
