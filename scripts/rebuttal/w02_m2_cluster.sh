#!/bin/bash
D=${AICR_DURABLE}; source $D/envs/mistill/bin/activate; cd $D/repo
O=$D/artifacts/REBUTTAL/W0.2
P="python scripts/m4_paired.py --artifacts $D/artifacts --prefix M6- --m2 --pooled --cluster-notes"
{
for kind in P2C P1; do
 echo "=== M2 Qwen mech - vanilla_bf16 $kind"; $P --kind $kind --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla_bf16__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla_bf16__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla_bf16__s2
 echo "=== M2 Qwen mech - vanilla(fp32) $kind"; $P --kind $kind --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla__s2
 echo "=== M2 Smol mech - vanilla(fp32) $kind"; $P --kind $kind --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla__s0,SmolLM3-3B__mech__s1:SmolLM3-3B__vanilla__s1
 echo "=== M2 Smol mech - vanilla_bf16 $kind"; $P --kind $kind --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla_bf16__s0,SmolLM3-3B__mech__s1:SmolLM3-3B__vanilla_bf16__s0
done
} 2>&1 | tee $O/m2_cluster.log
