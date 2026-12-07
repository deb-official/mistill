#!/bin/bash
D=${AICR_DURABLE}; source $D/envs/mistill/bin/activate; cd $D/repo
O=$D/artifacts/REBUTTAL/W0.2; mkdir -p $O
P="python scripts/m4_paired.py --artifacts $D/artifacts --prefix M6- --k 40 --pooled --cluster-notes"
{
for kind in P2C P2 P1; do
 echo "=== Qwen mech - vanilla_bf16 $kind"; $P --kind $kind --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla_bf16__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla_bf16__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla_bf16__s2
 echo "=== Qwen mech - vanilla(fp32) $kind"; $P --kind $kind --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla__s2
 echo "=== Smol mech - vanilla(fp32) $kind"; $P --kind $kind --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla__s0,SmolLM3-3B__mech__s1:SmolLM3-3B__vanilla__s1
 echo "=== Smol mech - vanilla_bf16 $kind (1 seed-matched pair, as the paper; plus both mech seeds vs the one bf16 seed)"; $P --kind $kind --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla_bf16__s0; $P --kind $kind --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla_bf16__s0,SmolLM3-3B__mech__s1:SmolLM3-3B__vanilla_bf16__s0
done
} 2>&1 | tee $O/m4_cluster_k40.log
