#!/bin/bash
D=${AICR_DURABLE}; source $D/envs/mistill/bin/activate; cd $D/repo
for r in HD-002 HD-001; do python scripts/split_half_ranking.py --run-dir $D/artifacts/$r --out $D/artifacts/REBUTTAL/W0.9/split_half_$r.json 2>&1 | tee $D/artifacts/REBUTTAL/W0.9/split_half_$r.log; done
O=$D/artifacts/REBUTTAL/W0.4
P="python scripts/m4_paired.py --artifacts $D/artifacts --prefix M6- --kind P2C --k 40 --pooled --cluster-notes"
{
echo "=== SmolLM3 MISTILL - CoT-KD (fp32), all its events"; $P --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla__s0,SmolLM3-3B__mech__s1:SmolLM3-3B__vanilla__s1
echo "=== SmolLM3 MISTILL - CoT-KD (fp32), aligned subset (events the Qwen tokenizer also realizes)"; $P --aligned-with M6-Qwen3-4B__base --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla__s0,SmolLM3-3B__mech__s1:SmolLM3-3B__vanilla__s1
echo "=== SmolLM3 MISTILL - CoT-KD (bf16), all"; $P --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla_bf16__s0
echo "=== SmolLM3 MISTILL - CoT-KD (bf16), aligned"; $P --aligned-with M6-Qwen3-4B__base --pairs SmolLM3-3B__mech__s0:SmolLM3-3B__vanilla_bf16__s0
echo "=== Qwen MISTILL - CoT-KD (bf16), all"; $P --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla_bf16__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla_bf16__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla_bf16__s2
echo "=== Qwen MISTILL - CoT-KD (bf16), aligned subset (events the SmolLM3 tokenizer also realizes)"; $P --aligned-with M6-SmolLM3-3B__base --pairs Qwen3-4B__mech__s0:Qwen3-4B__vanilla_bf16__s0,Qwen3-4B__mech__s1:Qwen3-4B__vanilla_bf16__s1,Qwen3-4B__mech__s2:Qwen3-4B__vanilla_bf16__s2
echo "=== SmolLM3 single cells, own-heads recovery all vs aligned (mech s0, vanilla s0, base: mean A printed as the first arm)"; for a in SmolLM3-3B__mech__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__base; do $P --pairs $a:SmolLM3-3B__base | grep -E "^  Smol" | head -1; $P --aligned-with M6-Qwen3-4B__base --pairs $a:SmolLM3-3B__base | grep -E "^  Smol" | head -1; done
} 2>&1 | tee $O/m4_aligned_subset.log
