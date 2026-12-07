#!/bin/bash
# DT-005 record §6.5, work package 2 -- the pilot's THROUGHPUT SMOKE (your §7.7: "measure throughput on a small technical smoke" before the
# allocation is submitted). Rates and feasibility only; nothing here is compared or enters the pilot:
#   (1) the teacher on the 100 KodCode smoke items (frozen decoding) -> trace lengths, the r1 first-mention event yield, the no-event fraction;
#   (2) the logit targets (top-32) and first-mention mech targets on them -- STAND-IN teacher sets (the pre-r1 trace-site ranking);
#   (3) 20 training steps per arm family (vanilla / mech / randheads; STAND-IN pools from the pre-r1 untrained-student ranking) -> s/step
#       and the GPU-memory trajectory (the mech arm's known in-process growth);
#   (4) evaluation rates on the r1 population: the untrained Qwen3-4B's own-heads attribution on 20 of the b0 + b2 inputs, a knock-in on 20 of
#       b1, M1 on 20, native generations on b0 (50).
set -uo pipefail
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
D=$HOME/mistill; A=$D/artifacts; P=$A/DT-005/pilot; B=$A/DT-005/bigcodebench; S=$D/data/bigcodebench/screen; K=$D/data/bigcodebench/kodcode/smoke
T=bigcodebench_tci_r1; TS=$A/DT-005/bigcodebench_tci/HD-rank-b0/head_sets_contrast_trace.json; SS=$A/DT-005/bigcodebench_tci/HD-S-Qwen3-4B-rank-b0/head_sets_contrast_trace.json
cd $D/repo; source $D/envs/mistill/bin/activate; HFPP=$PWD/scripts/dt005/hf_nocudnn; mkdir -p $P; L=$P/SMOKE_LOG.jsonl
for p in $K/manifest.jsonl $K/api_kinds.json $S/b0/api_kinds.json $S/b1/api_kinds.json $S/b2/api_kinds.json $B/TR-b0/PACK.json $B/TR-b1/PACK.json \
         $A/DT-005/bigcodebench_v2/TR-b2/PACK.json $TS $SS $D/models/Qwen3-4B/config.json $D/models/Qwen3-14B/config.json; do
  test -s $p || { echo "not staged: $p"; exit 2; }; done
rate () { echo "{\"step\": \"$1\", \"wall_s\": $2, \"n\": ${3:-0}, \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> $L; }
memwatch () { while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | awk -v t=$(date +%s) '{print t, $1}' >> $1; sleep 10; done; }
echo "[$(date -Is)] pilot smoke on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(cat .archive_sha 2>/dev/null)"
python scripts/dt005/combine_batches.py --data-out $S/b02 --data $S/b0 $S/b2 --run-out $B/TR-b02 --runs $B/TR-b0 $A/DT-005/bigcodebench_v2/TR-b2
# (1) the teacher on the KodCode smoke items, packed, with the r1 coverage
R=$P/TR-smoke
if [ "$(ls $R/generations/*.txt 2>/dev/null | wc -l)" -lt 100 ]; then
  t=$(date +%s); $D/envs/opd/bin/python scripts/vllm_generate.py --model $D/models/Qwen3-14B --data $K --split train --out $R --thinking --max-new-tokens 16384 --yarn-factor 1.0 --chunk 50
  echo "teacher gen rc=$?"; rate teacher_gen_kodcode $(( $(date +%s) - t )) 100
fi
python scripts/dt005/pack_screen.py --task bigcodebench --data $K --run $R --model $D/models/Qwen3-14B --max-new-tokens 16384 > $R/PACK.log 2>&1; echo "pack rc=$?"; tail -5 $R/PACK.log
python scripts/dt005/screen_events.py --task $T --data $K --run $R --model $D/models/Qwen3-14B --out $P/EVENTS_smoke.json > /dev/null; echo "events rc=$?"
# (2) targets (logit; mech at the first mention with the stand-in teacher sets) and the no-event list
t=$(date +%s); python scripts/precompute_targets.py --task $T --model $D/models/Qwen3-14B --data $K --traces $R --out $P/targets_smoke --split train; echo "logit targets rc=$?"; rate targets_logit $(( $(date +%s) - t )) 100
t=$(date +%s); python scripts/precompute_targets.py --task $T --model $D/models/Qwen3-14B --data $K --traces $R --out $P/targets_mech_smoke --split train \
  --mech --head-sets $TS --k 40 --site trace; echo "mech targets rc=$?"; rate targets_mech $(( $(date +%s) - t )) 100
python scripts/dt005/mech_no_events_task.py --task $T --site trace --data $K --traces $R --mech-dir $P/targets_mech_smoke --model $D/models/Qwen3-14B; echo "no_events rc=$?"
# (3) 20 training steps per arm family (80 examples x 2 epochs at global batch 8), the memory trajectory sampled every 10 s
python scripts/dt005/pilot_pools.py --task $T --head-sets $SS --model $D/models/Qwen3-4B --out $P/pools_smoke
for ARM in vanilla mech randheads; do
  memwatch $P/SMOKE_mem_$ARM.txt & MW=$!
  t=$(date +%s); SMOKE=1 SMOKE_N=80 SMOKE_EPOCHS=2 ARM=$ARM SEED=0 SET=smoke POOLS_SFX=_smoke STUDENT_SETS=$SS STOP_AFTER=1800 bash scripts/dt005/pilot_train.sbatch
  echo "train $ARM rc=$?"; rate "train_$ARM" $(( $(date +%s) - t )) 20; kill $MW 2>/dev/null
done
# (4) evaluation rates on the r1 population (the untrained student; slices)
E=$P/eval/base_smoke; mkdir -p $E
t=$(date +%s); PYTHONPATH=$HFPP python scripts/attribute_heads.py --task $T --model $D/models/Qwen3-4B --data $S/b02 --run-dir $B/TR-b02 --out $E/HD-rank-b02 --mode full --yarn-factor 1.0 --split dev --event-mode char --limit 20
echo "attribution rc=$?"; rate eval_rank_attribution $(( $(date +%s) - t )) 20
python scripts/read_attribution.py --contrast --run-dir $E/HD-rank-b02 --out $E/HD-rank-b02/head_sets_contrast_trace.json --site trace > $E/CONTRAST_trace.log 2>&1; echo "contrast rc=$?"
t=$(date +%s); PYTHONPATH=$HFPP python scripts/knockin_bins.py --task $T --model $D/models/Qwen3-4B --data $S/b1 --run-dir $B/TR-b1 --out $E/HD-assess-b1 --sets $SS --yarn-factor 1.0 --split dev --bins 29,40 --no-attr --site trace --event-mode char --limit 20
echo "knockin rc=$?"; rate eval_knockin $(( $(date +%s) - t )) 20
t=$(date +%s); PYTHONPATH=$HFPP python scripts/eval_mechanism.py --task $T --model $D/models/Qwen3-4B --data $S/b1 --traces $B/TR-b1 --split dev --out $E/M1-b1 --event-mode char --limit 20
echo "m1 rc=$?"; rate eval_m1 $(( $(date +%s) - t )) 20
t=$(date +%s); $D/envs/opd/bin/python scripts/vllm_generate.py --model $D/models/Qwen3-4B --data $S/b0 --split dev --out $E/GEN-b0 --thinking --max-new-tokens 16384 --yarn-factor 1.0 --chunk 50
echo "student gen rc=$?"; rate eval_gen_b0 $(( $(date +%s) - t )) 50
cat $L; echo "[$(date -Is)] DT005_PILOT_SMOKE_DONE"
