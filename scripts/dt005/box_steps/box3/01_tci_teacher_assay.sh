#!/bin/bash
# DT-005 step (box3, additional test 2026-10-27): the TEACHER's causal assay at programming's TRACE-site events (each API's first
# mention in the reasoning; bigcodebench_tci = bigcodebench_t's events + the clinical P2 <-> P2C donor rule): coverage on b0 / b1,
# attribution on b0's teacher traces (every event), heads ranked on trace-site events only (--site trace), knock-in / necessity at
# trace-site events on the disjoint b1 (all 80; donors from the trace site), the reader. Outputs artifacts/DT-005/bigcodebench_tci/.
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; A=$D/artifacts/DT-005/bigcodebench; O=$D/artifacts/DT-005/bigcodebench_tci; T=$D/models/Qwen3-14B; cd $D/repo; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn; mkdir -p $O
test -s $T/config.json -a -s $A/TR-b0/PACK.json -a -s $A/TR-b1/PACK.json || { echo "inputs not staged"; exit 2; }
echo "[$(date -Is)] dt005 tci teacher on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(cat .archive_sha 2>/dev/null)"
for B in b0 b1; do python scripts/dt005/screen_events.py --task bigcodebench_tci --data $D/data/bigcodebench/screen/$B --run $A/TR-$B --model $T --out $O/EVENTS_$B.json | tail -8; done
HR=$O/HD-rank-b0; HA=$O/HD-assess-b1
PYTHONPATH=$HFPP python scripts/attribute_heads.py --task bigcodebench_tci --model $T --data $D/data/bigcodebench/screen/b0 --run-dir $A/TR-b0 --out $HR --mode full --yarn-factor 1.0 --split dev; echo "attribution rc=$?"
python scripts/read_attribution.py --contrast --run-dir $HR --out $HR/head_sets_contrast_trace.json --site trace > $HR/CONTRAST_trace.log 2>&1; echo "contrast rc=$?"; grep -n "CONTRAST P2\|BH at\|calibration\|no attributed" $HR/CONTRAST_trace.log | head -12
PYTHONPATH=$HFPP python scripts/knockin_bins.py --task bigcodebench_tci --model $T --data $D/data/bigcodebench/screen/b1 --run-dir $A/TR-b1 --out $HA --sets $HR/head_sets_contrast_trace.json --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site trace; echo "knockin rc=$?"
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir $HA --kind $K --out $O/CAUSAL_b1_$K; done
echo "[$(date -Is)] DT005_TCI_DONE teacher"
