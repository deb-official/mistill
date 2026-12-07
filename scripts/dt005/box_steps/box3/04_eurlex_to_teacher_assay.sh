#!/bin/bash
# DT-005 step (box3, additional test 2026-10-27 07:05): EURLEX at the TRACE site, the causal assay -- eurlex_to (code e899b25: eurlex_t's
# events at each concept's first naming in the reasoning + the NULL baseline only). Qwen3-14B: attribution on b0's teacher traces, heads ranked on
# trace-site events (null_view.py + read_attribution --contrast --site trace), knock-in / necessity at trace-site events on the disjoint b1
# (all 80; donors from the trace site), the reader. Descriptive (record 4.8: M1 at P2C@trace fell in the 'partial' band, P2@trace showed the
# screen's largest gap). Outputs under bigcodebench_tci/_carry/eurlex_to/ (merged into artifacts/DT-005/eurlex_to/ on AICR).
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=Qwen3-14B
D=$HOME/mistill; A=$D/artifacts/DT-005/eurlex; O=$D/artifacts/DT-005/bigcodebench_tci/_carry/eurlex_to; SM=$D/models/$S; cd $D/repo; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn; MODE=$([ "$S" = SmolLM3-3B ] && echo token || echo char); mkdir -p $O
test -s $SM/config.json -a -s $A/TR-b0/PACK.json -a -s $A/TR-b1/PACK.json || { echo "inputs not staged"; exit 2; }
echo "[$(date -Is)] dt005 eurlex_to assay $S on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [ 1 = 1 ]; then HR=$O/HD-rank-b0; HA=$O/HD-assess-b1; CR=$O/CAUSAL_b1; else HR=$O/HD-S-$S-rank-b0; HA=$O/HD-S-$S-assess-b1; CR=$O/CAUSAL-S-$S-b1; fi
PYTHONPATH=$HFPP python scripts/attribute_heads.py --task eurlex_to --model $SM --data $D/data/eurlex57k/screen/b0 --run-dir $A/TR-b0 --out $HR --mode full --yarn-factor 1.0 --split dev --event-mode $MODE; echo "attribution rc=$?"
V=$HOME/nullview/eurlex_to_$(basename $HR); python scripts/dt005/null_view.py $HR $V
python scripts/read_attribution.py --contrast --run-dir $V --out $HR/head_sets_contrast_trace.json --site trace > $HR/CONTRAST_trace.log 2>&1; echo "contrast rc=$?"; grep -n "CONTRAST P2\|BH at\|calibration\|notes" $HR/CONTRAST_trace.log | head -10
PYTHONPATH=$HFPP python scripts/knockin_bins.py --task eurlex_to --model $SM --data $D/data/eurlex57k/screen/b1 --run-dir $A/TR-b1 --out $HA --sets $HR/head_sets_contrast_trace.json --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site trace --event-mode $MODE; echo "knockin rc=$?"
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir $HA --kind $K --out ${CR}_$K; done
echo "[$(date -Is)] DT005_EURLEX_TO_DONE $S"
