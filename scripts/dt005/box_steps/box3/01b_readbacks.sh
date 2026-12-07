#!/bin/bash
# DT-005 step (box3, additional test 2 of record 1.7, 2026-10-27): the NEAR-MISS READ-BACK -- at P2C events, the attention of the
# teacher's ranked P2C top-40 (vs P2 top-40, P2C bottom-40, 40 random heads) to the rejected alternative Y's earlier namings and its
# line in the input. (a) programming, TRACE site, heads ranked on b0's trace-site events (step 01), assessed on b1 (80);
# (b) programming, FINAL site, the clinical-donor assay's ranking (bigcodebench HD-rank-b0), b1 (80); (c) EURLEX (final list), its
# Stage C ranking (eurlex HD-rank-b0), b1[0:40] as its assay. (b) / (c) inputs are staged by hand; outputs under bigcodebench_tci/
# (pulled), (b) / (c) in _carry/<task>/ to be merged into their task dirs on AICR.
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; AD=$D/artifacts/DT-005; O=$AD/bigcodebench_tci; T=$D/models/Qwen3-14B; cd $D/repo; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn
echo "[$(date -Is)] dt005 read-backs on $(hostname)"
if [ -s $O/HD-rank-b0/head_sets_contrast_trace.json ]; then
  PYTHONPATH=$HFPP python scripts/dt005/screen_readback.py --task bigcodebench_tci --site trace --model $T --data $D/data/bigcodebench/screen/b1 \
    --run-dir $AD/bigcodebench/TR-b1 --sets $O/HD-rank-b0/head_sets_contrast_trace.json --out $O/READBACK_b1; echo "readback trace rc=$?"
else echo "no trace-site ranking (step 01)"; fi
if [ -s $AD/bigcodebench/HD-rank-b0/head_sets_contrast.json ]; then
  PYTHONPATH=$HFPP python scripts/dt005/screen_readback.py --task bigcodebench_ci --model $T --data $D/data/bigcodebench/screen/b1 \
    --run-dir $AD/bigcodebench/TR-b1 --sets $AD/bigcodebench/HD-rank-b0/head_sets_contrast.json --out $O/_carry/bigcodebench/READBACK_b1; echo "readback final rc=$?"
else echo "final-site programming ranking not staged"; fi
if [ -s $AD/eurlex/HD-rank-b0/head_sets_contrast.json ] && [ -s $AD/eurlex/TR-b1/PACK.json ] && [ -s $D/data/eurlex57k/screen/b1/manifest.jsonl ]; then
  PYTHONPATH=$HFPP python scripts/dt005/screen_readback.py --task eurlex --model $T --data $D/data/eurlex57k/screen/b1 --limit 40 \
    --run-dir $AD/eurlex/TR-b1 --sets $AD/eurlex/HD-rank-b0/head_sets_contrast.json --out $O/_carry/eurlex/READBACK_b1; echo "readback eurlex rc=$?"
else echo "EURLEX inputs not staged"; fi
echo "[$(date -Is)] DT005_READBACKS_DONE"
