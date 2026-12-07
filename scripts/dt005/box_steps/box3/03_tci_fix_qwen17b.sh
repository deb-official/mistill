#!/bin/bash
# DT-005 step (box3, 2026-10-27 06:25; named 03 so it sorts after 02 under any collation): the trace-site CONTRAST failed (rc 1) -- three b0 inputs (bcb0182, bcb0746, bcb0893) carry trace-site
# events but no NULL events (their final code makes no module-qualified call, so the final-site extractor samples no NULL baseline) and
# read_attribution stacks every input's baseline. Rank on a null_view.py view of the attribution (those inputs left out, counted; the
# pinned reader untouched), then knock-in / necessity at trace-site events on b1 (all 80) and the reader. The attribution is reused.
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$HOME/mistill; A=$D/artifacts/DT-005/bigcodebench; O=$D/artifacts/DT-005/bigcodebench_tci; cd $D/repo; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn
for S in Qwen3-1.7B; do
  SM=$D/models/$S; MODE=$([ "$S" = SmolLM3-3B ] && echo token || echo char)
  if [ 0 = 1 ]; then HR=$O/HD-rank-b0; HA=$O/HD-assess-b1; CR=$O/CAUSAL_b1; else HR=$O/HD-S-$S-rank-b0; HA=$O/HD-S-$S-assess-b1; CR=$O/CAUSAL-S-$S-b1; fi
  n=$(ls $HR/*/attr.npz 2>/dev/null | wc -l); [ "$n" -ge 45 ] || { echo "$S: attribution incomplete ($n)"; continue; }
  V=$HOME/nullview/$(basename $HR); python scripts/dt005/null_view.py $HR $V
  python scripts/read_attribution.py --contrast --run-dir $V --out $HR/head_sets_contrast_trace.json --site trace > $HR/CONTRAST_trace.log 2>&1; echo "$S contrast rc=$?"
  grep -n "CONTRAST P2\|BH at\|calibration\|notes" $HR/CONTRAST_trace.log | head -10
  PYTHONPATH=$HFPP python scripts/knockin_bins.py --task bigcodebench_tci --model $SM --data $D/data/bigcodebench/screen/b1 --run-dir $A/TR-b1 --out $HA --sets $HR/head_sets_contrast_trace.json --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site trace --event-mode $MODE; echo "$S knockin rc=$?"
  for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir $HA --kind $K --out ${CR}_$K; done
  echo "[$(date -Is)] DT005_TCI_FIX_DONE $S"
done
