#!/bin/bash
# reassess_lib.sh -- sourced by the DT-005 reassessment box steps (record §4.9, the review's Step 1; boxes 7 / 8). Outputs go under
# artifacts/DT-005/reassess/_carry/<task>/ on the box (the PULL path); on AICR they merge into artifacts/DT-005/<task>/.
#   gen <model> <eurlex|bigcodebench> <b0|b1>      free generations, the frozen Stage B decoding (packing / execution happen on AICR)
#   kcurve <model> <eurlex_to|bigcodebench_tci> <bins>   knock-in / necessity at the first-mention site on b1 with the existing b0 ranking
export MISTILL_DURABLE=$HOME/mistill MISTILL_ROOT=$HOME/mistill SLURM_JOB_ID=box HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$HOME/mistill/hf_home \
  TORCH_CUDNN_SDPA_ENABLED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/inductor.box VLLM_CACHE_ROOT=/tmp/$USER/vllm.box; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
D=$HOME/mistill; AD=$D/artifacts/DT-005; O=$AD/reassess/_carry; cd $D/repo || exit 2; source $D/envs/mistill/bin/activate
HFPP=$PWD/scripts/dt005/hf_nocudnn
gpu_clear () { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill "$p" 2>/dev/null; done; sleep 5; }   # vLLM engine-core orphans
gen () {
  local S=$1 T=$2 BATCH=$3 DATA R N t
  case $T in eurlex) DATA=$D/data/eurlex57k/screen/$BATCH;; bigcodebench) DATA=$D/data/bigcodebench/screen/$BATCH;; *) echo "unknown task $T"; return 2;; esac
  if [ "$S" = Qwen3-4B ]; then R=$O/$T/ST-$BATCH; else R=$O/$T/ST-$S-$BATCH; fi
  test -s $D/models/$S/config.json -a -s $DATA/manifest.jsonl || { echo "inputs not staged: $S $T/$BATCH"; return 2; }
  N=$(wc -l < $DATA/manifest.jsonl)
  echo "[$(date -Is)] gen $S $T/$BATCH (N=$N) on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  if [ "$(ls $R/generations/*.txt 2>/dev/null | wc -l)" -lt "$N" ]; then
    t=$(date +%s)
    $D/envs/opd/bin/python scripts/vllm_generate.py --model $D/models/$S --data $DATA --split dev --out $R --thinking --max-new-tokens 16384 --yarn-factor 1.0 --chunk 50
    echo "vllm $S $T/$BATCH rc=$? wall $(( $(date +%s) - t )) s"; gpu_clear
  fi
  echo "GEN_COUNT $S $T/$BATCH $(ls $R/generations/*.txt 2>/dev/null | wc -l) / $N"
}
kcurve () {
  local S=$1 T=$2 BINS=$3 DATA RUN SM MODE HR HA CR t
  case $T in eurlex_to) DATA=$D/data/eurlex57k/screen/b1; RUN=$AD/eurlex/TR-b1;; bigcodebench_tci) DATA=$D/data/bigcodebench/screen/b1; RUN=$AD/bigcodebench/TR-b1;; *) echo "unknown task $T"; return 2;; esac
  SM=$D/models/$S; MODE=$([ "$S" = SmolLM3-3B ] && echo token || echo char)
  if [ "$S" = Qwen3-14B ]; then HR=$AD/$T/HD-rank-b0; HA=$O/$T/HD-assess-b1-kcurve; CR=$O/$T/KCURVE_b1
  else HR=$AD/$T/HD-S-$S-rank-b0; HA=$O/$T/HD-S-$S-assess-b1-kcurve; CR=$O/$T/KCURVE-S-$S-b1; fi
  mkdir -p $O/$T
  test -s $SM/config.json -a -s $HR/head_sets_contrast_trace.json -a -s $RUN/PACK.json || { echo "inputs not staged: $S $T"; return 2; }
  echo "[$(date -Is)] kcurve $S $T bins $BINS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  t=$(date +%s)
  PYTHONPATH=$HFPP python scripts/knockin_bins.py --task $T --model $SM --data $DATA --run-dir $RUN --out $HA --sets $HR/head_sets_contrast_trace.json \
    --yarn-factor 1.0 --split dev --bins $BINS --no-attr --site trace --event-mode $MODE
  echo "kcurve $S $T knockin rc=$? wall $(( $(date +%s) - t )) s"
  for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir $HA --kind $K --ks $BINS --out ${CR}_$K; echo "reader $S $T $K rc=$?"; done
  echo "KCURVE_DONE $S $T $(find $HA -mindepth 1 -maxdepth 1 -type d | wc -l) input dirs"
}
