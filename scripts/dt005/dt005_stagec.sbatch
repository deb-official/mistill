#!/bin/bash
#SBATCH --job-name=dt005c
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 screen, Stage C (the teacher's causal assay) for ONE task on one GPU: (1) the hook self-test on two inputs; (2) attribution
# on the RANKING batch (the Stage-B batch, RTAG) -> the contrast readout -> head_sets_contrast.json; (3) the ASSESSMENT batch's
# teacher traces (ATAG, disjoint inputs: the next ones in the frozen pool order) if missing; (4) knock-in / necessity of the ranked
# sets vs count-matched random and bottom sets at k = 8 / 40 on the assessment batch (--no-attr: it carries no ranking of its own);
# (5) the reader. Development only; every step skips on content.
#   TASK=eurlex RTAG=b0 ATAG=b1 sbatch -p rtx-batch --export=ALL scripts/dt005/dt005_stagec.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}" TORCH_CUDNN_SDPA_ENABLED=0
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.${SLURM_JOB_ID:-box}" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.${SLURM_JOB_ID:-box}"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; CAP="${CAP:-16384}"
TASK="${TASK:?}"; RTAG="${RTAG:?}"; ATAG="${ATAG:?}"; ROOT="${DATA_ROOT:?set DATA_ROOT to the task screen data root, e.g. D/data/eurlex57k/screen}"
OUT="$A/DT-005/$TASK"; RD="$ROOT/$RTAG"; AD="$ROOT/$ATAG"; TRR="$OUT/TR-$RTAG"; TRA="$OUT/TR-$ATAG"; HDR="$OUT/HD-rank-$RTAG"; HDA="$OUT/HD-assess-$ATAG"
TEACHER="$D/models/Qwen3-14B"; VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"   # cuDNN SDPA off for the HF passes (rule 45)
tlog () { echo "{\"task\": \"$TASK\", \"tag\": \"$RTAG>$ATAG\", \"step\": \"$1\", \"wall_s\": $2, \"n\": ${3:-0}, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] dt005 stage C $TASK rank=$RTAG assess=$ATAG on $(hostname) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
NR=$(wc -l < "$RD/manifest.jsonl"); NA=$(wc -l < "$AD/manifest.jsonl")
# 1 hook self-test (transparency, zero-ablation equivalence, attribution vs exact) on two ranking inputs
[ -f "$OUT/SELFTEST_$RTAG.log" ] || PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task "$TASK" --model "$TEACHER" --data "$RD" --run-dir "$TRR" --out "$OUT/HD-selftest-$RTAG" --mode selftest --yarn-factor 1.0 --split dev --limit 2 > "$OUT/SELFTEST_$RTAG.log" 2>&1; tail -12 "$OUT/SELFTEST_$RTAG.log"
# 2 attribution on the ranking batch + contrast readout (final-site events are the only decision events of these tasks)
if [ "$(ls "$HDR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task "$TASK" --model "$TEACHER" --data "$RD" --run-dir "$TRR" --out "$HDR" --mode full --yarn-factor 1.0 --split dev; echo "attribution rc=$?"; tlog attribution $(( $(date +%s) - t )) "$NR"
fi
python scripts/read_attribution.py --contrast --run-dir "$HDR" --out "$HDR/head_sets_contrast.json" > "$HDR/CONTRAST.log" 2>&1; echo "contrast rc=$?"; grep -n "CONTRAST P2\|BH at\|calibration\|no attributed" "$HDR/CONTRAST.log" | head -12
# 3 the assessment batch's teacher traces
if [ "$(ls "$TRA/generations/"*.txt 2>/dev/null | wc -l)" -lt "$NA" ]; then
  t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$TEACHER" --data "$AD" --split dev --out "$TRA" --thinking --max-new-tokens "$CAP" --yarn-factor 1.0 --chunk 50; tlog vllm_assess $(( $(date +%s) - t )) "$NA"
fi
python scripts/dt005/pack_screen.py --task "$TASK" --data "$AD" --run "$TRA" --model "$TEACHER" --max-new-tokens "$CAP" > "$TRA/PACK.log" 2>&1; echo "pack rc=$?"
python scripts/dt005/screen_events.py --task "$TASK" --data "$AD" --run "$TRA" --model "$TEACHER" --out "$OUT/EVENTS_$ATAG.json" | tail -20
# 4 knock-in / necessity of the RANKING batch's sets on the assessment batch
NKI=${KI_LIMIT:-$NA}; [ "$NKI" -gt "$NA" ] && NKI=$NA   # KI_LIMIT: the first n assessment inputs (your §4: up to 30 eligible units)
if [ "$(ls "$HDA/"*/pass2.done 2>/dev/null | wc -l)" -lt "$NKI" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task "$TASK" --model "$TEACHER" --data "$AD" --run-dir "$TRA" --out "$HDA" --sets "$HDR/head_sets_contrast.json" --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site final ${KI_LIMIT:+--limit $KI_LIMIT}; echo "knockin rc=$?"; tlog knockin $(( $(date +%s) - t )) "$NA"
fi
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HDA" --kind $K --out "$OUT/CAUSAL_${ATAG}_$K"; done
echo "[$(date -Is)] DT005_STAGEC_DONE $TASK"
