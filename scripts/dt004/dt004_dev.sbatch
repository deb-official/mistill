#!/bin/bash
#SBATCH --job-name=dt004dev
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 3, the development batch on ONE GPU (PLAN §6 Stage 3; adapter spec v1.2): the first N_DEV (100) questions of mq_train's
# frozen order under prompt v2 -> teacher traces (TR-011-dev) -> pack -> event yields -> HD-MQ-dev = attribution + contrast readout +
# knock-in on the first N_RANK (50) questions (the teacher's development ranking for the MuSiQue calibration; the knock-in rate for the
# cost gate) -> base-student evaluation + M1 per site on all N_DEV -> the event-audit export for the author. Development only: nothing
# here touches mq_eval / mq_pairs. Every step skips on content; `sbatch -p rtx-devel` on AICR.
# DEV_TAG (default `dev` = the first batch's paths) names every output: data/musique/mq_<tag>, TR-011-<tag>, HD-MQ-<tag>,
# DT-004/eval/base_<tag>, REBUTTAL/B2/{events_<tag>.json, EVENTS_<tag>.txt, event_audit_<tag>/}; ORDER_KEY (e.g. dev_v2) renders the
# ids listed under that key of data/musique/split_v1_orders/mq_train_order_v2.json instead of split_v1's prefix (2026-10-23 amendment:
# the prefix is one component).
#   sbatch -p rtx-devel -t 04:00:00 --export=ALL,DEV_TAG=dev2,ORDER_KEY=dev_v2,N_DEV=150,N_RANK=60 scripts/dt004/dt004_dev.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; N_DEV="${N_DEV:-100}"; N_RANK="${N_RANK:-50}"; CAP="${CAP:-16384}"
TEACHER="$D/models/Qwen3-14B"; STUDENT="$D/models/Qwen3-4B"; VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
TAG="${DEV_TAG:-dev}"; R="$D/data/musique/mq_$TAG"; mkdir -p "$R" "$A/DT-004" "$A/REBUTTAL/B2"; ln -sfn "$D/data/musique/split_v1" "$R/split_v1"; DATA="$R/mq_train"; TR="$A/TR-011-$TAG"; HD="$A/HD-MQ-$TAG"
EVAL="$A/DT-004/eval/base_$TAG"; AUD="$A/REBUTTAL/B2/event_audit_$TAG"; ORDER_FILE="$D/data/musique/split_v1_orders/mq_train_order_v2.json"
stamp () { date -Is; }; tlog () { echo "{\"tag\": \"$TAG\", \"step\": \"$1\", \"wall_s\": $2, \"n\": ${3:-$N_DEV}, \"host\": \"$(hostname)\", \"at\": \"$(stamp)\"}" >> "$A/DT-004/DEV_TIMING.jsonl"; }
echo "[$(stamp)] dt004 dev batch $TAG on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) N_DEV=$N_DEV N_RANK=$N_RANK ORDER_KEY=${ORDER_KEY:-prefix}"
# 1 render (prompt v2; a PREFIX of the frozen order)
if [ ! -f "$DATA/manifest.jsonl" ] || [ "$(wc -l < "$DATA/manifest.jsonl")" -lt "$N_DEV" ]; then
  t=$(date +%s); python scripts/dt004/build_musique_sets.py render --out "$R" --sets mq_train --limit "$N_DEV" --force ${ORDER_KEY:+--order "$ORDER_FILE" --order-key "$ORDER_KEY"}; tlog render $(( $(date +%s) - t ))
fi
grep -q '"prompt_version": "v2"' "$DATA/manifest.jsonl" || { echo "manifest is not prompt v2"; exit 2; }
# 2 teacher traces
if [ "$(ls "$TR/generations/"*.txt 2>/dev/null | wc -l)" -lt "$N_DEV" ]; then
  t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$TEACHER" --data "$DATA" --split train --out "$TR" --thinking --max-new-tokens "$CAP" --yarn-factor 1.0 --chunk 50; tlog vllm_traces $(( $(date +%s) - t ))
fi
# 3 pack + yields
t=$(date +%s); python scripts/dt004/pack_traces.py --data "$DATA" --run "$TR" --model "$TEACHER" --max-new-tokens "$CAP" | tee "$TR/PACK.txt"
python scripts/dt004/events_yield.py --data "$DATA" --run "$TR" --model "$TEACHER" --out "$A/REBUTTAL/B2/events_$TAG.json" | tee "$A/REBUTTAL/B2/EVENTS_$TAG.txt"; tlog pack_yields $(( $(date +%s) - t ))
# 4 HD-MQ-dev: attribution on the first N_RANK (the manifest order = the frozen prefix), contrast readout, knock-in
if [ "$(ls "$HD/"*/attr.npz 2>/dev/null | wc -l)" -lt "$N_RANK" ]; then
  t=$(date +%s); python scripts/attribute_heads.py --task musique --model "$TEACHER" --data "$DATA" --run-dir "$TR" --out "$HD" --mode full --yarn-factor 1.0 --split train --limit "$N_RANK"; tlog attribution $(( $(date +%s) - t )) "$N_RANK"
fi
t=$(date +%s); python scripts/read_attribution.py --contrast --run-dir "$HD" --out "$HD/head_sets_contrast.json" > "$HD/CONTRAST.log" 2>&1; echo "contrast rc=$?"; grep -n "CONTRAST P2\|BH at\|calibration" "$HD/CONTRAST.log" | head -8; tlog contrast $(( $(date +%s) - t )) "$N_RANK"
if [ "$(ls "$HD/"*/pass2.done 2>/dev/null | wc -l)" -lt "$N_RANK" ]; then
  t=$(date +%s); python scripts/knockin_bins.py --task musique --model "$TEACHER" --data "$DATA" --run-dir "$TR" --out "$HD" --sets "$HD/head_sets_contrast.json" --yarn-factor 1.0 --split train --limit "$N_RANK" --bins 8,40; echo "knockin rc=$?"; tlog knockin $(( $(date +%s) - t )) "$N_RANK"
fi
python scripts/read_knockin.py --run-dir "$HD" 2>&1 | grep -v Warning > "$HD/KNOCKIN.log"; grep -A12 "KNOCK-IN" "$HD/KNOCKIN.log" | grep "^ *\(8\|40\) "
# 5 base-student evaluation + M1 per site on all N_DEV
if [ ! -f "$EVAL/mechanism.json" ]; then
  t=$(date +%s); python scripts/eval_student.py --task musique --model "$STUDENT" --data "$DATA" --traces "$TR" --split train --out "$EVAL" --thinking --max-new-tokens "$CAP" --yarn-factor 1.0 --vllm-python "$VPY"
  python scripts/eval_mechanism.py --task musique --model "$STUDENT" --data "$DATA" --traces "$TR" --split train --out "$EVAL" --yarn-factor 1.0; tlog eval_base $(( $(date +%s) - t ))
fi
# 6 the event-audit export (CPU) for the author
t=$(date +%s); python scripts/dt004/event_audit_export.py --data "$DATA" --run "$TR" --model "$TEACHER" --out "$AUD" --per-stratum 25 --per-question 2; tlog audit_export $(( $(date +%s) - t ))
python scripts/dt004/event_audit_read.py --audit "$AUD" --md "$AUD/READ_coverage.md" | tail -25
echo "[$(stamp)] DT004_DEV_DONE"
