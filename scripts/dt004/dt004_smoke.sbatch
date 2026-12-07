#!/bin/bash
#SBATCH --job-name=dt004smoke
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 2: the 10-question teacher smoke on ONE GPU (PLAN/DT-004-GENERALITY.md §6 Stage 2; scripts/dt004/README.md).
# Partition on the command line: AICR `sbatch -p rtx-devel` (or rtx-batch), Explorer `sbatch -p multigpu --gres=gpu:h200:1`.
# Steps, each resumable / skipped on content, each timed into $S/TIMING.jsonl; a throughput table is written last:
#   0 render the first N (default 10) questions of mq_train's frozen order (development questions; a PREFIX of the order)
#   1 teacher traces with vLLM (envs/opd; the paper's decoding, cap 16,384, YaRN OFF: MuSiQue prompts fit the native window)
#   2 pack (answer validity / closure / degeneracy / official EM-F1 through the task adapter)
#   3 event yields on the real traces (CPU; the adapter's P2 / P2C / NULL counts, answer-in-candidates, bad tokenization)
#   4 HF attention recording: attribute_heads --task musique --mode full (pace per question, peak memory)
#   5 the contrast readout -> a PROVISIONAL head set (P2 / P2C; smoke only, never a frozen ranking)
#   6 logit + mech targets (--task musique; P2 / P2C pools, no locus)
#   7 a 20-step MISTILL training (and a vanilla twin): step time, peak memory  [student head set = the smoke's teacher set,
#     restricted to the student's shape; timing only]
#   8 base-student evaluation on the N questions through vLLM + the task scorer; M1 through the task
#   9 the masked-prefill pace (B1): the teacher on ONE clinical development case, top-40 set, N 1, clean / sham / target,
#     --regime prefill (chunk 1024) and --regime decode (prompt cache fresh), from the existing ef_pilot30a2 sets
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# vLLM on these cards (slurm/vllm_env.sh, not sourced wholesale because it activates envs/opd): the FlashInfer sampler JIT fails at
# warm-up on sm_120 (job 1471681, 2026-10-23) -> top-k / top-p sampling in torch; the cuda module supplies nvcc for any other JIT
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; S="$D/artifacts/DT-004/${SMOKE_TAG:-smoke10}"; A1="$D/artifacts/REBUTTAL/A1/pilot_dev30_au2"; mkdir -p "$S"   # SMOKE_TAG=smoke10_v2: prompt v2 (the v1 smoke stays as history)
TEACHER="$D/models/Qwen3-14B"; STUDENT="$D/models/Qwen3-4B"; N="${N_SMOKE:-10}"; CAP="${CAP:-16384}"
R="$D/data/musique/_${SMOKE_TAG:-smoke10}"; mkdir -p "$R"; ln -sfn "$D/data/musique/split_v1" "$R/split_v1"; DATA="$R/mq_train"
VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
stamp () { date -Is; }
memlog () { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "$S/mem.$1.log" 2>/dev/null & echo $!; }
peak () { sort -n "$S/mem.$1.log" 2>/dev/null | tail -1; }
tlog () { echo "{\"step\": \"$1\", \"wall_s\": $2, \"peak_mib\": \"${3:-}\", \"n\": $N, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(stamp)\"}" >> "$S/TIMING.jsonl"; }
echo "[$(stamp)] dt004 smoke on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) N=$N"
# 0 render
if [ ! -f "$DATA/manifest.jsonl" ] || [ "$(wc -l < "$DATA/manifest.jsonl")" -lt "$N" ]; then
  t=$(date +%s); python scripts/dt004/build_musique_sets.py render --out "$R" --sets mq_train --limit "$N" --force; tlog render $(( $(date +%s) - t ))
fi
# 1 vLLM traces
if [ "$(ls "$S/TR-011-smoke/generations/"*.txt 2>/dev/null | wc -l)" -lt "$N" ]; then
  t=$(date +%s); m=$(memlog vllm)
  "$VPY" scripts/vllm_generate.py --model "$TEACHER" --data "$DATA" --split train --out "$S/TR-011-smoke" --thinking --max-new-tokens "$CAP" --yarn-factor 1.0 --chunk "$N"
  kill $m 2>/dev/null; tlog vllm_traces $(( $(date +%s) - t )) "$(peak vllm)"
fi
# 2 pack
t=$(date +%s); python scripts/dt004/pack_traces.py --data "$DATA" --run "$S/TR-011-smoke" --model "$TEACHER" --max-new-tokens "$CAP" | tee "$S/PACK.txt"; tlog pack $(( $(date +%s) - t ))
# 3 event yields (CPU)
t=$(date +%s); python scripts/dt004/events_yield.py --data "$DATA" --run "$S/TR-011-smoke" --model "$TEACHER" --out "$S/events_smoke.json" | tee "$S/EVENTS.txt"
tlog events $(( $(date +%s) - t ))
# 4 attribution (HF attention recording)
if [ "$(ls "$S/HD-MQ-smoke/"*/attr.npz 2>/dev/null | wc -l)" -lt "$N" ]; then
  t=$(date +%s); m=$(memlog attr)
  python scripts/attribute_heads.py --task musique --model "$TEACHER" --data "$DATA" --run-dir "$S/TR-011-smoke" --out "$S/HD-MQ-smoke" --mode full --yarn-factor 1.0 --split train
  kill $m 2>/dev/null; tlog attribution $(( $(date +%s) - t )) "$(peak attr)"
fi
# 5 contrast readout -> provisional head set
t=$(date +%s); python scripts/read_attribution.py --contrast --run-dir "$S/HD-MQ-smoke" --out "$S/HD-MQ-smoke/head_sets_contrast.json" > "$S/HD-MQ-smoke/CONTRAST.log" 2>&1; echo "contrast rc=$?"; tail -3 "$S/HD-MQ-smoke/CONTRAST.log"; tlog contrast $(( $(date +%s) - t ))
HS="$S/HD-MQ-smoke/head_sets_contrast.json"
# 6 targets
t=$(date +%s); m=$(memlog targets)
python scripts/precompute_targets.py --task musique --model "$TEACHER" --data "$DATA" --traces "$S/TR-011-smoke" --out "$S/targets" --topk 32 --yarn-factor 1.0 --split train
python scripts/precompute_targets.py --task musique --mech --model "$TEACHER" --data "$DATA" --traces "$S/TR-011-smoke" --out "$S/targets_mech" --head-sets "$HS" --k 40 --yarn-factor 1.0 --split train
kill $m 2>/dev/null; tlog targets $(( $(date +%s) - t )) "$(peak targets)"
python scripts/dt002/target_stats.py --targets "$S/targets_mech" > "$S/target_stats.txt" 2>&1 || true
# 7 training smokes (20 steps each); the student's pool for TIMING ONLY = the smoke's teacher ranking projected into the student's
# shape (a reported run uses the student's own ranking, HD-MQ-base; the teacher's 40x40 set is outside a 36x32 student -- job 1471710)
HS_S="$S/HD-MQ-smoke/head_sets_student_SMOKE_ONLY.json"
python scripts/dt004/project_head_set.py --sets "$HS" --n-layers 36 --n-heads 32 --out "$HS_S"
for ARM in mech vanilla; do
  if [ ! -f "$S/run_${ARM}_smoke/done" ]; then
    t=$(date +%s); m=$(memlog train_$ARM)
    EXTRA=(); [ "$ARM" = mech ] && EXTRA=(--mech-targets "$S/targets_mech" --student-head-sets "$HS_S" --k 40 --terms attn,inter --write-norm znote --lambda-p1 0.1 --lambda-p2 0.1 --phases p2)
    python scripts/train_student.py --task musique --student "$STUDENT" --data "$DATA" --traces "$S/TR-011-smoke" --targets "$S/targets" --split train --arm "$ARM" \
      --out "$S/run_${ARM}_smoke" --epochs 2 --global-batch 1 --lr 1e-5 --bf16-params --thinking --yarn-factor 1.0 --log-every 1 --mem-debug --probe-every 10 --probe-notes 1 --probe-tokens 64 "${EXTRA[@]}"
    kill $m 2>/dev/null; tlog train_$ARM $(( $(date +%s) - t )) "$(peak train_$ARM)"
  fi
done
# 8 base-student evaluation (vLLM) + M1
if [ ! -f "$S/eval_base/mechanism.json" ]; then
  t=$(date +%s); m=$(memlog eval)
  python scripts/eval_student.py --task musique --model "$STUDENT" --data "$DATA" --traces "$S/TR-011-smoke" --split train --out "$S/eval_base" --thinking --max-new-tokens "$CAP" --yarn-factor 1.0 --vllm-python "$VPY"
  python scripts/eval_mechanism.py --task musique --model "$STUDENT" --data "$DATA" --traces "$S/TR-011-smoke" --split train --out "$S/eval_base" --yarn-factor 1.0
  kill $m 2>/dev/null; tlog eval_base $(( $(date +%s) - t )) "$(peak eval)"
fi
# 9 masked-prefill pace (B1 instrument; the teacher on one clinical development case)
for REG in prefill decode; do
  if [ ! -f "$S/ef_${REG}_pace/timing.jsonl" ]; then
    t=$(date +%s); m=$(memlog ef_$REG)
    python scripts/rebuttal/ef_intervene_generate.py --model "$TEACHER" --yarn-factor 4.0 --data-root "$D/data/mimic4" --set-prefix ef_pilot30a2 \
      --cases "$A1/cases.jsonl" --ledger "$A1/approval_ledger.csv" --accepted-only --limit 1 --n-samples 1 --conds original \
      --interventions clean,sham,target --set top40=@"$D/artifacts/HD-002/head_sets_contrast.json":P2C:40 --regime "$REG" --prefill-chunk 1024 --prompt-cache fresh \
      --out "$S/ef_${REG}_pace" --max-new-tokens 4096
    kill $m 2>/dev/null; tlog ef_$REG $(( $(date +%s) - t )) "$(peak ef_$REG)"
  fi
done
# throughput table
python scripts/dt004/dt004_throughput.py --smoke "$S" --md "$S/THROUGHPUT.md" && cat "$S/THROUGHPUT.md"
echo "[$(stamp)] DT004_SMOKE_DONE"
