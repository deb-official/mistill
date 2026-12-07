#!/bin/bash
#SBATCH --job-name=ef_arm
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-003 A1: one arm of the evidence-flip instrument on one GPU (rtx-devel; vLLM 0.29 falls back to HF on B200, so never
# a b200 partition). STAGE=gen runs the behavioural generations (ef_generate.py, vLLM, envs/opd); STAGE=hf computes the
# arm's reference means once (if absent) and runs the causal half (ef_intervene_generate.py, HF, envs/mistill).
# Resumable: both scripts skip finished generations; resubmit the same line to continue past the 4-h cap.
#   ARM: teacher | Qwen3-4B__mech__s0 | Qwen3-4B__vanilla_bf16__s0 | ... (a DT-001 run name)
#   TAG: the artifact dir under $DURABLE/artifacts/REBUTTAL/A1 (smoke_dev3 ...); PREFIX: the condition sets' prefix
#   N: samples per prompt; DRAWS: random draws for the controls; SETS: override the nominated sets (hf); OUT_SUB: hf out dir under the tag
#   (default hf/<arm>; cluster shards racing Lambda boxes use hf_shards/<arm>/aicr_shard<I>); MODEL_DIR: explicit model path
#   SHARD=I/N (hf): one shard of the cases (one per Lambda box; plan3/ef_merge_shards.py merges); PROMPT_CACHE=fresh (hf): prefill
#   per slot instead of one cached prompt per (case, cond) -- the 14B teacher at N=4 needs it on an 80 GB card; same draws
#   source slurm/site-aicr.sh; ARM=teacher TAG=smoke_dev3 PREFIX=ef_smoke3 N=2 STAGE=gen sbatch scripts/rebuttal/plan3/ef_arm.sbatch
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"
ARM="${ARM:?}"; TAG="${TAG:?}"; PREFIX="${PREFIX:-ef_dev}"; N="${N:-2}"; STAGE="${STAGE:-gen}"; DRAWS="${DRAWS:-3}"
A="$DURABLE/artifacts/REBUTTAL/A1/$TAG"; HS="$DURABLE/artifacts"
case "$ARM" in
  teacher) MODEL="$DURABLE/models/Qwen3-14B"; YF=4.0; SETS_DEF="--set named=L30H11,L38H39 --set top40=@$HS/HD-002/head_sets_contrast.json:P2C:40" ;;
  base)    MODEL="$DURABLE/models/Qwen3-4B"; YF=2.0; SETS_DEF="--set top40=@$HS/HD-S-Qwen3-4B/head_sets_contrast.json:P2C:40 --set top8=@$HS/HD-S-Qwen3-4B/head_sets_contrast.json:P2C:8" ;;
  base-Qwen3-*) MODEL="$DURABLE/models/${ARM#base-}"; YF="${YF:-2.0}"; SETS_DEF="" ;;   # DT-006 step 3 Stage 0: untrained base models by size (gen only)
  *)       MODEL="$HS/DT-001/runs/$ARM/final"; YF="${YF:-2.0}"; SETS_DEF="--set top40=@$HS/HD-S-$ARM/head_sets_contrast.json:P2C:40 --set top8=@$HS/HD-S-$ARM/head_sets_contrast.json:P2C:8" ;;
esac
# the fp32 CoT-KD references Qwen3-4B__vanilla__s{0,1,2} are DT-000 runs (bf16_params false); MODEL_DIR overrides everything
[ -n "${MODEL_DIR:-}" ] && MODEL="$MODEL_DIR"
[ -d "$MODEL" ] || { [ -d "$HS/DT-000/runs/$ARM/final" ] && MODEL="$HS/DT-000/runs/$ARM/final"; }
SETS="${SETS:-$SETS_DEF}"
echo "[$(date -Is)] ef_arm $STAGE arm=$ARM tag=$TAG prefix=$PREFIX n=$N on $(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} commit $(git rev-parse --short HEAD) model=$MODEL yarn=$YF"
[ -d "$MODEL" ] || { echo "FATAL: no model dir $MODEL"; exit 2; }
if [ "$STAGE" = gen ]; then
  ( source slurm/vllm_env.sh
    python scripts/rebuttal/ef_generate.py --model "$MODEL" --yarn-factor "$YF" --data-root "$DURABLE/data/mimic4" --set-prefix "$PREFIX" \
      --n-samples "$N" --out "$A/gen/$ARM" --max-new-tokens "${MAX_NEW:-16384}" --stop-after "${STOP_AFTER:-13000}" ${CONDS:+--conds "$CONDS"} ${LIMIT:+--limit "$LIMIT"} )
else
  source "$DURABLE/envs/mistill/bin/activate"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  RM="$A/ref_means/$ARM.pt"
  if [ ! -f "$RM" ]; then
    python scripts/rebuttal/ef_intervene_generate.py --model "$MODEL" --yarn-factor "$YF" --compute-reference-means \
      --ref-data "$DURABLE/data/mimic4/${REF_DATA:-tr006k}" --ref-run "$DURABLE/artifacts/${REF_RUN:-TR-007}" --ref-cases "$A/cases.jsonl" ${REF_LIMIT:+--ref-limit "$REF_LIMIT"} --ref-means "$RM"
  fi
  python scripts/rebuttal/ef_intervene_generate.py --model "$MODEL" --yarn-factor "$YF" --data-root "$DURABLE/data/mimic4" --set-prefix "$PREFIX" \
    --cases "$A/cases.jsonl" ${LEDGER:+--ledger "$LEDGER" --accepted-only} --conds "${CONDS:-original,flipped}" --n-samples "$N" --out "$A/${OUT_SUB:-hf/$ARM}" \
    $SETS --ref-means "$RM" --interventions "${INTERVENTIONS:-clean,sham,target,randheads,necessity,randsets}" --random-draws "$DRAWS" \
    --regime "${REGIME:-decode}" --max-new-tokens "${MAX_NEW:-16384}" --stop-after "${STOP_AFTER:-12600}" ${LIMIT:+--limit "$LIMIT"} \
    ${SHARD:+--shard "$SHARD"} ${PROMPT_CACHE:+--prompt-cache "$PROMPT_CACHE"} ${REVERSE:+--reverse}
fi
echo "[$(date -Is)] ef_arm $STAGE arm=$ARM exit"
