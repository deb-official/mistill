#!/bin/bash
#SBATCH --job-name=dt004tr
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 6 (memo B2 §1b §5-§6; PLAN §6 Stage 6): ONE cell of the locked training grid on one GPU, then its `mq_val` evaluation
# (all 1,203 questions; the selection set) -> DT-004/runs/<RUN>/ and DT-004/eval/<RUN>_val/. ARM = vanilla | mech | randheads; LAM = λ
# for the mech arms (--lambda-p1 = --lambda-p2 = λ; loss phase P2 only); SEED = the training seed. Recipe = A2's bf16 recipe: lr 1e-5,
# global batch 8, warmup 0.05, 2 epochs, weight decay 0, --terms attn,inter --write-norm znote, k 40. Every arm reads the same 2,000
# locked ids in the same order (the 81 examples without a final-site event train on L_CoT only in the mech arms:
# targets_mq_mech/no_events.json). Pools: MISTILL = DT-004/pools/mistill_hd.json, RandHeads = DT-004/pools/randheads_pool0.json
# (--heads random --pool-seed 0); the trainer enforces an existing pool file. Refuses to start unless DT-004/ARTIFACTS.lock.json exists
# and the trainer, evaluator, pools and no_events.json match it. Resumable: --stop-after checkpoints and exits 0 before the wall limit;
# resubmit the same cell to continue (training resumes exactly; a finished evaluation is skipped). DRY=1: the lock check, then print the
# training command and exit (runs on a CPU node).
#   sbatch -p rtx-batch -J dt004tr_mech_l0.1_s0 --export=ALL,ARM=mech,LAM=0.1,SEED=0 scripts/dt004/dt004_train.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
ARM="${ARM:?vanilla|mech|randheads}"; SEED="${SEED:?}"; STUDENT=Qwen3-4B
case "$ARM" in
  vanilla)   RUN="${STUDENT}__vanilla_mq__s$SEED"; MECH=() ;;
  mech)      RUN="${STUDENT}__mech_mq_l${LAM:?}__s$SEED"; MECH=(--heads hd --pool-file "$A/DT-004/pools/mistill_hd.json") ;;
  randheads) RUN="${STUDENT}__mech_mq_randheads_pool0_l${LAM:?}__s$SEED"; MECH=(--heads random --pool-seed 0 --pool-file "$A/DT-004/pools/randheads_pool0.json") ;;
  *) echo "ARM must be vanilla, mech or randheads"; exit 2 ;;
esac
[ "$ARM" != vanilla ] && MECH+=(--mech-targets "$A/DT-004/targets_mq_mech" --student-head-sets "$A/HD-MQ-base/head_sets_contrast_final.json"
                               --k 40 --terms attn,inter --write-norm znote --lambda-p1 "$LAM" --lambda-p2 "$LAM" --phases p2)
OUT="$A/DT-004/runs/$RUN"; EVAL="$A/DT-004/eval/${RUN}_val"; mkdir -p "$OUT"
python - "$A" <<'PY' || { echo "ARTIFACTS.lock.json missing or not matching; not training"; [ -n "${DRY:-}" ] || exit 3; }
import hashlib, json, sys
from pathlib import Path
A = Path(sys.argv[1]); L = json.loads((A / "DT-004/ARTIFACTS.lock.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [f for f in ("scripts/train_student.py", "scripts/eval_student.py", "scripts/dt004/dt004_train.sbatch") if sha(f) != L["code_sha256"][f]]
bad += [k for k, v in L["pools"].items() if sha(A / k) != v]
bad += [k for k, v in L.get("files", {}).items() if sha(A / k) != v]
print("ARTIFACTS.lock check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
echo "[$(date -Is)] $RUN arm=$ARM lambda=${LAM:-} seed=$SEED on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) commit $(git rev-parse --short HEAD)"
if [ ! -f "$OUT/final/config.json" ]; then
  ${DRY:+echo} python scripts/train_student.py --task musique --student "$D/models/$STUDENT" --data "$D/data/musique/mq_train2k" --traces "$A/TR-011-train2k" \
    --targets "$A/DT-004/targets_mq" --split train --arm "$( [ "$ARM" = vanilla ] && echo vanilla || echo mech )" --out "$OUT" \
    --epochs 2 --global-batch 8 --lr 1e-5 --warmup 0.05 --weight-decay 0 --seed "$SEED" --bf16-params --thinking --yarn-factor 1.0 \
    --probe-every 50 --probe-notes 2 --probe-tokens 96 --stop-after "${STOP_AFTER:-80000}" "${MECH[@]}"
  rc=$?; [ -n "${DRY:-}" ] && exit 0; echo "[$(date -Is)] train rc $rc"; [ $rc -eq 0 ] || exit $rc
  [ -f "$OUT/final/config.json" ] || { echo "[$(date -Is)] checkpointed before the wall limit; resubmit this cell to continue"; exit 0; }
fi
if [ ! -f "$EVAL/metrics.json" ]; then
  python scripts/eval_student.py --task musique --model "$OUT/final" --data "$D/data/musique/mq_val" --traces "$A/TR-011-none" --split train \
    --out "$EVAL" --thinking --max-new-tokens 16384 --yarn-factor 1.0 --vllm-python "$VPY" --seed 0
  echo "[$(date -Is)] eval rc $?"
fi
echo "[$(date -Is)] $RUN $(python -c "import json;m=json.load(open('$EVAL/metrics.json'));print('F1',round(m['answer_f1'],4),'valid',round(m['answer_valid_rate'],4),'n',m['n'])" 2>/dev/null); DT004_TRAIN_DONE"
