#!/bin/bash
#SBATCH --job-name=dt005pt
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 programming pilot (record §6.5, the author's §7.6): ONE training run of the pilot on one GPU -> $A/DT-005/pilot/runs/<RUN>.
# ARM = vanilla (CoT-KD: CE + top-32 KL) | mech (MISTILL: + the teacher's r1 first-mention attention targets on the untrained student's own
# top-40, pools/mistill_hd.json) | randheads (the same flags on the matched random pool, pools/randheads_pool0.json, drawn once); SEED =
# the training seed; LAM = λ for the attention arms, fixed before training (default 0.01, DT-004's selected value for this recipe). The
# DT-004 recipe: lr 1e-5, global batch 8, warmup 0.05, 2 epochs, weight decay 0, bf16 params, --terms attn,inter --write-norm znote, k 40,
# loss phase P2 (P2 + P2C events of the site); `final/` is the model of record (no checkpoint selection). Every arm reads the same examples
# in the same order (the examples without a first-mention event train on L_CoT only in the attention arms: <mech>/no_events.json).
# Resumable: --stop-after checkpoints and exits 0; rerun the same run to continue (exact resume). SET = the KodCode set (smoke | train2k);
# SMOKE=1: --limit ${SMOKE_N:-80} --epochs ${SMOKE_EPOCHS:-2}, run name suffixed _smoke, no lock check (throughput only). Real runs refuse
# to start unless $A/DT-005/pilot/ARTIFACTS.lock.json matches the trainer, this launcher, the pools and no_events.json.
# Works on a rented box: set MISTILL_DURABLE / MISTILL_ROOT (no Slurm needed; run with bash).
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; P="$A/DT-005/pilot"; source "$D/envs/mistill/bin/activate"
ARM="${ARM:?vanilla|mech|randheads}"; SEED="${SEED:?}"; SET="${SET:?smoke|train2k}"; LAM="${LAM:-0.01}"; STUDENT=Qwen3-4B; TASK=bigcodebench_tci_r1
SFX=$([ -n "${SMOKE:-}" ] && echo _smoke || echo "")
case "$ARM" in
  vanilla)   RUN="${STUDENT}__vanilla_bcb__s$SEED$SFX"; MECH=() ;;
  mech)      RUN="${STUDENT}__mech_bcb_l${LAM}__s$SEED$SFX"; MECH=(--heads hd --pool-file "$P/pools${POOLS_SFX:-}/mistill_hd.json") ;;
  randheads) RUN="${STUDENT}__mech_bcb_randheads_pool0_l${LAM}__s$SEED$SFX"; MECH=(--heads random --pool-seed 0 --pool-file "$P/pools${POOLS_SFX:-}/randheads_pool0.json") ;;
  *) echo "ARM must be vanilla, mech or randheads"; exit 2 ;;
esac
[ "$ARM" != vanilla ] && MECH+=(--mech-targets "$P/targets_mech_$SET" --student-head-sets "${STUDENT_SETS:-$P/HD-S-$STUDENT-r1/head_sets_contrast_trace.json}"
                               --k 40 --terms attn,inter --write-norm znote --lambda-p1 "$LAM" --lambda-p2 "$LAM" --phases p2)
LIM=(); [ -n "${SMOKE:-}" ] && LIM=(--limit "${SMOKE_N:-80}")
EP=$([ -n "${SMOKE:-}" ] && echo "${SMOKE_EPOCHS:-2}" || echo 2)
OUT="$P/runs/$RUN"; mkdir -p "$OUT"
if [ -z "${SMOKE:-}" ]; then
python - "$A" "$SET" <<'PY' || { echo "ARTIFACTS.lock.json missing or not matching; not training"; [ -n "${DRY:-}" ] || exit 3; }
import hashlib, json, sys
from pathlib import Path
A, S = Path(sys.argv[1]), sys.argv[2]; L = json.loads((A / "DT-005/pilot/ARTIFACTS.lock.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [f for f in ("scripts/train_student.py", "scripts/dt005/pilot_train.sbatch") if sha(f) != L["code_sha256"][f]]
bad += [k for k, v in L["files"].items() if sha(A / k) != v]
print("ARTIFACTS.lock check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
fi
echo "[$(date -Is)] $RUN arm=$ARM lambda=$LAM seed=$SEED set=$SET on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
if [ ! -f "$OUT/final/config.json" ]; then
  ${DRY:+echo} python scripts/train_student.py --task "$TASK" --student "$D/models/$STUDENT" --data "$D/data/bigcodebench/kodcode/$SET" \
    --traces "$P/TR-$SET" --targets "$P/targets_$SET" --split train --arm "$( [ "$ARM" = vanilla ] && echo vanilla || echo mech )" --out "$OUT" \
    --epochs "$EP" --global-batch 8 --lr 1e-5 --warmup 0.05 --weight-decay 0 --seed "$SEED" --bf16-params --thinking --yarn-factor 1.0 \
    --probe-every 50 --probe-notes 2 --probe-tokens 96 --stop-after "${STOP_AFTER:-80000}" "${LIM[@]}" "${MECH[@]}"
  rc=$?; [ -n "${DRY:-}" ] && exit 0; echo "[$(date -Is)] train rc $rc"; [ $rc -eq 0 ] || exit $rc
  [ -f "$OUT/final/config.json" ] || { echo "[$(date -Is)] checkpointed before the wall limit; rerun this run to continue"; exit 0; }
fi
echo "[$(date -Is)] $RUN DT005_PILOT_TRAIN_DONE"
