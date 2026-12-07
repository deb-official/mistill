#!/bin/bash
#SBATCH --job-name=dt006lmt
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 CodiEsp pilot -- THE LAYER-MATCHED RANDOM CONTROL (PLAN/DT-006-CODIESP.md §7, pre-registered 2026-10-31 ≈ 20:30 before any control code or
# output): a copy of codiesp_pilot_train.sbatch (locked; left untouched) with ONE arm, ARM=lm -- the pilot's randheads flags on the
# layer-matched pool pools_lm0/randheads_lm0.json (scripts/dt006/codiesp_lm_pool.py) -> run Qwen3-4B__mech_ce_randheads_lm0_l<LAM>__s<SEED>.
# Recipe, targets, data order, seeds and every flag are the pilot's. It refuses to train unless the pilot's ARTIFACTS.lock.json still
# matches the trainer and every locked input AND pilot/LM_LOCK.json (codiesp_lm_lock.py) matches this launcher, the chain, the pool
# builder and the lm pool. The rest of this header is the pilot launcher's, kept verbatim:
# DT-006 CodiEsp pilot (PLAN/DT-006-CODIESP.md §1 prediction, §3 "Pilot", §7; the programming pilot's pilot_train.sbatch on the codiesp
# task): ONE training run of the three-arm pilot on one GPU. ARM = vanilla (CoT-KD: CE + top-32 KL on the teacher's train500 traces) |
# mech (MISTILL: + the teacher's trace-site first-mention attention targets on the untrained student's own top-40, pools/mistill_hd.json) |
# randheads (the same flags on the matched random pool, pools/randheads_pool0.json, drawn once); SEED = the training seed; LAM = λ for
# the attention arms, fixed before training: default 0.1 = the clinical recipe's selected value for bf16 (PLAN §3 "the clinical λ
# selection rule"; NOT re-tuned here). Run names Qwen3-4B__{vanilla_ce, mech_ce_l<LAM>, mech_ce_randheads_pool0_l<LAM>}__s<SEED>
# (ce = CodiEsp). The recipe = the programming pilot's: lr 1e-5, global batch 8, warmup 0.05, 2 epochs, weight decay 0, bf16 params,
# thinking, --yarn-factor 2.0 (12.5k-token prompts; the Stage B / C convention), --event-mode char, --terms attn,inter --write-norm
# znote, k 40, --phases p2 (P2 + P2C events of site trace); `final/` is the model of record (no checkpoint selection). Every arm reads
# the same examples in the same order (the no-event items train on L_CoT only in the attention arms: targets_mech_train500/no_events.json).
# CHECKPOINT PLACEMENT (AICR /work is a 1 TB project quota): the run trains DIRECTLY into scratch, $RUNS_SCRATCH/<RUN> (default
# /scratch/$USER/mistill/codiesp_pilot/runs; ~45 GB of optimizer state while training, the 16 GB final/ after), and $A/DT-006/codiesp/
# pilot/runs/<RUN> is a SYMLINK to it, made here on first use -- every reader (eval, compare, lock) goes through the artifacts path.
# Scratch is purged by mtime after 30 days: back final/ up (Explorer) once the evaluation has read it.
# STUDENT_DEVICES=2 (amendment 2026-10-31 02:30, before any attention-arm outcome): the attention arms OOM on one 96 GB RTX at ≈ 87 GiB (the
# ≈ 80 supervised events per document and the in-process growth, rule 66) -> split the student's layers over two GPUs (the 8B smoke's layout;
# --gres=gpu:2), with STOP_AFTER ≈ 2,400 s segments so every ≈ 70 steps start a fresh process; the CoT-KD cells ran on one RTX (no capture).
# Resumable: --stop-after checkpoints and exits 0; rerun the same run to continue (exact resume). SMOKE=1: --limit ${SMOKE_N:-40}
# --epochs ${SMOKE_EPOCHS:-1}, run name suffixed _smoke, no lock check (throughput only). Real runs refuse to start unless
# $A/DT-006/codiesp/pilot/ARTIFACTS.lock.json (codiesp_pilot_lock.py) matches the trainer, this launcher, the pools, no_events.json, the
# target listings and the train manifest. Works on a rented box: set MISTILL_DURABLE / MISTILL_ROOT / RUNS_SCRATCH (run with bash).
#   ARM=mech SEED=0 sbatch -p rtx-batch --export=ALL scripts/dt006/codiesp_pilot_train.sbatch
#   ARM=mech SEED=0 SMOKE=1 sbatch -p rtx-devel --export=ALL scripts/dt006/codiesp_pilot_train.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; P="$A/DT-006/codiesp/pilot"; K="$D/data/codiesp/screen/train500"; source "$D/envs/mistill/bin/activate"
ARM="${ARM:?lm}"; SEED="${SEED:?}"; LAM="${LAM:-0.1}"; STUDENT=Qwen3-4B; TASK=codiesp; YF="${YF:-2.0}"
RS="${RUNS_SCRATCH:-/scratch/$USER/mistill/codiesp_pilot/runs}"
SFX=$([ -n "${SMOKE:-}" ] && echo _smoke || echo "")
case "$ARM" in
  lm) RUN="${STUDENT}__mech_ce_randheads_lm0_l${LAM}__s$SEED$SFX"; MECH=(--heads random --pool-seed 0 --pool-file "$P/pools_lm0/randheads_lm0.json") ;;
  *) echo "ARM must be lm (the layer-matched random control)"; exit 2 ;;
esac
[ "$ARM" != vanilla ] && MECH+=(--mech-targets "$P/targets_mech_train500" --student-head-sets "${STUDENT_SETS:-$P/HD-S-$STUDENT-b0/head_sets_contrast_trace.json}"
                               --k 40 --terms attn,inter --write-norm znote --lambda-p1 "$LAM" --lambda-p2 "$LAM" --phases p2)
LIM=(); [ -n "${SMOKE:-}" ] && LIM=(--limit "${SMOKE_N:-40}")
EP=$([ -n "${SMOKE:-}" ] && echo "${SMOKE_EPOCHS:-1}" || echo 2)
OUT="$RS/$RUN"; mkdir -p "$OUT" "$P/runs"
[ -e "$P/runs/$RUN" ] || ln -s "$OUT" "$P/runs/$RUN"
[ "$(readlink -f "$P/runs/$RUN")" = "$(readlink -f "$OUT")" ] || { echo "$P/runs/$RUN exists and is not $OUT; not training"; exit 2; }
if [ -z "${SMOKE:-}" ]; then
python - "$A" <<'PY' || { echo "ARTIFACTS.lock.json / LM_LOCK.json missing or not matching; not training"; [ -n "${DRY:-}" ] || exit 3; }
import hashlib, json, sys
from pathlib import Path
A = Path(sys.argv[1]); L = json.loads((A / "DT-006/codiesp/pilot/ARTIFACTS.lock.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [f for f in ("scripts/train_student.py", "scripts/dt006/codiesp_pilot_train.sbatch") if sha(f) != L["code_sha256"][f]]
bad += [k for k, v in L["files"].items() if sha(A / k) != v]
M = json.loads((A / "DT-006/codiesp/pilot/LM_LOCK.json").read_text())
bad += [f for f, h in M["code_sha256"].items() if sha(f) != h]
bad += [k for k, v in M["files"].items() if sha(A / k) != v]
print("ARTIFACTS.lock + LM_LOCK check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
fi
echo "[$(date -Is)] $RUN arm=$ARM lambda=$LAM seed=$SEED out=$OUT on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
if [ ! -f "$OUT/final/config.json" ]; then
  export CODIESP_INVENTORY="$K/inventory.json"
  t=$(date +%s)
  ${DRY:+echo} python scripts/train_student.py --task "$TASK" --student "$D/models/$STUDENT" --data "$K" \
    --traces "$P/TR-train500" --targets "$P/targets_train500" --split train --arm "$( [ "$ARM" = vanilla ] && echo vanilla || echo mech )" --out "$OUT" \
    --epochs "$EP" --global-batch 8 --lr 1e-5 --warmup 0.05 --weight-decay 0 --seed "$SEED" --bf16-params --thinking --yarn-factor "$YF" --event-mode char \
    --probe-every 50 --probe-notes 2 --probe-tokens 96 --stop-after "${STOP_AFTER:-80000}" ${STUDENT_DEVICES:+--student-devices "$STUDENT_DEVICES"} ${LIM[@]+"${LIM[@]}"} ${MECH[@]+"${MECH[@]}"}
  rc=$?; [ -n "${DRY:-}" ] && exit 0; echo "[$(date -Is)] train rc $rc"
  echo "{\"task\": \"codiesp_pilot\", \"tag\": \"$RUN\", \"step\": \"train_segment\", \"wall_s\": $(( $(date +%s) - t )), \"rc\": $rc, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"
  [ $rc -eq 0 ] || exit $rc
  [ -f "$OUT/final/config.json" ] || { echo "[$(date -Is)] checkpointed before the wall limit; rerun this run to continue"; exit 0; }
fi
echo "[$(date -Is)] $RUN DT006_LM_TRAIN_DONE"
