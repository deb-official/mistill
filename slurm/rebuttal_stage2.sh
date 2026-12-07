#!/bin/bash
# Rebuttal Stage 2 (ICLR 2027 discussion phase): the three discriminating training controls as NAMED CONFIGS over the
# DT-001 trainer, tier-1 size (all train notes, 2 epochs, global batch 8, bf16 params), each followed by its test-split
# evaluation. Same mechanics as dt001_grid.sh; outputs under artifacts/DT-001/runs|eval/ with their own names.
#
#   vanilla_evw4_t1   W2.1 event-weighted CoT-KD: --arm vanilla, CE/KL x4 at the teacher's event tokens + P1 window rows
#                     (trainer --event-weight; ev_extra logged; W chosen so the extra loss ~ MISTILL's 0.1*(P1+P2) ~ 0.25)
#   mech_uniform_t1   W2.3 event-local uniform-attention control: --heads uniform --terms attn (every head of the pool's
#                     layers, equal weights, no interaction term, no ranking)
#   mech_nowindow_t1  S2-F no-window arm: --window 0 (P1 events only)
#   mech_l<L>, mech_randheads_pool0_l<L>   DT-003 A2 (matched selection): the tier-1 MISTILL line and the frozen-pool-0 RandHeads line at
#                     lambda L for both phases (bf16), named by lambda so no cell collides with the paper's lambda-0.1 cells; val eval
#                     with EVAL_ON=val for the selection, the test eval once per locked pick (as W1.2: `_s0_test`).
#   mech_fp32_l<L>    W1.2 (D2): the fp32 MISTILL arm (no --bf16-params; peaks 97.5 GiB -> B200 only) at lambda L for
#                     both phases, evaluated on the 100 VAL notes (EVAL_ON=val, M1 forced) for the re-selection; the
#                     test eval + own-heads chain follow separately. P_TRAIN=b200-devel MEM=184G.
#
#   source slurm/site-aicr.sh && MODE=smoke  P_TRAIN=rtx-devel bash slurm/rebuttal_stage2.sh    # --limit 16 --epochs 1, 1 h
#   source slurm/site-aicr.sh && MODE=full   bash slurm/rebuttal_stage2.sh                      # rtx-batch, 8 h x 2 tasks
#   DRY=1 MODE=full bash slurm/rebuttal_stage2.sh
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D=$MISTILL_DURABLE
MODE="${MODE:-full}"
STUDENT="${STUDENT:-Qwen3-4B}"
SEEDS="${SEEDS:-0}"
ARMS="${ARMS:-vanilla_evw4_t1 mech_uniform_t1 mech_nowindow_t1}"
GR="${MISTILL_GRES:-gpu}"; G1="--gres=$GR:1"
EX="${EXCLUDE-${MISTILL_EXCLUDE-a0009}}"; X="${EX:+--exclude=$EX}"
case "$MODE" in
  smoke) P_TRAIN="${P_TRAIN:-rtx-devel}"; T_TRAIN="${T_TRAIN:-01:00:00}"; STOP_AFTER="${STOP_AFTER:-3000}"; TRAIN_LIMIT=16; EPOCHS=1; SUFFIX="${SUFFIX:-_smoke}"; ARRAY="--array=1-1"
         EXTRA_COMMON="${EXTRA_COMMON:---log-every 1}" ;;   # a 16-note smoke has 2 steps: log every step
  full)  P_TRAIN="${P_TRAIN:-rtx-batch}"; T_TRAIN="${T_TRAIN:-08:00:00}"; STOP_AFTER="${STOP_AFTER:-27000}"; TRAIN_LIMIT=""; EPOCHS=2; SUFFIX="${SUFFIX:-}"; ARRAY=""; EXTRA_COMMON="${EXTRA_COMMON:-}" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
P_EVAL="${P_EVAL:-$P_TRAIN}"; T_EVAL="${T_EVAL:-04:00:00}"
case "${EVAL_ON:-test}" in                       # as dt001_grid.sh: val for anything selected on, test for anything reported
  val)  EVAL_DATA=tr006k; EVAL_RUN=TR-007; EVAL_SPLIT=val;  FORCE_M1=1  ;;
  *)    EVAL_DATA=dtk;    EVAL_RUN=TR-008; EVAL_SPLIT=test; FORCE_M1="" ;;
esac
MEM="${MEM:-96G}"
MECH_TARGETS="${MECH_TARGETS:-$D/artifacts/DT-001/targets_mech_dtk}"
HEAD_SETS="${HEAD_SETS:-$D/artifacts/HD-S-$STUDENT/head_sets_contrast.json}"
LOCUS_SETS="${LOCUS_SETS:-$D/artifacts/HD-S-$STUDENT/head_sets_locus.json}"
[ -f "$LOCUS_SETS" ] || LOCUS_SETS=""
case "$STUDENT" in
  Qwen3*) THINKING=1; KL_MODE=topk; EVENT_MODE=char; YARN_FACTOR=2.0 ;;
  *)      THINKING=1; KL_MODE=uld;  EVENT_MODE=token; YARN_FACTOR=1.0 ;;
esac
# the Mech arm as selected on val (dt001_grid.sh): attention + interaction, znote write norm, k 40, lambda 0.1 / 0.1
MECH_COMMON="--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --lambda-p1 ${LP1:-0.1} --lambda-p2 ${LP2:-0.1}"
export MISTILL_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
[ "$(ls "$MECH_TARGETS"/*.mech.pt 2>/dev/null | wc -l)" -gt 0 ] || { echo "FATAL: no mech targets in $MECH_TARGETS"; exit 1; }
[ -f "$HEAD_SETS" ] || { echo "FATAL: no student head sets at $HEAD_SETS"; exit 1; }

submit() {   # submit <name> <ARM> <extra train args...>
  local NAME="$1" ARMV="$2"; shift 2
  local EXTRA="$* $EXTRA_COMMON"
  local BF16="${BF16_PARAMS-1}"                 # BF16_PARAMS="" -> fp32 master weights (the mech_fp32 arms)
  if [ -f "$D/artifacts/DT-001/runs/$NAME/done" ]; then echo "skip $NAME (done)"; return; fi
  if [ -n "${DRY:-}" ]; then echo "DRY $NAME :: arm=$ARMV $EXTRA (partition $P_TRAIN, wall $T_TRAIN, limit ${TRAIN_LIMIT:-ALL}, epochs $EPOCHS)"; return; fi
  local T E
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$STUDENT" ARM="$ARMV" SEED="$SEED" \
        THINKING=$THINKING KL_MODE=$KL_MODE YARN_FACTOR=$YARN_FACTOR LIMIT="$TRAIN_LIMIT" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HEAD_SETS" ${LOCUS_SETS:+STUDENT_LOCUS_SETS="$LOCUS_SETS"} \
        EPOCHS="$EPOCHS" GLOBAL_BATCH="${GLOBAL_BATCH:-8}" ${BF16:+BF16_PARAMS=1} STOP_AFTER="$STOP_AFTER" EXTRA_ARGS="$EXTRA" \
        sbatch --parsable $X $G1 -p "$P_TRAIN" --time="$T_TRAIN" --mem="$MEM" $ARRAY -J "rb2_${NAME}" slurm/dt_train.sbatch | cut -d';' -f1)
  if [ "$MODE" = full ]; then
    E=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" MODEL_PATH="$D/artifacts/DT-001/runs/$NAME/final" \
          SRC_DATA="$EVAL_DATA" SRC_RUN="$EVAL_RUN" SPLIT="$EVAL_SPLIT" ${FORCE_M1:+FORCE_M1=1} THINKING=$THINKING EVENT_MODE=$EVENT_MODE YARN_FACTOR=$YARN_FACTOR \
          sbatch --parsable $X $G1 -p "$P_EVAL" --time="$T_EVAL" --dependency=afterok:$T -J "rb2e_${NAME}" slurm/dt_eval.sbatch | cut -d';' -f1)
    echo "$NAME: train $T -> eval $E"
  else
    echo "$NAME: smoke $T"
  fi
}

for SEED in $SEEDS; do
  for A in $ARMS; do
    NAME="${STUDENT}__${A}${SUFFIX}__s${SEED}"
    case "$A" in
      vanilla_evw4_t1)  submit "$NAME" vanilla "--event-weight ${EVW:-4} --probe-mode answer" ;;
      mech_uniform_t1)  submit "$NAME" mech "$MECH_COMMON --heads uniform --terms attn" ;;
      mech_nowindow_t1) submit "$NAME" mech "$MECH_COMMON --terms attn,inter --window 0" ;;
      mech_randheads_pool0_t1) submit "$NAME" mech "$MECH_COMMON --terms attn,inter --heads random --pool-seed 0" ;;   # W2.2: one frozen random pool (pool-seed 0), training seeds vary
      mech_fp32_l*)     L="${A#mech_fp32_l}"; BF16_PARAMS="" submit "$NAME" mech "--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $L --lambda-p2 $L" ;;
      mech_randheads_pool0_l*) L="${A#mech_randheads_pool0_l}"; submit "$NAME" mech "--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --heads random --pool-seed 0 --lambda-p1 $L --lambda-p2 $L" ;;   # DT-003 A2: frozen pool 0 at lambda L (bf16; the lambda-0.1 cells are mech_randheads_pool0_t1__s*)
      mech_l*)          L="${A#mech_l}"; submit "$NAME" mech "--write-norm znote --probe-mode answer --k 40 --tau-scale 1.0 --terms attn,inter --lambda-p1 $L --lambda-p2 $L" ;;   # DT-003 A2: MISTILL (ranked 40, attn + inter) at lambda L (bf16; the lambda-0.1 cells are mech__s*)
      *) echo "unknown arm $A"; continue ;;
    esac
  done
done
echo "Stage 2 $MODE submitted; read with: python scripts/read_dt.py --eval-dir $D/artifacts/DT-001/eval"
