#!/bin/bash
# DT-001 (MISTILL) run launcher: the pilot, the lambda grid, the tier-1 Mech rows and the
# ablations, all as NAMED CONFIGS over one trainer + one evaluator. Separate from dt_grid.sh on
# purpose -- that script is the baseline campaign's record and its outputs are the rows the paper
# compares against, so it stays frozen; this one writes under artifacts/DT-001/.
#
# Every arm here is `--arm mech` plus flags: that is the design (PLAN/DT-001 §7), and it means an
# ablation differs from Mech in exactly the flags its name says and in nothing else, which the
# dumped config.json makes auditable.
#
#   source slurm/site-aicr.sh && MODE=pilot  bash slurm/dt001_grid.sh
#   source slurm/site-aicr.sh && MODE=lambda bash slurm/dt001_grid.sh
#   MODE=ablations ARMS="p1only p2only randheads randpos" bash slurm/dt001_grid.sh
#   DRY=1 MODE=lambda bash slurm/dt001_grid.sh        # print what would be submitted
#
# Evaluation: the pilot and the lambda grid are scored on the 100 VAL notes (tr006k / TR-007 --
# never on test, PLAN §3), with M1 forced on so the pre-registered tie-break (M1 P2C) exists.
# Tier-1 rows are scored on the 150 test notes like every DT-000 row.
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D=$MISTILL_DURABLE
MODE="${MODE:-pilot}"
STUDENT="${STUDENT:-Qwen3-4B}"
SEEDS="${SEEDS:-0}"
TRAIN_LIMIT="${TRAIN_LIMIT-100}"                  # notes trained on; the pilot and grid size. TRAIN_LIMIT="" = the whole train split (tier 1)
# PART is accepted as an alias for both, because m2m3m5_chain.sh spells it that way and mixing
# the two silently sends a job to rtx-batch (874 pending) instead of rtx-devel (starts in ~2 s).
P_TRAIN="${P_TRAIN:-${PART:-${MISTILL_PART:-rtx-devel}}}"; P_EVAL="${P_EVAL:-$P_TRAIN}"
GR="${MISTILL_GRES:-gpu}"; G1="--gres=$GR:1"
EX="${EXCLUDE-${MISTILL_EXCLUDE-a0009}}"; X="${EX:+--exclude=$EX}"
T_TRAIN="${T_TRAIN:-04:00:00}"; T_EVAL="${T_EVAL:-04:00:00}"
# STOP_AFTER (s): the trainer checkpoints and exits 0 before the wall so the 2-task array resumes
# exactly; must be < T_TRAIN. 4 h wall -> 13500; 8 h -> 27000 (the body's default).
STOP_AFTER="${STOP_AFTER:-13500}"
MECH_TARGETS="${MECH_TARGETS:-$D/artifacts/DT-001/targets_mech_dtk}"
# Flags every arm carries since 2026-09-20 (PLAN §1a / §2.2 gate 4): the write term is compared as a
# per-note z-score (the pre-registered squared error has a degenerate constant minimum, measured),
# and the generation probe tests answer formation after </think>. WRITE_NORM=none reproduces the
# original form for its reported negative.
# The Mech arm as SELECTED on val (PLAN §1, §2.3, 2026-09-21): attention + interaction only. The write
# term was pre-registered, measured harmful in both forms, and removed; TERMS=attn,write,inter re-runs it
# as the reported negative (ablation "write" below). Every arm here inherits TERMS unless its flag
# overrides it -- so the launcher, not a per-run flag, decides what "Mech" means.
TERMS="${TERMS:-attn,inter}"
WRITE_NORM="${WRITE_NORM:-znote}"; COMMON="--terms $TERMS --write-norm $WRITE_NORM --probe-mode ${PROBE_MODE:-answer}"
export MISTILL_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)

case "$STUDENT" in
  Qwen3*) THINKING=1; KL_MODE=topk; EVENT_MODE=char; YARN_FACTOR=2.0 ;;
  *)      THINKING=1; KL_MODE=uld;  EVENT_MODE=token; YARN_FACTOR=1.0 ;;
esac
HEAD_SETS="${HEAD_SETS:-$D/artifacts/HD-S-$STUDENT/head_sets_contrast.json}"
LOCUS_SETS="${LOCUS_SETS:-$D/artifacts/HD-S-$STUDENT/head_sets_locus.json}"
[ -f "$LOCUS_SETS" ] || { echo "note: no student locus sets ($LOCUS_SETS); the P1 window will use the emission set"; LOCUS_SETS=""; }

# Gate on the inputs before submitting anything: a run whose targets or head sets are missing
# trains a degenerate objective and still writes a 'done' marker.
n_tgt=$(ls "$MECH_TARGETS"/*.mech.pt 2>/dev/null | wc -l)
[ "$n_tgt" -gt 0 ] || { echo "FATAL: no mech targets in $MECH_TARGETS"; exit 1; }
[ -f "$HEAD_SETS" ] || { echo "FATAL: no student head sets at $HEAD_SETS"; exit 1; }
echo "arm: mech terms=$TERMS write_norm=$WRITE_NORM | student $STUDENT | $n_tgt mech targets | heads $(basename "$(dirname "$HEAD_SETS")") | train on ${TRAIN_LIMIT:-ALL} notes | wall $T_TRAIN stop-after ${STOP_AFTER}s | partitions $P_TRAIN / $P_EVAL"

submit() {   # submit <name> <extra train args...>
  local NAME="$1"; shift
  local EXTRA="$COMMON $*"
  if [ -f "$D/artifacts/DT-001/runs/$NAME/done" ]; then echo "skip $NAME (done)"; return; fi
  if [ -n "${DRY:-}" ]; then echo "DRY $NAME :: $EXTRA"; return; fi
  local T E
  T=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" STUDENT="$STUDENT" ARM=mech SEED="$SEED" \
        THINKING=$THINKING KL_MODE=$KL_MODE YARN_FACTOR=$YARN_FACTOR LIMIT="$TRAIN_LIMIT" \
        MECH_TARGETS="$MECH_TARGETS" STUDENT_HEAD_SETS="$HEAD_SETS" ${LOCUS_SETS:+STUDENT_LOCUS_SETS="$LOCUS_SETS"} \
        EPOCHS="${EPOCHS:-2}" GLOBAL_BATCH="${GLOBAL_BATCH:-8}" BF16_PARAMS=1 STOP_AFTER="$STOP_AFTER" EXTRA_ARGS="$EXTRA" \
        sbatch --parsable $X $G1 -p "$P_TRAIN" --time="$T_TRAIN" -J "dt1_${NAME}" slurm/dt_train.sbatch | cut -d';' -f1)
  E=$(env OUT_ROOT=DT-001 RUN_NAME="$NAME" MODEL_PATH="$D/artifacts/DT-001/runs/$NAME/final" \
        SRC_DATA="$EVAL_DATA" SRC_RUN="$EVAL_RUN" SPLIT="$EVAL_SPLIT" ${FORCE_M1:+FORCE_M1=1} \
        THINKING=$THINKING EVENT_MODE=$EVENT_MODE YARN_FACTOR=$YARN_FACTOR \
        sbatch --parsable $X $G1 -p "$P_EVAL" --time="$T_EVAL" --dependency=afterok:$T -J "dt1e_${NAME}" slurm/dt_eval.sbatch | cut -d';' -f1)
  echo "$NAME: train $T -> eval $E"
}

# val for anything being selected on, test for anything being reported. EVAL_ON=test overrides for an
# ablation arm that is itself reported (the §6 controls RandHeads / RandPos, trained at tier-1 size).
case "${EVAL_ON:-$MODE}" in
  tier1|test) EVAL_DATA=dtk;    EVAL_RUN=TR-008; EVAL_SPLIT=test; FORCE_M1="" ;;
  *)          EVAL_DATA=tr006k; EVAL_RUN=TR-007; EVAL_SPLIT=val;  FORCE_M1=1  ;;
esac

for SEED in $SEEDS; do
case "$MODE" in
  pilot)
    submit "${STUDENT}__mech_pilot_${WRITE_NORM}__s${SEED}" "--lambda-p1 1.0 --lambda-p2 1.0 --probe-every ${PROBE_EVERY:-10}"
    ;;
  lambda)
    for L1 in ${L1S:-0.3 1 3}; do for L2 in ${L2S:-0.3 1 3}; do
      submit "${STUDENT}__mech_${WRITE_NORM}_l${L1}_${L2}__s${SEED}" "--lambda-p1 $L1 --lambda-p2 $L2"
    done; done
    ;;
  tier1)
    submit "${STUDENT}__mech${NAME_SUFFIX:-}__s${SEED}" "--lambda-p1 ${LP1:?set LP1 from the grid} --lambda-p2 ${LP2:?set LP2 from the grid}"   # NAME_SUFFIX e.g. _l0.03_0.1 or _250
    ;;
  ablations)
    LP1="${LP1:-1.0}"; LP2="${LP2:-1.0}"; LAM="--lambda-p1 $LP1 --lambda-p2 $LP2"
    for A in ${ARMS:-p1only p2only randpos randheads randboth nowindow bottom}; do
      case "$A" in
        p1only)    F="--phases p1" ;;
        p2only)    F="--phases p2" ;;
        randpos)   F="--positions random" ;;
        randheads) F="--heads random" ;;
        randboth)  F="--heads random --positions random" ;;
        nowindow)  F="--window 0" ;;
        nowrite)   F="--terms attn,inter" ;;           # = the Mech arm since 2026-09-21; kept for the pilot-era names
        write)     F="--terms attn,write,inter" ;;     # the pre-registered objective, run as the reported negative
        bottom)    F="--heads bottom" ;;
        noattn_p1) F="--phases p1 --terms inter" ;;
        nointer_p1) F="--phases p1 --terms attn" ;;
        noattn_p2) F="--phases p2 --terms inter" ;;
        nointer_p2) F="--phases p2 --terms attn" ;;
        k8)        F="--k 8" ;;
        k100)      F="--k 100" ;;
        tau0.5)    F="--tau-scale 0.5" ;;
        tau2)      F="--tau-scale 2.0" ;;
        *) echo "unknown ablation $A"; continue ;;
      esac
      submit "${STUDENT}__mech_${A}${NAME_SUFFIX:-}__s${SEED}" "$LAM $F"   # NAME_SUFFIX (e.g. _l0.1_0.1) keeps a re-run at another lambda from colliding with the first
    done
    ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
done
echo "DT-001 $MODE submitted; read with: python scripts/read_dt.py --eval-dir $D/artifacts/DT-001/eval"
