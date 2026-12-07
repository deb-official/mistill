#!/bin/bash
# dt002_grid.sh -- Stage 2 (PLAN/DT-002-QWQ.md §3): the seed-0 pair with the second teacher's sources, as named configs
# over the DT-001 trainer and evaluator. Arms: Qwen3-4B__mech_qwq__s<seed> (--arm mech, the tier-1 objective:
# attn + inter, znote, lambda 0.1 / 0.1, k 40, window from the targets, char events) and Qwen3-4B__vanilla_bf16_qwq__s<seed>
# (--arm vanilla); both bf16 parameters, 2 epochs, global batch 8, lr 1e-5, KL_MODE from D7; plus the base student's
# evaluation on the same traces (D5). Sources: TR-009 traces, DT-002/targets_dtk, DT-002/targets_mech_dtk, the base pool
# HD-S-Qwen3-4B-qwq; outputs under artifacts/DT-002/{runs,eval}. The trainer resumes from its checkpoint under
# --array=1-4%1 (4-h devel walls; STOP_AFTER keeps each task inside its wall); each eval waits on its training.
#   source slurm/site-aicr.sh && SEEDS=0 bash scripts/dt002/dt002_grid.sh          # DRY=1 prints the submissions
#   ARMS="mech vanilla base" selects (mechS = the D1' arm, PLAN §6.3); KL_MODE=uld for the D7 fallback (BOTH arms, parity).
#   LOCAL=1 ARMS="mech vanilla" bash scripts/dt002/dt002_grid.sh     # on a rented box: one GPU per arm, eval after training
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; D=$MISTILL_DURABLE
SEEDS="${SEEDS:-0}"; ARMS="${ARMS:-mech vanilla base}"; STUDENT=Qwen3-4B
P_TRAIN="${P_TRAIN:-rtx-devel}"; P_EVAL="${P_EVAL:-rtx-devel}"; GR="${MISTILL_GRES:-gpu}"; G1="--gres=$GR:1"
EX="${EXCLUDE-${MISTILL_EXCLUDE-a0009}}"; X="${EX:+--exclude=$EX}"; T_TRAIN="${T_TRAIN:-04:00:00}"; T_EVAL="${T_EVAL:-04:00:00}"; ARRAY="${ARRAY:-1-4%1}"
STOP_AFTER="${STOP_AFTER:-13500}"; KL_MODE="${KL_MODE:-topk}"
MECH_TARGETS="$D/artifacts/DT-002/targets_mech_dtk"; HEAD_SETS="$D/artifacts/HD-S-$STUDENT-qwq/head_sets_contrast.json"; LOCUS_SETS="$D/artifacts/HD-S-$STUDENT-qwq/head_sets_locus.json"
[ -f "$LOCUS_SETS" ] || LOCUS_SETS=""
MECH_FLAGS="--terms ${TERMS:-attn,inter} --write-norm znote --probe-mode answer --lambda-p1 ${LP1:-0.1} --lambda-p2 ${LP2:-0.1} --event-mode char"
export MISTILL_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
# input gates (a run whose targets or pool are missing trains a degenerate objective and still writes 'done')
[ -f "$D/artifacts/TR-009/NORMALIZED.json" ] || { echo "FATAL: TR-009 not normalized"; exit 1; }
n_lt=$(ls "$D/artifacts/DT-002/targets_dtk"/*.pt 2>/dev/null | wc -l); [ "$n_lt" -gt 0 ] || { echo "FATAL: no logit targets under DT-002/targets_dtk"; exit 1; }
case " $ARMS " in *" mech "*) n_mt=$(ls "$MECH_TARGETS"/*.mech.pt 2>/dev/null | wc -l); [ "$n_mt" -gt 0 ] || { echo "FATAL: no mech targets"; exit 1; }
  [ -f "$HEAD_SETS" ] || { echo "FATAL: no base pool at $HEAD_SETS"; exit 1; } ;; esac
# parity gate: both arms must train on the SAME notes. load_corpus keeps a train note only if it has a logit target and,
# for the mech arm, a mech target -- so a partial target pass would train the arms on different sets (ALLOW_PARTIAL=1
# overrides, for smokes only).
read -r n_tr n_tr_lt n_tr_mt < <(python3 - "$D" <<'PY'
import json, sys
from pathlib import Path
D = Path(sys.argv[1]); A = D / "artifacts/TR-009/examples"
ok = lambda r: bool(r.get("answer_valid") and r.get("think_closed") and not r.get("degenerate"))
ids = [m["example_id"] for m in map(json.loads, (D / "data/mimic4/dtk/manifest.jsonl").read_text().splitlines())
       if m.get("split") == "train" and (A / m["example_id"] / "record.json").exists() and ok(json.loads((A / m["example_id"] / "record.json").read_text()))]
lt = sum((D / "artifacts/DT-002/targets_dtk" / f"{e}.pt").exists() for e in ids)
mt = sum((D / "artifacts/DT-002/targets_mech_dtk" / f"{e}.mech.pt").exists() for e in ids)
print(len(ids), lt, mt)
PY
)
echo "parity gate: $n_tr trainable train notes, $n_tr_lt with logit targets, $n_tr_mt with mech targets"
if [ -z "${ALLOW_PARTIAL:-}" ]; then
  [ "$n_tr_lt" -eq "$n_tr" ] || { echo "FATAL: logit targets missing for $((n_tr - n_tr_lt)) trainable notes"; exit 1; }
  case " $ARMS " in *" mech "*) [ "$n_tr_mt" -eq "$n_tr" ] || { echo "FATAL: mech targets missing for $((n_tr - n_tr_mt)) trainable notes"; exit 1; } ;; esac
fi
# LOCAL=1: run here (a rented box) instead of submitting -- the SAME env assignments, one GPU per arm from GPUS (default:
# every visible GPU in order), each arm's evaluation right after its training in the same lane, logs in LOGD; the
# cluster path (sbatch) is unchanged. A box run writes the same DT-002/{runs,eval}/<name> dirs as a cluster copy would:
# pull them into a staging dir and rename the race loser (playbook rule 38), never rsync over a cluster copy.
LOCAL="${LOCAL:-}"; LOGD="${LOGD:-${MISTILL_ROOT:-$D}/slurmlogs}"; mkdir -p "$LOGD"
read -r -a GPUL <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')}"; gi=0
echo "DT-002 pair: KL_MODE=$KL_MODE | logit targets $n_lt | mech targets ${n_mt:-n/a} | mech flags [$MECH_FLAGS] | ${LOCAL:+LOCAL gpus [${GPUL[*]}] | }$P_TRAIN / $P_EVAL | array $ARRAY stop-after $STOP_AFTER"
eval_env () {  # <run_name> <model_path>
  EVENV=(OUT_ROOT=DT-002 RUN_NAME="$1" MODEL_PATH="$2" SRC_DATA=dtk SRC_RUN=TR-009 SPLIT=test THINKING=1 EVENT_MODE=char YARN_FACTOR=2.0 LAS_SIM=DT-002/las_sim/final)
}
submit_eval () {  # <run_name> <model_path> [dependency]
  eval_env "$1" "$2"
  env "${EVENV[@]}" sbatch --parsable $X $G1 -p "$P_EVAL" --time="$T_EVAL" ${3:+--dependency=afterok:$3} -J "dt2e_$1" slurm/dt_eval.sbatch | cut -d';' -f1
}
for SEED in $SEEDS; do
  for A in $ARMS; do
    case "$A" in
      base) NAME="${STUDENT}__base__s${SEED}"; [ -n "${DRY:-}" ] && { echo "DRY eval $NAME"; continue; }
            [ -f "$D/artifacts/DT-002/eval/$NAME/mechanism.json" ] && { echo "skip $NAME (eval done)"; continue; }
            if [ -n "$LOCAL" ]; then echo "base eval runs on the cluster (LOCAL skips it)"; continue; fi
            echo "$NAME: eval $(submit_eval "$NAME" "$STUDENT")"; continue ;;
      mech) NAME="${STUDENT}__mech_qwq__s${SEED}"; ARM=mech; EXTRA="$MECH_FLAGS"; MT="$MECH_TARGETS" ;;
      mechS) NAME="${STUDENT}__mech_qwqS__s${SEED}"; ARM=mech; EXTRA="$MECH_FLAGS"; MT="$D/artifacts/DT-002/targets_mech_dtk_short"   # D1' (PLAN §6.3): the pool ranked on the training distribution
             n_ms=$(ls "$MT"/*.mech.pt 2>/dev/null | wc -l); [ "$n_ms" -gt 0 ] || { echo "FATAL: no D1' mech targets under $MT"; exit 1; } ;;
      vanilla) NAME="${STUDENT}__vanilla_bf16_qwq__s${SEED}"; ARM=vanilla; EXTRA=""; MT="" ;;
      *) echo "unknown arm $A"; continue ;;
    esac
    [ -f "$D/artifacts/DT-002/runs/$NAME/done" ] && [ -z "$LOCAL" ] && { echo "skip $NAME (done)"; continue; }
    TRENV=(OUT_ROOT=DT-002 TARGETS_ROOT=DT-002 SRC_DATA=dtk SRC_RUN=TR-009 TEACHER=QwQ-32B-dt002 RUN_NAME="$NAME" STUDENT="$STUDENT" ARM="$ARM" SEED="$SEED"
           THINKING=1 KL_MODE="$KL_MODE" YARN_FACTOR=2.0 BF16_PARAMS=1 EPOCHS="${EPOCHS:-2}" GLOBAL_BATCH="${GLOBAL_BATCH:-8}" STOP_AFTER="$STOP_AFTER" EXTRA_ARGS="$EXTRA")
    [ "$ARM" = mech ] && TRENV+=(MECH_TARGETS="$MT" STUDENT_HEAD_SETS="$HEAD_SETS") && [ -n "$LOCUS_SETS" ] && TRENV+=(STUDENT_LOCUS_SETS="$LOCUS_SETS")
    if [ -n "${DRY:-}" ]; then echo "DRY $NAME :: ${TRENV[*]}"; continue; fi
    if [ -n "$LOCAL" ]; then
      g="${GPUL[$gi]:?no GPU left for $NAME (GPUS=${GPUL[*]})}"; gi=$((gi + 1)); eval_env "$NAME" "$D/artifacts/DT-002/runs/$NAME/final"
      ( env "${TRENV[@]}" CUDA_VISIBLE_DEVICES="$g" bash slurm/dt_train_body.sh > "$LOGD/dt2_$NAME.train.log" 2>&1; rc=$?
        echo "TRAIN_EXIT $NAME rc=$rc $(date -Is)" >> "$LOGD/dt2_pair.log"
        if [ $rc -eq 0 ] && [ -f "$D/artifacts/DT-002/runs/$NAME/done" ] && [ -z "${NO_EVAL:-}" ]; then
          env "${EVENV[@]}" CUDA_VISIBLE_DEVICES="$g" SLURM_JOB_ID="local$g" bash slurm/dt_eval_body.sh > "$LOGD/dt2_$NAME.eval.log" 2>&1
          echo "EVAL_EXIT $NAME rc=$? $(date -Is)" >> "$LOGD/dt2_pair.log"
        fi ) &
      echo "$NAME: LOCAL on GPU $g (pid $!; logs $LOGD/dt2_$NAME.{train,eval}.log, markers in $LOGD/dt2_pair.log)"
      continue
    fi
    T=$(env "${TRENV[@]}" sbatch --parsable $X $G1 -p "$P_TRAIN" --time="$T_TRAIN" --array="$ARRAY" -J "dt2_${NAME}" slurm/dt_train.sbatch | cut -d';' -f1)
    E=$(submit_eval "$NAME" "$D/artifacts/DT-002/runs/$NAME/final" "$T")
    echo "$NAME: train $T (array $ARRAY) -> eval $E"
  done
done
[ -n "$LOCAL" ] && { echo "LOCAL lanes started; waiting"; wait; echo "PAIR_DONE $(date -Is)" >> "$LOGD/dt2_pair.log"; }
echo "read with: bash scripts/dt002/read_dt002.sh"
