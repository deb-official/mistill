#!/bin/bash
# DT-006 Stage 1c: the λ rule's validation eval of a finished cell -- slurm/dt_eval.sbatch body, SPLIT=val FORCE_M1=1 on the 100
# validation notes (tr006k / TR-007), the candidate's YaRN, token events, output artifacts/DT-001/eval/<cell>_val (the reader's form).
# A score enters select_lambda.py only after scripts/dt006/verify_val_icd.py --yarn-factor <YF> --m1 --log <.out> --log <.err> passes.
#   source slurm/site-<cluster>.sh && CELLS="<cell> ..." bash scripts/dt006/stage1c_val_eval.sh     (PART: rtx-devel,rtx-batch on AICR)
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"; cd "$D/repo"; source scripts/dt006/stage1c_cands.sh
export MISTILL_COMMIT=$(git rev-parse --short HEAD); A="$D/artifacts"
for C in ${CELLS:?set CELLS}; do
  CAND="${C%%__*}"; s1c_flags "$CAND"
  [ -f "$A/DT-001/runs/$C/done" ] || { echo "$C: no done marker -- skipped"; continue; }
  [ -e "$A/DT-001/eval/${C}_val" ] && { echo "$C: ${C}_val exists -- skipped"; continue; }
  j=$(env OUT_ROOT=DT-001 RUN_NAME="${C}_val" MODEL_PATH="$A/DT-001/runs/$C/final" SPLIT=val FORCE_M1=1 SRC_DATA=tr006k SRC_RUN=TR-007 \
        THINKING=$THK YARN_FACTOR=$YF EVENT_MODE=$EM sbatch --parsable -p "${PART:-rtx-devel,rtx-batch}" ${GRES:---gres=gpu:1} --mem=64G --time=02:00:00 \
        -J "s1cval_$C" slurm/dt_eval.sbatch | cut -d';' -f1)
  echo "$C: val eval $j (YaRN $YF, events $EM; commit $MISTILL_COMMIT; $(date -Is))"
done
