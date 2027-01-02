#!/bin/bash
# DT-013 pull-back (PLAN/DT-013-MCD.md §10), on AICR as a cpu job: for each Lambda cell whose run dir on its box has `done`, copy the run
# dir (no checkpoint) to scratch, verify every file by sha256 against the box, then do what aicr_cell.sbatch does after training: the
# run dir without final/ to artifacts/DT-001/runs/<run>, final/ as a symlink to scratch, `done` last, and the test evaluation
# (rtx-devel, twice) and own-heads chain (b200-batch) submitted. Polls every 10 min; resubmits itself before its wall until all are in.
#   CELLS="Qwen3-4B__cotkd_mcd__s0@203.0.113.10 ..." sbatch -p cpu -A "$AICR_PROJECT" -c 2 --mem 8G -t 23:00:00 -J dt013-pull \
#     -o /scratch/$USER/dt013_run/slurmlogs/%x.%j.out --export=ALL scripts/dt013/lambda_pullback.sh
# Progress lines: PULLED / VERIFY FAILED / COPIED / EVAL_SUBMITTED / CHAIN_SUBMITTED / ALL_PULLED.
set -uo pipefail
: "${CELLS:?}"
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
: "${AICR_PROJECT:?set AICR_PROJECT in slurm/site.local.sh}" "${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}"
export MISTILL_DURABLE="$AICR_DURABLE" MISTILL_ROOT=/scratch/$USER/dt013_run MISTILL_SITE=aicr MISTILL_CUDA_MODULE=cuda/13.1.1
D=$MISTILL_DURABLE; A=$D/artifacts; C=$MISTILL_ROOT/repo; BOXROOT="${BOXROOT:-/home/ubuntu/dt013/mistill}"
KEY="$HOME/.ssh/id_ed25519_lambda"; SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=30)
stamp() { date -u +%H:%M:%S; }
t0=$(date +%s); WALL=$(( ${PULL_WALL_H:-22} * 3600 ))
while :; do
  left=0
  for c in $CELLS; do
    RUN=${c%@*}; H=${c#*@}; RS="$MISTILL_ROOT/runs/$RUN"; RW="$A/DT-001/runs/$RUN"
    [ -f "$RW/done" ] && continue
    left=$((left + 1))
    "${SSH[@]}" "ubuntu@$H" "test -f $BOXROOT/artifacts/DT-001/runs/$RUN/done" 2>/dev/null || continue
    mkdir -p "$RS"
    rsync -a -e "ssh -i $KEY -o BatchMode=yes" --exclude checkpoint.pt --exclude checkpoint.pt.tmp "ubuntu@$H:$BOXROOT/artifacts/DT-001/runs/$RUN/" "$RS/" \
      || { echo "[$(stamp)] RSYNC FAILED $RUN"; continue; }
    "${SSH[@]}" "ubuntu@$H" "cd $BOXROOT/artifacts/DT-001/runs/$RUN && find . -type f ! -name 'checkpoint.pt*' -print0 | sort -z | xargs -0 sha256sum" > "$RS.box.sha256" 2>/dev/null
    (cd "$RS" && find . -type f ! -name 'checkpoint.pt*' -print0 | sort -z | xargs -0 sha256sum) > "$RS.aicr.sha256"
    if [ ! -s "$RS.box.sha256" ] || ! cmp -s "$RS.box.sha256" "$RS.aicr.sha256"; then echo "[$(stamp)] VERIFY FAILED $RUN"; continue; fi
    echo "[$(stamp)] PULLED $RUN ($(wc -l < "$RS.aicr.sha256") files, sha256 verified)"
    mkdir -p "$RW" && rsync -a --exclude /final --exclude /done "$RS/" "$RW/" && ln -sfn "$RS/final" "$RW/final" && [ -f "$RW/final/config.json" ] \
      && cp "$RS/done" "$RW/done" && echo "[$(stamp)] COPIED $RW (final: symlink to scratch)" || { echo "[$(stamp)] COPY FAILED $RUN"; continue; }
    EV="ALL,OUT_ROOT=DT-001,RUN_NAME=$RUN,MODEL_PATH=$RW/final,SRC_DATA=dtk,SRC_RUN=TR-008,SPLIT=test,THINKING=1,EVENT_MODE=char,YARN_FACTOR=2.0"
    e1=$(sbatch --parsable -A "$AICR_PROJECT" -p rtx-devel --exclude=a0009 -J "ev-$RUN" --export="$EV" "$C/slurm/dt_eval.sbatch")
    e2=$(sbatch --parsable -A "$AICR_PROJECT" -p rtx-devel --exclude=a0009 -J "ev-$RUN" --export="$EV" --dependency=afterany:$e1 "$C/slurm/dt_eval.sbatch")
    echo "[$(stamp)] EVAL_SUBMITTED $RUN $e1 $e2"
    c1=$(sbatch --parsable -A "$AICR_PROJECT" -p b200-batch --gres=gpu:1 -c 12 --mem=96G -t 24:00:00 -J "ch-$RUN" \
         --export="ALL,ARM=$RUN,STAGES=hds m4,LANES=3" "$C/slurm/dt001_s6_arm.sbatch")
    echo "[$(stamp)] CHAIN_SUBMITTED $RUN $c1"
    left=$((left - 1))
  done
  [ "$left" -eq 0 ] && { echo "[$(stamp)] ALL_PULLED"; exit 0; }
  if [ $(( $(date +%s) - t0 )) -gt "$WALL" ]; then
    j=$(sbatch --parsable -p cpu -A "$AICR_PROJECT" -c 2 --mem 8G -t 23:00:00 -J dt013-pull -o "$MISTILL_ROOT/slurmlogs/%x.%j.out" --export=ALL "$C/scripts/dt013/lambda_pullback.sh")
    echo "[$(stamp)] RESUBMITTED as $j ($left cells left)"; exit 0
  fi
  sleep 600
done
