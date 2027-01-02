#!/bin/bash
#SBATCH -A ${AICR_PROJECT}
#SBATCH --gres=gpu:1
#SBATCH -N 1 -c 16 --mem=200G
#SBATCH -o /scratch/%u/dt013_run/slurmlogs/%x.%j.out
# DT-013 on AICR (PLAN/DT-013-MCD.md §10): one KIND per job, from the clone at $MISTILL_ROOT/repo (a bundle of the locked commit).
# The lock is checked first. Stage 1 writes artifacts/DT-013/mcd_stage1/Qwen3-4B. A training cell: the config-diff check against its
# reference cell (scripts/dt013/config_diff.py; refusal = exit 3), training on scratch with checkpoints (resubmits itself when the wall
# runs out), then the finished run dir without checkpoint.pt copied to artifacts/DT-001/runs/<run>, and its test evaluation
# (slurm/dt_eval.sbatch on rtx-devel, twice: resumable) and own-heads chain (slurm/dt001_s6_arm.sbatch, STAGES "hds m4", LANES 3) submitted.
#
# KIND                     run                                   reference (config diff)        recipe
#   stage1_teacher|student  artifacts/DT-013/mcd_stage1/Qwen3-4B  -                              Qwen3-14B YaRN 4 | Qwen3-4B YaRN 2
#   cotkd_mcd               Qwen3-4B__cotkd_mcd__s$SEED           Qwen3-4B__vanilla_bf16__s0     + MCD first512 + rejected      arm 1
#   cotkd_mcd_lenmatched    Qwen3-4B__cotkd_mcd_lenmatched__s0    Qwen3-4B__vanilla_bf16__s0     arm 1, alpha x n_trace / 500    §5.3
#   mcd_events              Qwen3-4B__mcd_events__s$SEED          Qwen3-4B__vanilla_bf16__s0     + MCD at P1/P2/P2C events      arm 2
#   mech_mcd                Qwen3-4B__mech_mcd__s$SEED            Qwen3-4B__mech__s0             MISTILL + MCD first512 + rej   arm 3
# Progress lines: STAGE1_DONE / CONFIG DIFF OK|REFUSED / TRAIN_DONE / TRAIN_RESUBMITTED / COPIED / EVAL_SUBMITTED / CHAIN_SUBMITTED.
set -uo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}" "${AICR_PROJECT:?set AICR_PROJECT in the submitted environment}"; KIND="${KIND:?}"; SEED="${SEED:-0}"
D=$MISTILL_DURABLE; A=$D/artifacts; C=$MISTILL_ROOT/repo; cd "$C" || exit 2
source "$D/envs/mistill/bin/activate"
export PYTHONPATH="$C/src:$C/scripts" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { date -u +%H:%M:%S; }
LOCK="$A/DT-013/LOCK.json"
[ -f "$LOCK" ] && python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISSING OR MISMATCH: stopping"; exit 3; }
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -1); secs=0
if [ -n "$lim" ] && [ "$lim" != UNLIMITED ]; then d=0; [[ "$lim" == *-* ]] && { d=${lim%%-*}; lim=${lim#*-}; }
  IFS=: read -r x y z <<< "$lim"; [ -z "${z:-}" ] && { z=$y; y=$x; x=0; }; secs=$(( d*86400 + 10#$x*3600 + 10#$y*60 + 10#$z )); fi
STOP=$(( secs > 3600 ? secs - 2400 : 0 ))
ST=Qwen3-4B; M4=$D/models/$ST; M14=$D/models/Qwen3-14B; YF=2.0
COMMON=(--data "$D/data/mimic4/dtk" --traces "$A/TR-008" --targets "$A/DT-000/targets_dtk" --split train)
MT="$A/DT-001/targets_mech_dtk"; REJ="$A/DT-000/eval/${ST}__base_traingen/generations"; S1="$A/DT-013/mcd_stage1/$ST"
echo "[$(stamp)] DT-013 $KIND seed $SEED on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)); commit $(git rev-parse --short HEAD); wall ${secs}s"
case "$KIND" in
  stage1_teacher|stage1_student)
    SIDE=${KIND#stage1_}; mkdir -p "$S1"
    [ -f "$S1/$SIDE.done" ] && { echo "[$(stamp)] STAGE1_DONE $SIDE (exists)"; exit 0; }
    if [ "$SIDE" = teacher ]; then MM=$M14; MY=4.0; else MM=$M4; MY=$YF; fi
    python scripts/dt013/mcd_stage1.py --side "$SIDE" --model "$MM" --student "$M4" --yarn-factor "$MY" --student-yarn "$YF" --thinking \
      "${COMMON[@]}" --mech-targets "$MT" --rejected-traces "$REJ" --out "$S1" --stop-after "$STOP"
    [ -f "$S1/$SIDE.done" ] && { echo "[$(stamp)] STAGE1_DONE $SIDE"; exit 0; }
    echo "[$(stamp)] STAGE1_INCOMPLETE $SIDE (resubmit this job; it resumes)"; exit 1 ;;
  cotkd_mcd)            RUN="${ST}__cotkd_mcd__s$SEED";            REF=${ST}__vanilla_bf16__s0; ARM=vanilla; POS=first512; R_=$REJ; EX=() ;;
  cotkd_mcd_lenmatched) RUN="${ST}__cotkd_mcd_lenmatched__s$SEED"; REF=${ST}__vanilla_bf16__s0; ARM=vanilla; POS=first512; R_=$REJ; EX=(--mcd-alpha-lenmatch 500) ;;
  mcd_events)           RUN="${ST}__mcd_events__s$SEED";           REF=${ST}__vanilla_bf16__s0; ARM=vanilla; POS=events;   R_="";   EX=() ;;
  mech_mcd)             RUN="${ST}__mech_mcd__s$SEED";             REF=${ST}__mech__s0;         ARM=mech;    POS=first512; R_=$REJ
                        EX=(--mech-targets "$MT" --student-head-sets "$A/HD-S-$ST/head_sets_contrast.json" --terms attn,inter
                            --lambda-p1 0.1 --lambda-p2 0.1 --write-norm znote --probe-mode answer) ;;
  *) echo "unknown KIND $KIND"; exit 2 ;;
esac
for f in teacher.done student.done; do [ -f "$S1/$f" ] || { echo "[$(stamp)] stage 1 not done ($S1/$f)"; exit 1; }; done
RS="$MISTILL_ROOT/runs/$RUN"; RW="$A/DT-001/runs/$RUN"; mkdir -p "$RS"
TRAIN=(--student "$M4" --teacher "$M14" "${COMMON[@]}" --arm "$ARM" --epochs 2 --lr 1e-5 --global-batch 8 --seed "$SEED" --kl-mode topk
       --thinking --bf16-params --yarn-factor "$YF" --student-devices 1 "${EX[@]}" --mcd-stage1 "$S1" --mcd-positions "$POS"
       ${R_:+--mcd-rejected-traces "$R_"})
if [ ! -f "$RW/done" ] && [ ! -f "$RS/done" ]; then
  if [ ! -f "$RS/checkpoint.pt" ]; then
    python scripts/dt013/train_mcd.py "${TRAIN[@]}" --out "$RS.cfgcheck" --stop-after "$STOP" --config-only > "$RS.cfgcheck.log" 2>&1
    python scripts/dt013/config_diff.py --ref "$A/DT-001/runs/$REF/config.json" --run "$RS.cfgcheck/config.json" || { echo "[$(stamp)] CONFIG DIFF REFUSED $RUN"; exit 3; }
  fi
  python scripts/dt013/train_mcd.py "${TRAIN[@]}" --out "$RS" --stop-after "$STOP"
  if [ ! -f "$RS/done" ]; then
    j=$(sbatch --parsable -J "$SLURM_JOB_NAME" -p "$SLURM_JOB_PARTITION" -t "$(squeue -h -j "$SLURM_JOB_ID" -o %l)" --export=ALL "$C/scripts/dt013/aicr_cell.sbatch")
    echo "[$(stamp)] TRAIN_RESUBMITTED $RUN as $j"; exit 0
  fi
fi
echo "[$(stamp)] TRAIN_DONE $RUN"
if [ ! -f "$RW/done" ]; then
  # /work was 94 % full at launch (69 GB free): the weights (final/, ~8 GB) stay on scratch behind a symlink, everything else is
  # copied. FINAL_TO_WORK=1 copies the weights too. Scratch purges at 30 days: copy or touch before then (PLAN §10).
  EXC=(--exclude checkpoint.pt --exclude checkpoint.pt.tmp --exclude /done); [ -n "${FINAL_TO_WORK:-}" ] || EXC+=(--exclude /final)
  mkdir -p "$RW" && rsync -a "${EXC[@]}" "$RS/" "$RW/" && { [ -n "${FINAL_TO_WORK:-}" ] || ln -sfn "$RS/final" "$RW/final"; } \
    && [ -f "$RW/final/config.json" ] && cp "$RS/done" "$RW/done" \
    && echo "[$(stamp)] COPIED $RW (final: $( [ -L "$RW/final" ] && echo "symlink to scratch" || echo copied))" || { echo "[$(stamp)] COPY FAILED $RW"; exit 1; }
fi
rm -f "$RS/checkpoint.pt"
if [ ! -f "$A/DT-001/eval/$RUN/metrics.json" ]; then
  EV="ALL,OUT_ROOT=DT-001,RUN_NAME=$RUN,MODEL_PATH=$RW/final,SRC_DATA=dtk,SRC_RUN=TR-008,SPLIT=test,THINKING=1,EVENT_MODE=char,YARN_FACTOR=$YF"
  e1=$(sbatch --parsable -A "$AICR_PROJECT" -p rtx-devel --exclude=a0009 -J "ev-$RUN" --export="$EV" "$C/slurm/dt_eval.sbatch")
  e2=$(sbatch --parsable -A "$AICR_PROJECT" -p rtx-devel --exclude=a0009 -J "ev-$RUN" --export="$EV" --dependency=afterany:$e1 "$C/slurm/dt_eval.sbatch")
  echo "[$(stamp)] EVAL_SUBMITTED $RUN $e1 $e2"
fi
if [ ! -s "$A/M6-$RUN/faithfulness2.json" ]; then
  c1=$(sbatch --parsable -A "$AICR_PROJECT" -p b200-batch --gres=gpu:1 -c 12 --mem=96G -t 24:00:00 -J "ch-$RUN" \
       --export="ALL,ARM=$RUN,STAGES=hds m4,LANES=3" "$C/slurm/dt001_s6_arm.sbatch")
  echo "[$(stamp)] CHAIN_SUBMITTED $RUN $c1"
fi
