#!/bin/bash
# DT-013 cells on a Lambda box (PLAN/DT-013-MCD.md §10), in their own tree: $DT013_ROOT (default ~/dt013/mistill) holds repo/ (a git
# archive of the commit, SOURCE_REV), artifacts/, data/, models/ (Qwen3-14B: config + tokenizer only; the trainer reads its tokenizer)
# and envs/mistill (a link to the box's env, used read-only). Nothing outside that tree is written.
# CELLS run one after another on GPU; each: the box lock check, the config audit against its reference (refusal = stop), training.
# A cell whose run dir has `done` is skipped, and so is one marked $DT013_ROOT/skip/<run> (running elsewhere: no duplicate cells).
# Pull-back to AICR, evaluation and chains: scripts/dt013/lambda_pullback.sh on AICR.
#
#   GPU=0 CELLS="cotkd_mcd:0 cotkd_mcd_lenmatched:0" setsid nohup bash ~/dt013/mistill/repo/scripts/dt013/lambda_cell.sh \
#       > ~/dt013/mistill/logs/gpu0.log 2>&1 < /dev/null &
# Progress lines: CONFIG DIFF OK|REFUSED, TRAIN_START, TRAIN_DONE, TRAIN_FAILED, LOCK MISMATCH, SKIPPED.
set -uo pipefail
D="${DT013_ROOT:-$HOME/dt013/mistill}"; A=$D/artifacts; C=$D/repo; cd "$C" || exit 2
GPU="${GPU:?}"; CELLS="${CELLS:?}"
source "$D/envs/mistill/bin/activate"
export PYTHONPATH="$C/src:$C/scripts" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$D/logs"
stamp() { date -u +%H:%M:%S; }
LOCK="$A/DT-013/LOCK.json"
lock_ok () { [ -f "$LOCK" ] && python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
ST=Qwen3-4B; M4=$D/models/$ST; M14=$D/models/Qwen3-14B; YF=2.0
COMMON=(--data "$D/data/mimic4/dtk" --traces "$A/TR-008" --targets "$A/DT-000/targets_dtk" --split train)
MT="$A/DT-001/targets_mech_dtk"; REJ="$A/DT-000/eval/${ST}__base_traingen/generations"; S1="$A/DT-013/mcd_stage1/$ST"
for f in teacher.done student.done; do [ -f "$S1/$f" ] || { echo "[$(stamp)] stage 1 not staged ($S1/$f)"; exit 1; }; done
for cell in $CELLS; do
  KIND=${cell%%:*}; SEED=${cell##*:}
  case "$KIND" in
    cotkd_mcd)            RUN="${ST}__cotkd_mcd__s$SEED";            REF=${ST}__vanilla_bf16__s0; ARM=vanilla; POS=first512; R_=$REJ; EX=() ;;
    cotkd_mcd_lenmatched) RUN="${ST}__cotkd_mcd_lenmatched__s$SEED"; REF=${ST}__vanilla_bf16__s0; ARM=vanilla; POS=first512; R_=$REJ; EX=(--mcd-alpha-lenmatch 500) ;;
    mcd_events)           RUN="${ST}__mcd_events__s$SEED";           REF=${ST}__vanilla_bf16__s0; ARM=vanilla; POS=events;   R_="";   EX=() ;;
    mech_mcd)             RUN="${ST}__mech_mcd__s$SEED";             REF=${ST}__mech__s0;         ARM=mech;    POS=first512; R_=$REJ
                          EX=(--mech-targets "$MT" --student-head-sets "$A/HD-S-$ST/head_sets_contrast.json" --terms attn,inter
                              --lambda-p1 0.1 --lambda-p2 0.1 --write-norm znote --probe-mode answer) ;;
    *) echo "unknown KIND $KIND"; exit 2 ;;
  esac
  RS="$A/DT-001/runs/$RUN"
  [ -f "$RS/done" ] && { echo "[$(stamp)] TRAIN_DONE $RUN (exists)"; continue; }
  [ -e "$D/skip/$RUN" ] && { echo "[$(stamp)] SKIPPED $RUN (marked as running elsewhere)"; continue; }
  lock_ok
  TRAIN=(--student "$M4" --teacher "$M14" "${COMMON[@]}" --arm "$ARM" --epochs 2 --lr 1e-5 --global-batch 8 --seed "$SEED" --kl-mode topk
         --thinking --bf16-params --yarn-factor "$YF" --student-devices 1 "${EX[@]}" --mcd-stage1 "$S1" --mcd-positions "$POS"
         ${R_:+--mcd-rejected-traces "$R_"})
  if [ ! -f "$RS/checkpoint.pt" ]; then
    python scripts/dt013/train_mcd.py "${TRAIN[@]}" --out "$RS.cfgcheck" --config-only > "$D/logs/cfgcheck_$RUN.log" 2>&1
    python scripts/dt013/config_diff.py --ref "$A/DT-001/runs/$REF/config.json" --run "$RS.cfgcheck/config.json" || { echo "[$(stamp)] CONFIG DIFF REFUSED $RUN"; exit 3; }
  fi
  echo "[$(stamp)] TRAIN_START $RUN on GPU $GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU")); source $(cat SOURCE_REV 2>/dev/null)"
  python scripts/dt013/train_mcd.py "${TRAIN[@]}" --out "$RS" > "$D/logs/train_$RUN.log" 2>&1
  [ -f "$RS/done" ] && echo "[$(stamp)] TRAIN_DONE $RUN" || { echo "[$(stamp)] TRAIN_FAILED $RUN"; exit 1; }
done
