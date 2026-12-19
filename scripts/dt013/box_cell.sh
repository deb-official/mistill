#!/bin/bash
# DT-013 (PLAN/DT-013-MCD.md) on a rented box or an allocation, the DT-012 cell pattern: one KIND per call. Training cells are
# skipped when `done` exists, then (CHAIN=1) the unchanged own-heads chain (STAGES "hds m4", LANES 3) and the test evaluation run
# as in scripts/dt012/box_cell.sh. NOT YET LOCKED: the lock (scripts/dt013/lock_dt013.sh, to be written with the plan's lock)
# is checked before each stage once it exists.
#
#   GPUS=0 KIND=stage1_teacher bash scripts/dt013/box_cell.sh            # once per student (shared by every arm and seed)
#   GPUS=1 KIND=stage1_student bash scripts/dt013/box_cell.sh            # in parallel with the teacher side
#   GPUS=0 KIND=cotkd_mcd SEED=0 EVAL=test CHAIN=1 bash scripts/dt013/box_cell.sh
#
# KIND             run (artifacts/DT-001/runs/...)    recipe = reference cell's dumped config + the MCD flags
#   stage1_teacher  DT-013/mcd_stage1/$ST (teacher)   Qwen3-14B, YaRN x4, one pass: transcoders + layer-0 rows
#   stage1_student  DT-013/mcd_stage1/$ST (student)   the base student, one pass: transcoders
#   cotkd_mcd       ${ST}__cotkd_mcd__s$SEED          ${ST}__vanilla_bf16__s0 + MCD first512 (+ rejected half)   arm 1
#   mcd_events      ${ST}__mcd_events__s$SEED         ${ST}__vanilla_bf16__s0 + MCD at the P1/P2/P2C events       arm 2
#   mech_mcd        ${ST}__mech_mcd__s$SEED           ${ST}__mech__s0 (MISTILL) + MCD first512 (+ rejected)       arm 3
# ST (default Qwen3-4B; SmolLM3-3B only after its own smoke, PLAN §4.4). MCD_ALPHA overrides 1e5 only for the §5.3 fallback.
set -uo pipefail
source "$HOME/mistill/repo/slurm/site-lambda.sh"; D=$MISTILL_DURABLE; cd "$D/repo"
source "$D/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
KIND="${KIND:?}" GPUS="${GPUS:?}" SEED="${SEED:-0}" ST="${ST:-Qwen3-4B}" EVAL="${EVAL:-test}" CHAIN="${CHAIN:-1}"
L="$D/logs"; mkdir -p "$L"; S1="$D/artifacts/DT-013/mcd_stage1/$ST"; mkdir -p "$S1"
stamp() { date -u +%H:%M:%S; }
LOCK="$D/artifacts/DT-013/LOCK.json"
lock_ok () { [ -f "$LOCK" ] || { echo "[$(stamp)] no DT-013 lock yet: smoke mode"; return 0; }
             python scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
case "$ST" in Qwen3*) KL=topk; YF=2.0; TH=1; EM=char; REJ="$D/artifacts/DT-000/eval/${ST}__base_traingen/generations" ;;
              *)      KL=uld;  YF=1.0; TH=1; EM=token; REJ="" ;; esac
[ -n "$REJ" ] && [ ! -d "$REJ" ] && { echo "[$(stamp)] no base-student generations at $REJ: rejected half off"; REJ=""; }
COMMON=(--data "$D/data/mimic4/dtk" --traces "$D/artifacts/TR-008" --targets "$D/artifacts/DT-000/targets_dtk" --split train)
G0=${GPUS%%,*}
echo "[$(stamp)] DT-013 $KIND student $ST seed $SEED on GPUs $GPUS ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$G0")); commit $(git rev-parse --short HEAD)"
case "$KIND" in
  stage1_teacher|stage1_student)
    SIDE=${KIND#stage1_}
    [ -f "$S1/$SIDE.done" ] && { echo "[$(stamp)] STAGE1_DONE $SIDE (exists)"; exit 0; }
    lock_ok
    if [ "$SIDE" = teacher ]; then M="$D/models/Qwen3-14B"; MY=4.0; else M="$D/models/$ST"; MY=$YF; fi
    CUDA_VISIBLE_DEVICES="$G0" python scripts/dt013/mcd_stage1.py --side "$SIDE" --model "$M" --student "$D/models/$ST" \
      --yarn-factor "$MY" --student-yarn "$YF" ${TH:+--thinking} "${COMMON[@]}" --mech-targets "$D/artifacts/DT-001/targets_mech_dtk" \
      ${REJ:+--rejected-traces "$REJ"} --out "$S1" > "$L/dt013_stage1_${ST}_$SIDE.log" 2>&1
    [ -f "$S1/$SIDE.done" ] && echo "[$(stamp)] STAGE1_DONE $SIDE" || { echo "[$(stamp)] STAGE1_FAILED $SIDE"; tail -5 "$L/dt013_stage1_${ST}_$SIDE.log"; exit 1; }
    exit 0 ;;
  cotkd_mcd)  RUN="${ST}__cotkd_mcd__s$SEED";  ARM=vanilla; POS=first512; EX=() ;;
  mcd_events) RUN="${ST}__mcd_events__s$SEED"; ARM=vanilla; POS=events;   EX=(); REJ="" ;;
  mech_mcd)   RUN="${ST}__mech_mcd__s$SEED";   ARM=mech;    POS=first512
              EX=(--mech-targets "$D/artifacts/DT-001/targets_mech_dtk" --student-head-sets "$D/artifacts/HD-S-$ST/head_sets_contrast.json"
                  --terms attn,inter --lambda-p1 0.1 --lambda-p2 0.1 --write-norm znote --probe-mode answer) ;;
  *) echo "unknown KIND $KIND"; exit 2 ;;
esac
for f in teacher.done student.done; do [ -f "$S1/$f" ] || { echo "[$(stamp)] stage 1 not done ($S1/$f)"; exit 1; }; done
R="$D/artifacts/DT-001/runs/$RUN"; mkdir -p "$R"
if [ ! -f "$R/done" ]; then
  lock_ok
  CUDA_VISIBLE_DEVICES="$GPUS" python scripts/dt013/train_mcd.py --student "$D/models/$ST" --teacher "$D/models/Qwen3-14B" "${COMMON[@]}" \
    --arm "$ARM" --out "$R" --epochs 2 --lr 1e-5 --global-batch 8 --seed "$SEED" --kl-mode "$KL" ${TH:+--thinking} --bf16-params \
    --yarn-factor "$YF" --student-devices "$(echo "$GPUS" | tr ',' '\n' | wc -l)" "${EX[@]}" \
    --mcd-stage1 "$S1" --mcd-positions "$POS" ${REJ:+--mcd-rejected-traces "$REJ"} ${MCD_ALPHA:+--mcd-alpha "$MCD_ALPHA"} \
    > "$L/train_$RUN.log" 2>&1
  [ -f "$R/done" ] || { echo "[$(stamp)] TRAIN_FAILED $RUN"; tail -5 "$L/train_$RUN.log"; exit 1; }
fi
echo "[$(stamp)] TRAIN_DONE $RUN"
if [ "$EVAL" = test ]; then
  E="$D/artifacts/DT-001/eval/$RUN"
  if [ ! -f "$E/metrics.json" ]; then
    lock_ok
    env CUDA_VISIBLE_DEVICES="$G0" SLURM_JOB_ID="box$$" OUT_ROOT=DT-001 RUN_NAME="$RUN" MODEL_PATH="$R/final" SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test \
        ${TH:+THINKING=1} EVENT_MODE=$EM YARN_FACTOR=$YF STOP_AFTER=0 bash slurm/dt_eval_body.sh > "$L/eval_$RUN.log" 2>&1
    grep -q "falling back to HF generate" "$L/eval_$RUN.log" && { echo "[$(stamp)] EVAL_FAILED $RUN (HF fallback)"; exit 1; }
  fi
  [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ] && echo "[$(stamp)] EVAL_DONE $RUN" || echo "[$(stamp)] EVAL_FAILED $RUN"
fi
if [ "$CHAIN" = 1 ]; then
  lock_ok
  CUDA_VISIBLE_DEVICES="$G0" ARMS="$RUN" STAGES="hds m4" LANES=3 bash slurm/lambda_dt001_chain.sh > "$L/chain_$RUN.log" 2>&1
  grep -q "STAGE_DONE $RUN M4" "$L/chain_$RUN.log" && echo "[$(stamp)] CELL_DONE $RUN" || echo "[$(stamp)] CHAIN_FAILED $RUN"
fi
