#!/bin/bash
# DT-015 run C (PLAN/DT-015-PLACEBO-R6.md §2) on a rented box: one cell = its training (skipped if `done` exists), its test
# evaluation, and (CHAIN=1) its own-heads chain (STAGES "hds m4", LANES 3, as every reference cell). Modelled on
# scripts/dt012/box_cell_t.sh (which DT-012's lock hashes; not edited). The DT-015 lock is checked before each stage, unless
# SMOKE=1 (the Stage-1 smokes run before any lock: few examples, OUT_ROOT DT-015/smoke_train, no eval, no chain).
#
# Own tree: $DT015_ROOT (default ~/dt015/mistill: repo/ = a git archive of branch dt015 with SOURCE_REV; artifacts/, data/,
# models/, hf_home/, logs/; envs/mistill = a link to the box's env, read-only).
#   GPUS=0 ARM_C=placebo SEED=0 setsid nohup bash ~/dt015/mistill/repo/scripts/dt015/box_cell_c.sh > ~/dt015/mistill/logs/cell_<run>.log 2>&1 < /dev/null &
#
# ARM_C   run                                           trainer                          targets
#   placebo SmolLM3-3B__mech_placebo_bf16_l0.1__s<SEED>  scripts/dt015/train_placebo.py   DT-015/targets_mech_dtk_placebo (check PASS)
#   attn    SmolLM3-3B__mech_attn__s<SEED>                scripts/train_student.py         DT-001/targets_mech_dtk (the stored set)
# Both: --terms attn, λ_p1 = λ_p2 = 0.1, bf16 params, the recipe of SmolLM3-3B__mech_attn__s0 (whose dumped config.json is the
# reference: after training, the new config must equal it in every key except seed / out / started / terms / mech_targets /
# the wrapper markers, else CONFIG_MISMATCH and the cell stops before evaluation).
# Progress lines: TRAIN_DONE / TRAIN_FAILED, CONFIG_MISMATCH, EVAL_DONE / EVAL_FAILED, CELL_DONE / CHAIN_FAILED, LOCK MISMATCH,
# INPUT_REFUSED.
set -uo pipefail
D="${DT015_ROOT:-$HOME/dt015/mistill}"; cd "$D/repo" || exit 2
export MISTILL_DURABLE="$D" MISTILL_ROOT="$D" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$D/repo/src:$D/repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
ARM_C="${ARM_C:?}" SEED="${SEED:?}" GPUS="${GPUS:?}" SMOKE="${SMOKE:-0}" CHAIN="${CHAIN:-1}" EVAL="${EVAL:-test}"
ST=SmolLM3-3B; LAM=0.1; KL=uld; YF=1.0; EM=token
L="$D/logs"; mkdir -p "$L" "$D/hf_home"; LOCK="$D/artifacts/DT-015/LOCK_C.json"
PY="$D/envs/mistill/bin/python"
stamp() { date -u +%H:%M:%SZ; }
lock_ok () { [ "$SMOKE" = 1 ] && return 0; "$PY" scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
refuse () { echo "[$(stamp)] INPUT_REFUSED $1"; exit 4; }
REFRUN="$D/artifacts/DT-001/runs/${ST}__mech_attn__s0/config.json"
[ -f "$REFRUN" ] || refuse "no reference config $REFRUN"
case "$ARM_C" in
  placebo) RUN="${ST}__mech_placebo_bf16_l${LAM}__s${SEED}"; TRAIN=scripts/dt015/train_placebo.py
           MECH_TGT="$D/artifacts/DT-015/targets_mech_dtk_placebo"
           if [ "$SMOKE" != 1 ]; then
             V=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" "$D/artifacts/DT-015/placebo_check.json" 2>/dev/null)
             [ "$V" = PASS ] || refuse "placebo check verdict '$V'"
             V=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" "$D/artifacts/DT-015/placebo_match.json" 2>/dev/null)
             [ "$V" = PASS ] || refuse "placebo match (amendment 3) verdict '$V'"
           fi ;;
  attn)    RUN="${ST}__mech_attn__s${SEED}"; TRAIN=scripts/train_student.py; MECH_TGT="$D/artifacts/DT-001/targets_mech_dtk"
           # s0 exists (trained 2026-09-21): staged with its done file, never retrained; its evaluation exists on AICR (EVAL=none)
           [ "$SEED" = 0 ] && [ "$SMOKE" != 1 ] && [ ! -f "$D/artifacts/DT-001/runs/$RUN/done" ] && refuse "attn s0 must be staged, not retrained" ;;
  *) echo "unknown ARM_C $ARM_C"; exit 2 ;;
esac
n_tgt=$(ls "$MECH_TGT"/*.mech.pt 2>/dev/null | wc -l)
[ "$SMOKE" = 1 ] || [ "$n_tgt" -eq 493 ] || refuse "$n_tgt of 493 targets in $MECH_TGT"
OR=DT-001; LIM=""; EP=2
if [ "$SMOKE" = 1 ]; then OR=DT-015/smoke_train; LIM="${SMOKE_LIMIT:-16}"; EP=1; CHAIN=0; fi
R="$D/artifacts/$OR/runs/$RUN"; mkdir -p "$R"
G0=${GPUS%%,*}
echo "[$(stamp)] $RUN ($ARM_C) seed $SEED on GPU $GPUS ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$G0")); targets $MECH_TGT ($n_tgt); source $(cat SOURCE_REV 2>/dev/null); smoke $SMOKE"
if [ ! -f "$R/done" ]; then
  lock_ok
  # dt_train_body.sh's command, with the trainer as a parameter (dt_train_body.sh hard-codes train_student.py)
  ( set -e; source "$D/envs/mistill/bin/activate"
    CUDA_VISIBLE_DEVICES="$GPUS" python "$TRAIN" --student "$D/models/$ST" --teacher "$D/models/Qwen3-14B" \
      --data "$D/data/mimic4/dtk" --traces "$D/artifacts/TR-008" --targets "$D/artifacts/DT-000/targets_dtk" --split train \
      --arm mech --out "$R" --epochs "$EP" --lr 1e-5 --global-batch 8 --seed "$SEED" --kl-mode "$KL" --thinking --bf16-params \
      --yarn-factor "$YF" --teacher-yarn 4.0 --student-devices 1 ${LIM:+--limit "$LIM"} \
      --mech-targets "$MECH_TGT" --student-head-sets "$D/artifacts/HD-S-$ST/head_sets_contrast.json" --stop-after 0 \
      --terms attn --write-norm znote --probe-mode answer --lambda-p1 "$LAM" --lambda-p2 "$LAM" ${LIM:+--log-every 1} ) > "$L/train_$RUN.log" 2>&1
  [ -f "$R/done" ] || { echo "[$(stamp)] TRAIN_FAILED $RUN (no done; tail of $L/train_$RUN.log:)"; tail -5 "$L/train_$RUN.log"; exit 1; }
fi
echo "[$(stamp)] TRAIN_DONE $RUN $(cat "$R/done")"
"$PY" - "$REFRUN" "$R/config.json" "$SMOKE" <<'EOF' || { echo "[$(stamp)] CONFIG_MISMATCH $RUN"; exit 5; }
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); smoke = sys.argv[3] == "1"
# stop_after: s0 recorded 13500 s and still ran all 124 steps; the steps are checked instead (read_c.py VALIDITY)
skip = {"seed", "out", "started", "mech_targets", "torch", "dt015_placebo_wrapper", "dt015_placebo_set", "stop_after"}
if smoke:
    skip |= {"epochs", "limit", "n_examples", "example_ids", "n_pairs", "n_skipped", "n_attn", "log_every"}
# keys the September code did not record: allowed only at the value that reproduces the September behaviour
NEW_OK = {"event_weight": 1.0, "pool_file": "", "pool_source": "hd", "task": "icd"}
NEW_ANY = {"pool_seed_effective", "pools"}   # records of what ran (the seed; the student pools from the same head sets)
norm = lambda v: "/".join(v.rstrip("/").split("/")[-2:]) if isinstance(v, str) and v.startswith("/") else v   # roots differ by machine
diff = []
for k in sorted(set(a) | set(b)):
    if k in skip:
        continue
    if k not in a and k in b:
        if k in NEW_ANY or (k in NEW_OK and b[k] == NEW_OK[k]):
            continue
    if norm(a.get(k)) != norm(b.get(k)):
        diff.append(k)
print("config keys differing from mech_attn__s0:", diff)
sys.exit(1 if diff else 0)
EOF
[ "$SMOKE" = 1 ] && { echo "[$(stamp)] CELL_DONE $RUN (smoke)"; exit 0; }
ev () {
  local E="$D/artifacts/DT-001/eval/$1"
  if [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $1 (exists)"; return 0; fi
  lock_ok
  env CUDA_VISIBLE_DEVICES="$G0" SLURM_JOB_ID="box$$" OUT_ROOT=DT-001 RUN_NAME="$1" MODEL_PATH="$R/final" SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test \
      THINKING=1 EVENT_MODE=$EM YARN_FACTOR=$YF STOP_AFTER=0 bash slurm/dt_eval_body.sh > "$L/eval_$1.log" 2>&1
  if grep -q "falling back to HF generate" "$L/eval_$1.log"; then echo "[$(stamp)] EVAL_FAILED $1 (HF fallback in the log)"; return 1; fi
  if [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $1"; return 0; fi
  echo "[$(stamp)] EVAL_FAILED $1 (outputs missing)"; tail -5 "$L/eval_$1.log"; return 1
}
if [ "$EVAL" = test ]; then ev "$RUN" || exit 1; else echo "[$(stamp)] EVAL skipped ($EVAL)"; fi
if [ "$CHAIN" = 1 ]; then
  lock_ok
  CUDA_VISIBLE_DEVICES="$G0" ARMS="$RUN" STAGES="hds m4" LANES="${LANES:-3}" bash slurm/lambda_dt001_chain.sh > "$L/chain_$RUN.log" 2>&1
  if grep -q "ARM_DONE $RUN" "$L/chain_$RUN.log" && grep -q "STAGE_DONE $RUN M4" "$L/chain_$RUN.log"; then echo "[$(stamp)] CELL_DONE $RUN"
  else echo "[$(stamp)] CHAIN_FAILED $RUN"; grep -E "FAILED|INCOMPLETE|SKIP" "$L/chain_$RUN.log" | tail -5; fi
else
  echo "[$(stamp)] CELL_DONE $RUN (no chain)"
fi
