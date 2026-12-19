#!/bin/bash
# DT-015 run E (PLAN/DT-015-PLACEBO-R6.md §3) on one GPU of a box or a cluster node: one shard of one pass.
#   STEP=null  HD=HD-001|HD-002   scripts/dt015/null_top.py  -> $D/artifacts/DT-015/E_NULL/<HD>
#   STEP=knock HD=HD-001          scripts/dt015/knockin_e.py -> $D/artifacts/DT-015/E_<HD> (with --sets-tn when the
#                                 re-ranked sets exist: $D/artifacts/DT-015/E_NULL/HD-001_rerank/head_sets_contrast_topnull.json;
#                                 required unless SMOKE=1)
# The lock ($D/artifacts/DT-015/LOCK_E.json) is checked first unless SMOKE=1 (Stage-1 smokes: LIMIT notes into DT-015/smoke_e).
#   DT015_ROOT=~/dt015/mistill GPU=0 STEP=null HD=HD-001 SHARD=0/2 bash scripts/dt015/box_e.sh > logs/e_null_HD-001_0.log 2>&1
# Progress lines: E_DONE / E_FAILED, LOCK MISMATCH, INPUT_REFUSED.
set -uo pipefail
D="${DT015_ROOT:-$HOME/dt015/mistill}"; R="${DT015_REPO:-$D/repo}"; cd "$R" || exit 2   # AICR: DT015_REPO = the locked tree
GATE_HW="${GATE_HW:-box}"   # recorded in the log: aicr-rtx (STRICT gate applies) | box (CROSS-HARDWARE)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       PYTHONPATH="$R/src:$R/scripts${PYTHONPATH:+:$PYTHONPATH}"
STEP="${STEP:?}" HD="${HD:?}" GPU="${GPU:-0}" SHARD="${SHARD:-}" SMOKE="${SMOKE:-0}" LIMIT="${LIMIT:-0}"
PY="$D/envs/mistill/bin/python"; A="$D/artifacts"
stamp() { date -u +%H:%M:%SZ; }
refuse () { echo "[$(stamp)] INPUT_REFUSED $1"; exit 4; }
if [ "$SMOKE" != 1 ]; then
  "$PY" scripts/dt007/lock.py check --lock "$A/DT-015/LOCK_E.json" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }
  OUTR="$A/DT-015"
else
  OUTR="$A/DT-015/smoke_e"; [ "$LIMIT" -gt 0 ] || LIMIT=1
fi
case "$HD" in
  HD-001) DATA="$D/data/mimic4/tr006";  RUN="$A/TR-006" ;;
  HD-002) DATA="$D/data/mimic4/tr006k"; RUN="$A/TR-007" ;;
  *) echo "unknown HD $HD"; exit 2 ;;
esac
[ -f "$A/$HD/head_sets_contrast.json" ] || refuse "no stored $HD"
COMMON=(--model "$D/models/Qwen3-14B" --data "$DATA" --run-dir "$RUN" --stored "$A/$HD" --yarn-factor 4.0 --limit "$LIMIT" ${SHARD:+--shard "$SHARD"} ${STOP_AFTER:+--stop-after "$STOP_AFTER"})
echo "[$(stamp)] E $STEP $HD shard ${SHARD:-all} on GPU $GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU")); source $(cat SOURCE_REV 2>/dev/null); smoke $SMOKE; hardware $GATE_HW on $(hostname)"
case "$STEP" in
  null)  O="$OUTR/E_NULL/$HD"
         CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/dt015/null_top.py "${COMMON[@]}" --out "$O"; rc=$?
         done_marker=null_top.done ;;
  knock) [ "$HD" = HD-001 ] || refuse "the knock-in pass is HD-001's (Table 1)"
         TN="$A/DT-015/E_NULL/HD-001_rerank/head_sets_contrast_topnull.json"
         [ -f "$TN" ] || [ "$SMOKE" = 1 ] || refuse "no re-ranked sets $TN (run null + rerank first)"
         O="$OUTR/E_$HD"
         CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/dt015/knockin_e.py "${COMMON[@]}" --out "$O" $([ -f "$TN" ] && echo --sets-tn "$TN"); rc=$?
         done_marker=pass_e.done ;;
  *) echo "unknown STEP $STEP"; exit 2 ;;
esac
n=$(ls "$O"/*/"$done_marker" 2>/dev/null | wc -l)
if [ "$rc" = 0 ]; then echo "[$(stamp)] E_DONE $STEP $HD shard ${SHARD:-all}: $n notes marked in $O"; else echo "[$(stamp)] E_FAILED $STEP $HD rc $rc ($n marked)"; exit 1; fi
