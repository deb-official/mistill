#!/bin/bash
# DT-014 run B (PLAN/DT-014-R2-RUNS.md §B): the fp32 SmolLM3-3B lambda trade-off on the existing seed-0 cells.
# One ARM per call (a run name under DT-001/runs or DT-000/runs); STEPS picks what to do, each step skips on its own outputs:
#   hds    HD-S on the 100 validation traces (the DT-001 §6 chain's first stage; skipped when HD-S-<arm> exists)
#   v1     the V1 head sets: HDV1-<arm>/ = links to HD-S-<arm>'s 50 V1 examples, read by read_attribution.py --contrast (CPU)
#   v2     M4 pass 2 on the 50 V2 examples with the V1 sets (bins 8,40; --no-attr) into MV2-<arm>/
#   valev  the validation evaluation (tr006k / TR-007, val, M1 forced; as the grid cells') into DT-001/eval/<arm>_val
#   test   the test evaluation into DT-001/eval/<arm>_test, then M4 on the 150 test notes with the full HD-S sets (M6-<arm>)
# Selection (select_b.py) reads only hds/v1/v2/valev outputs; the test step's outputs are read only by read_b.py, after
# the selection file exists and is locked (PLAN §B.3).
#
#   MISTILL_DURABLE=<tree> MISTILL_ROOT=<root> ARM=SmolLM3-3B__mech_fp32_l0.01__s0 STEPS="hds v1 v2" LOCK=<lock> bash scripts/dt014/b_cells.sh
# Progress lines: STEP_DONE <arm> <step> / STEP_FAILED <arm> <step>, LOCK MISMATCH.
set -uo pipefail
: "${MISTILL_DURABLE:?}" "${MISTILL_ROOT:?}" "${ARM:?}" "${STEPS:?}"
D=$MISTILL_DURABLE; A=$D/artifacts; cd "$MISTILL_ROOT/repo"
PY=$D/envs/mistill/bin/python; L="$MISTILL_ROOT/slurmlogs"; mkdir -p "$L"
export STOP_AFTER="${STOP_AFTER:-0}" LANES="${LANES:-3}"
stamp() { date -u +%H:%M:%S; }
lock_ok () { [ -n "${NOLOCK:-}" ] && return 0
  "$PY" scripts/dt007/lock.py check --lock "${LOCK:?}" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
CKPT=""; for R in DT-001 DT-000; do [ -f "$A/$R/runs/$ARM/final/config.json" ] && { CKPT="$A/$R/runs/$ARM/final"; break; }; done
[ -n "$CKPT" ] || { echo "no checkpoint for $ARM"; exit 2; }
YF=1.0; EM=token                                       # SmolLM3-3B (the chain's resolve())
has () { case " $STEPS " in *" $1 "*) return 0;; *) return 1;; esac; }
n_in () { ls "$1"/*/"$2" 2>/dev/null | wc -l; }
lanes () {  # lanes <label> <body>: LANES shards of an sbatch body, in parallel (the chain's run())
  local label="$1" body="$2" rc=0 pids=() i
  for i in $(seq 0 $((LANES - 1))); do SHARD="$i/$LANES" bash "$body" > "$L/${label}.lane$i.log" 2>&1 & pids+=($!); done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || rc=$?; done; return $rc
}

if has hds; then
  if [ -f "$A/HD-S-$ARM/head_sets_contrast.json" ]; then echo "[$(stamp)] STEP_DONE $ARM hds (exists)"
  else lock_ok; ARMS="$ARM" STAGES="hds" bash slurm/lambda_dt001_chain.sh >> "$L/b_hds_$ARM.log" 2>&1
       [ -f "$A/HD-S-$ARM/head_sets_contrast.json" ] && echo "[$(stamp)] STEP_DONE $ARM hds" || { echo "[$(stamp)] STEP_FAILED $ARM hds"; exit 1; }
  fi
fi
if has v1; then
  O="$A/HDV1-$ARM"
  if [ -s "$O/head_sets_contrast.json" ]; then echo "[$(stamp)] STEP_DONE $ARM v1 (exists)"
  else
    lock_ok; mkdir -p "$O"
    while read -r ex; do ln -sfn "$A/HD-S-$ARM/$ex" "$O/$ex"; done < <("$PY" -c "import json,sys; [print(json.loads(l)['example_id']) for l in open(sys.argv[1]) if l.strip()]" "$D/data/mimic4/tr006k_V1/manifest.jsonl")
    have=$(n_in "$O" attr.npz)
    [ "$have" -eq 50 ] || { echo "[$(stamp)] STEP_FAILED $ARM v1 ($have/50 V1 examples attributed)"; exit 1; }
    "$PY" scripts/read_attribution.py --contrast --run-dir "$O" --out "$O/head_sets_contrast.json" > "$O/PHASE_TABLE.log" 2>&1
    [ -s "$O/head_sets_contrast.json" ] && echo "[$(stamp)] STEP_DONE $ARM v1" || { echo "[$(stamp)] STEP_FAILED $ARM v1"; exit 1; }
  fi
fi
if has v2; then
  O="$A/MV2-$ARM"; mkdir -p "$O"
  if [ "$(n_in "$O" pass2.done)" -ge 50 ]; then echo "[$(stamp)] STEP_DONE $ARM v2 (exists)"
  else
    lock_ok
    ( export OUT_NAME="MV2-$ARM" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM SRC_DATA=tr006k_V2 SRC_RUN=TR-007 SPLIT="" LIMIT=0 \
             EXTRA_ARGS="--sets $A/HDV1-$ARM/head_sets_contrast.json --no-attr --bins 8,40"
      lanes "b_v2_$ARM" slurm/hd001_knockin.sbatch )
    n=$(n_in "$O" pass2.done); [ "$n" -ge 50 ] && echo "[$(stamp)] STEP_DONE $ARM v2" || { echo "[$(stamp)] STEP_FAILED $ARM v2 ($n/50)"; exit 1; }
  fi
fi
ev () {  # ev <eval name> <data> <traces> <split> [force_m1] -- box_cell.sh's ev(), with THINKING as the grid cells
  local E="$A/DT-001/eval/$1"
  if [ -f "$E/metrics.json" ] && { [ "$4" != test ] || [ -f "$E/las.json" ]; } && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] STEP_DONE $ARM eval $1 (exists)"; return 0; fi
  lock_ok
  env SLURM_JOB_ID="${SLURM_JOB_ID:-box$$}" OUT_ROOT=DT-001 RUN_NAME="$1" MODEL_PATH="$CKPT" SRC_DATA="$2" SRC_RUN="$3" SPLIT="$4" \
      ${5:+FORCE_M1=1} THINKING=1 EVENT_MODE=$EM YARN_FACTOR=$YF bash slurm/dt_eval_body.sh >> "$L/eval_$1.log" 2>&1
  if grep -q "falling back to HF generate" "$L/eval_$1.log"; then echo "[$(stamp)] STEP_FAILED $ARM eval $1 (HF fallback)"; return 1; fi
  if [ -f "$E/metrics.json" ] && { [ "$4" != test ] || [ -f "$E/las.json" ]; } && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] STEP_DONE $ARM eval $1"; return 0; fi
  echo "[$(stamp)] STEP_FAILED $ARM eval $1 (outputs missing)"; return 1
}
if has valev; then ev "${ARM}_val" tr006k TR-007 val 1 || exit 1; fi
if has test; then
  ev "${ARM}_test" dtk TR-008 test || exit 1
  lock_ok; ARMS="$ARM" STAGES="hds m4" bash slurm/lambda_dt001_chain.sh >> "$L/b_test_$ARM.log" 2>&1
  grep -q "STAGE_DONE $ARM M4" "$L/b_test_$ARM.log" && echo "[$(stamp)] STEP_DONE $ARM test" || { echo "[$(stamp)] STEP_FAILED $ARM test"; exit 1; }
fi
