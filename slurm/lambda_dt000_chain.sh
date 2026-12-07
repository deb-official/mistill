#!/bin/bash
# The remaining DT-000 GPU work on a single Lambda GH200, in dependency order. One GPU, so
# everything is sequential and unsharded (SHARD unset = all notes). Every stage is skippable
# and resumable, so re-running after a disconnect or a teardown costs only what is unfinished.
#
#   source slurm/site-lambda.sh && nohup bash slurm/lambda_dt000_chain.sh > ~/chain.log 2>&1 &
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-lambda.sh}"
D="$MISTILL_DURABLE"; cd "$MISTILL_ROOT/repo"
m4_done () {  # a faithfulness2.json alone is NOT done: pass 2 writes one even when it saw 0 notes
  local d="$D/artifacts/$1"
  [ -f "$d/faithfulness2.json" ] || return 1
  # the note count lives at j["P1"]["n_notes"] -- there is no top-level "n"
  python3 -c "import json,sys; j=json.load(open('$d/faithfulness2.json')); sys.exit(0 if max((j.get(k,{}).get('n_notes',0) for k in ('P1','P2','P2C')), default=0) > 0 else 1)" 2>/dev/null
}
# These passes are PYTHON-bound, not GPU-bound: measured on this box, one process pegs a core
# at ~94% while the GPU idles at 0% between short bursts (~20% duty cycle), and a note costs
# ~8 min against ~2 GPU-min on an AICR RTX -- the GH200's ARM cores are slower per-core and the
# per-event loop is interpreter work. So run LANES shards concurrently on the one GPU: it soaks
# up the idle GPU and the idle cores. Each shard holds ~21 GB, so 4 fit the 96 GB card.
LANES="${LANES:-3}"
# STUDENTS splits the work across boxes: each rented GPU takes one student's arms, so the two
# never touch the same artefact directory and the results merge by plain rsync.
# Work assignment across rented boxes. ONLY is exact tags ("Qwen3-4B__base",
# "SmolLM3-3B__vanilla__s0") for arm-level balancing; STUDENTS is the coarse fallback.
STUDENTS="${STUDENTS:-Qwen3-4B SmolLM3-3B}"
ONLY="${ONLY:-}"
wanted () {
  if [ -n "$ONLY" ]; then case " $ONLY " in *" $1 "*) return 0;; *) return 1;; esac; fi
  case " $STUDENTS " in *" ${1%%__*} "*) return 0;; *) return 1;; esac
}
run () {  # run <label> <sbatch-body> ; env already exported by the caller
  local label="$1" body="$2" rc=0 pids=() i
  echo "=== [$(date -u +%H:%M:%S)] $label  (${LANES} lanes)"
  for i in $(seq 0 $((LANES - 1))); do
    SHARD="$i/$LANES" bash "$body" > "$D/slurmlogs/${label// /_}.lane$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || rc=$?; done
  [ $rc -eq 0 ] && echo "=== [$(date -u +%H:%M:%S)] $label OK" \
                || echo "=== [$(date -u +%H:%M:%S)] $label FAILED rc=$rc (see slurmlogs/${label// /_}.lane*.log)"
  return $rc
}
run1 () {  # single-process stages (readouts aggregate; sharding them makes no sense)
  local label="$1" body="$2" rc=0
  echo "=== [$(date -u +%H:%M:%S)] $label"
  unset SHARD; bash "$body"; rc=$?
  [ $rc -eq 0 ] && echo "=== [$(date -u +%H:%M:%S)] $label OK" \
                || echo "=== [$(date -u +%H:%M:%S)] $label FAILED rc=$rc"
  return $rc
}
# --- M4 on the base students (head sets already exist) -----------------------------------
for ST in Qwen3-4B SmolLM3-3B; do
  wanted "${ST}__base" || continue
  case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  export OUT_NAME="M4-${ST}__base" MODEL_NAME="$D/models/$ST" YARN_FACTOR=$YF EVENT_MODE=$EM \
         SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT=20 STOP_AFTER=0 \
         EXTRA_ARGS="--sets $D/artifacts/HD-S-$ST/head_sets_contrast.json"
  m4_done "$OUT_NAME" && { echo "skip $OUT_NAME (done)"; continue; }
  mkdir -p "$D/artifacts/$OUT_NAME"
  # pass 1 first: knockin_bins.py is pass 2 and enumerates notes from pass-1 attr.npz in --out.
  ( export MODE=full EXTRA_ARGS=""; run "$OUT_NAME pass1" slurm/hd001_attribute.sbatch )
  run "$OUT_NAME knockin" slurm/hd001_knockin.sbatch
  run1 "$OUT_NAME readout" slurm/hd001_knockin_readout.aicr.sbatch
done
# --- student-side head sets on the trained arms ------------------------------------------
for A in Qwen3-4B__vanilla__s0 Qwen3-4B__feature_kd__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__feature_kd__s0; do
  wanted "$A" || continue
  CK="$D/artifacts/DT-000/runs/$A/final"; [ -f "$CK/config.json" ] || { echo "skip $A (no ckpt)"; continue; }
  case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  export OUT_NAME="HD-S-$A" MODEL_NAME="$CK" YARN_FACTOR=$YF EVENT_MODE=$EM \
         SRC_DATA=tr006k SRC_RUN=TR-007 LIMIT=0 STOP_AFTER=0 MODE=full; unset EXTRA_ARGS SHARD SPLIT
  [ -f "$D/artifacts/$OUT_NAME/head_sets_contrast.json" ] && { echo "skip $OUT_NAME"; continue; }
  mkdir -p "$D/artifacts/$OUT_NAME"
  run "$OUT_NAME attribution" slurm/hd001_attribute.sbatch
  run1 "$OUT_NAME readout"     slurm/hd001_readout.aicr.sbatch
done
# --- M4 on the distilled arms (needs the head sets above) ---------------------------------
for A in Qwen3-4B__vanilla__s0 Qwen3-4B__feature_kd__s0 SmolLM3-3B__vanilla__s0 SmolLM3-3B__feature_kd__s0; do
  wanted "$A" || continue
  CK="$D/artifacts/DT-000/runs/$A/final"; SETS="$D/artifacts/HD-S-$A/head_sets_contrast.json"
  [ -f "$CK/config.json" ] && [ -f "$SETS" ] || { echo "skip M4-$A (missing ckpt or sets)"; continue; }
  case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  export OUT_NAME="M4-$A" MODEL_NAME="$CK" YARN_FACTOR=$YF EVENT_MODE=$EM \
         SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT=20 STOP_AFTER=0 EXTRA_ARGS="--sets $SETS"
  m4_done "$OUT_NAME" && { echo "skip $OUT_NAME (done)"; continue; }
  mkdir -p "$D/artifacts/$OUT_NAME"
  ( export MODE=full EXTRA_ARGS=""; run "$OUT_NAME pass1" slurm/hd001_attribute.sbatch )
  run "$OUT_NAME knockin" slurm/hd001_knockin.sbatch
  run1 "$OUT_NAME readout" slurm/hd001_knockin_readout.aicr.sbatch
done
echo "LAMBDA_DT000_CHAIN_DONE $(date -u +%H:%M:%S)"
