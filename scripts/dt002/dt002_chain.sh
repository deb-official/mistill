#!/bin/bash
# DT-002 Stage 3 (PLAN/DT-002-QWQ.md; copy of slurm/lambda_dt001_chain.sh with the second teacher's sources) on one x86 GPU --
# a rented box, or one Slurm allocation via scripts/dt002/dt002_s6_arm.sbatch: for each arm, HD-S on its own checkpoint if missing,
# then M4 pass 2 WITHOUT pass 1 (--no-attr), the read side (M2 / M3) and, for LOCUS_ARMS, the locus pass
# (M5) -- every read on ALL notes of SPLIT (150 test notes), LANES shards on the one GPU (the passes are
# interpreter-bound; 3 lanes of ~21 GB fill an 80 GB card). Every stage is skippable and resumable.
#
#   source slurm/site-lambda.sh
#   ARMS="Qwen3-4B__base Qwen3-4B__mech_qwq__s0 Qwen3-4B__vanilla_bf16_qwq__s0" STAGES="hds m4 m2m3" \
#     nohup bash scripts/dt002/dt002_chain.sh > ~/chain.log 2>&1 &
# Sources: HD-S on TR-009v (tr006k), M4 / M2M3 on TR-009's 150 test traces (dtk), checkpoints under DT-002/runs, the base
# pool HD-S-Qwen3-4B-qwq, cells M6q-<arm> (PLAN D5; donors = the next note's prompt + its QwQ trace).
#
# STAGES (default "hds m4 m2m3 m5") selects stages. PREFIX (default M6-: DT-001 §6's 150-note dirs, kept apart
# from DT-000's 20-note M4-<arm>/ cells) names the output dir artifacts/<PREFIX><arm>; LIMIT (default 0 = all) scopes the
# note list -- PREFIX=M4na- LIMIT=20 is the --no-attr equivalence gate against the DT-000 20-note cell.
# Progress lines: "STAGE_DONE <arm> <stage>" and "ARM_DONE <arm>" (the tracker greps them).
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-lambda.sh}"
D="$MISTILL_DURABLE"; cd "$MISTILL_ROOT/repo"
# lane logs: the site's slurmlogs dir (MISTILL_ROOT/slurmlogs on the clusters; MISTILL_DURABLE/slurmlogs on a box, where
# the two roots coincide). The first cluster submission wrote to $D/slurmlogs, which AICR does not have, and every lane
# died on the redirect in one second (2026-09-22 04:47).
LOGD="${MISTILL_ROOT:-$D}/slurmlogs"; mkdir -p "$LOGD"
LANES="${LANES:-3}"; PREFIX="${PREFIX:-M6q-}"; SPLIT="${SPLIT:-test}"; LIMIT="${LIMIT:-0}"; STAGES="${STAGES:-hds m4 m2m3 m5}"
# M4_BINS: the set bins pass 2 runs (user, 2026-09-22: 8,40 -- the two the table reads; k = 3 / 16 / 100 were 60% of the
# pass and never reported). Empty (M4_BINS="") keeps the script default of all five, which the equivalence gate needs.
M4_BINS="${M4_BINS-8,40}"
want_stage () { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
export SRC_DATA_HDS="${SRC_DATA_HDS:-tr006k}" SRC_RUN_HDS="${SRC_RUN_HDS:-TR-009v}"
# STOP_AFTER: 0 on a rented box (no wall); inside a Slurm allocation dt001_s6_arm.sbatch sets it from the wall
export STOP_AFTER="${STOP_AFTER:-0}" MISTILL_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
[ -f "$D/artifacts/${SRC_RUN_M4:-TR-009}/NORMALIZED.json" ] && [ -f "$D/artifacts/$SRC_RUN_HDS/NORMALIZED.json" ] || { echo "FATAL: TR-009 / TR-009v not normalized (PLAN D8)"; exit 1; }
n_split=$(awk -v s="$SPLIT" -F'"' '$0 ~ "\"split\": \""s"\"" {n++} END{print n+0}' "$D/data/mimic4/dtk/manifest.jsonl")
WANT=$n_split; [ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt "$WANT" ] && WANT=$LIMIT

stamp() { date -u +%H:%M:%S; }
run () {  # run <label> <body> ; env exported by the caller; LANES shards in parallel
  local label="$1" body="$2" rc=0 pids=() i
  echo "=== [$(stamp)] $label ($LANES lanes)"
  for i in $(seq 0 $((LANES - 1))); do
    SHARD="$i/$LANES" bash "$body" > "$LOGD/${label// /_}.lane$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || rc=$?; done
  [ $rc -eq 0 ] && echo "=== [$(stamp)] $label OK" || echo "=== [$(stamp)] $label FAILED rc=$rc (slurmlogs/${label// /_}.lane*.log)"
  return $rc
}
run1 () { local label="$1" body="$2" rc=0; echo "=== [$(stamp)] $label"; unset SHARD; bash "$body" > "$LOGD/${label// /_}.log" 2>&1; rc=$?
          [ $rc -eq 0 ] && echo "=== [$(stamp)] $label OK" || echo "=== [$(stamp)] $label FAILED rc=$rc"; return $rc; }
count () { ls "$1"/*/"$2" 2>/dev/null | wc -l; }

resolve () {  # sets CKPT, SETSDIR, YF, EM for an arm
  local A="$1" ST="${1%%__*}"
  case "$A" in
    *__base) CKPT="$D/models/$ST"; SETSDIR="$D/artifacts/HD-S-$ST-qwq" ;;
    *) SETSDIR="$D/artifacts/HD-S-$A"; CKPT=""
       for R in DT-002; do [ -f "$D/artifacts/$R/runs/$A/final/config.json" ] && { CKPT="$D/artifacts/$R/runs/$A/final"; break; }; done ;;
  esac
  case "$ST" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
}

for A in ${ARMS:?set ARMS}; do
  resolve "$A"
  [ -n "$CKPT" ] && [ -f "$CKPT/config.json" ] || { echo "SKIP $A (no checkpoint under DT-002/runs)"; continue; }
  SETS="$SETSDIR/head_sets_contrast.json"
  # ---- HD-S: the arm's own ranking, on the 100 val traces --------------------------------
  if [ ! -f "$SETS" ]; then
    mkdir -p "$SETSDIR"
    ( export OUT_NAME="$(basename "$SETSDIR")" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM \
             SRC_DATA="$SRC_DATA_HDS" SRC_RUN="$SRC_RUN_HDS" LIMIT=0 MODE=full; unset EXTRA_ARGS SPLIT
      run "HD-S $A attribution" slurm/hd001_attribute.sbatch && run1 "HD-S $A readout" slurm/hd001_readout.aicr.sbatch )
    [ -f "$SETS" ] || { echo "FAILED $A (no head sets after HD-S)"; continue; }
    echo "STAGE_DONE $A HD-S"
  fi
  OUT="$D/artifacts/$PREFIX$A"; mkdir -p "$OUT"
  export OUT_NAME="$PREFIX$A" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM SRC_DATA=dtk SRC_RUN="${SRC_RUN_M4:-TR-009}" SPLIT="$SPLIT" LIMIT="$LIMIT"
  # ---- M4: pass 2 without pass 1 ---------------------------------------------------------
  if want_stage m4 && [ "$(count "$OUT" pass2.done)" -lt "$WANT" ]; then
    ( export EXTRA_ARGS="--sets $SETS --no-attr${M4_BINS:+ --bins $M4_BINS}"; run "M4 $A knockin (bins ${M4_BINS:-all})" slurm/hd001_knockin.sbatch )
  fi
  if want_stage m4 && [ "$(count "$OUT" pass2.done)" -ge "$WANT" ]; then
    [ -s "$OUT/faithfulness2.json" ] || ( export WANT; run1 "M4 $A readout" slurm/hd001_knockin_readout.aicr.sbatch )
    [ -s "$OUT/faithfulness2.json" ] && echo "STAGE_DONE $A M4"
  elif want_stage m4; then echo "INCOMPLETE $A M4 $(count "$OUT" pass2.done)/$WANT"; fi
  # ---- M2 / M3: the read side ------------------------------------------------------------
  if want_stage m2m3 && [ "$(count "$OUT" read.done)" -lt "$WANT" ]; then
    ( export EXTRA_ARGS="--sets $SETS --split $SPLIT --no-attr"; run "M2M3 $A readside" slurm/hd001_readside.sbatch )
  fi
  if want_stage m2m3 && [ "$(count "$OUT" read.done)" -ge "$WANT" ]; then
    [ -s "$OUT/readside.json" ] || ( export WANT SETS; run1 "M2M3 $A readout" slurm/hd001_readside_readout.aicr.sbatch )
    [ -s "$OUT/readside.json" ] && echo "STAGE_DONE $A M2M3"
  elif want_stage m2m3; then echo "INCOMPLETE $A M2M3 $(count "$OUT" read.done)/$WANT"; fi
  # ---- M5: the locus pass, LOCUS_ARMS only -----------------------------------------------
  want_stage m5 && case " ${LOCUS_ARMS:-} " in *" $A "*)
    if [ "$(count "$OUT" locus.done)" -lt "$WANT" ]; then
      # the locus pass peaks at ~37 GB per lane on long notes (window attribution with grad): three lanes OOM on an
      # 80 GB card (boxes 1 and 2, 2026-09-22, one lane lost per pass); M5_LANES (default 2) caps it
      ( export EXTRA_ARGS="--sets $SETS --split $SPLIT --no-attr"; LANES="${M5_LANES:-2}" run "M5 $A locus" slurm/hd001_locus.sbatch )
    fi
    if [ "$(count "$OUT" locus.done)" -ge "$WANT" ]; then
      [ -s "$OUT/locus.json" ] || ( export EXTRA_ARGS="--sets $SETS"; run1 "M5 $A readout" slurm/hd001_locus_readout.aicr.sbatch )
      [ -s "$OUT/locus.json" ] && echo "STAGE_DONE $A M5"
    else echo "INCOMPLETE $A M5 $(count "$OUT" locus.done)/$WANT"; fi ;;
  esac
  echo "ARM_DONE $A"
done
echo "DT002_CHAIN_DONE $(stamp)"
