#!/bin/bash
# DT-001 §6: M2 (region lift), M3 (near-miss loop-back) and M5 (locus distance) for trained
# arms -- the read side of mechanism recovery, on the student's OWN ranked heads.
#
# The key economy: both read_side.py and prose_locus.py are pass-2 passes that enumerate notes
# from the pass-1 `attr.npz` files in their --out directory, and artifacts/M4-<arm>/ ALREADY
# holds pass 1 for the 20 held-out TEST notes (it was built for M4). So we point them there and
# pass --sets at artifacts/HD-S-<arm>/head_sets_contrast.json, which was ranked on the 100 val
# traces. Heads are therefore selected on val and their behaviour measured on test, at no
# attribution cost, and the note set comes from pass 1 rather than from --limit (which on the
# dtk manifest, interleaved train/test, would have taken mostly TRAIN notes -- DT-000 §0.1(6)).
#
#   source slurm/site-aicr.sh && bash slurm/m2m3m5_chain.sh
#   ARMS="Qwen3-4B__vanilla__s0" LOCUS_ARMS="Qwen3-4B__vanilla__s0" bash slurm/m2m3m5_chain.sh
#
# Read the table afterwards with:
#   python scripts/read_mech.py --artifacts $MISTILL_DURABLE/artifacts --teacher .../HD-002 --markdown
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D="$MISTILL_DURABLE"
P="${PART:-rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=8"; LANES="${LANES:-2}"
export SRC_DATA="${SRC_DATA:-dtk}" SRC_RUN="${SRC_RUN:-TR-008}" MISTILL_COMMIT=$(git rev-parse --short HEAD)
DEFAULT_ARMS="Qwen3-4B__base Qwen3-4B__vanilla__s0 Qwen3-4B__feature_kd__s0 SmolLM3-3B__base SmolLM3-3B__vanilla__s0 SmolLM3-3B__feature_kd__s0"

# <student>__base is the undistilled student: its checkpoint is the model itself and its head
# sets live in HD-S-<student>; every other arm has a trained final/ and HD-S-<arm>.
resolve() {
  case "$1" in
    *__base) CKPT="$D/models/${1%__base}"; SETS="$D/artifacts/HD-S-${1%__base}/head_sets_contrast.json" ;;
    *)       CKPT="$D/artifacts/DT-000/runs/$1/final"; SETS="$D/artifacts/HD-S-$1/head_sets_contrast.json"
             [ -f "$D/artifacts/DT-001/runs/$1/final/config.json" ] && CKPT="$D/artifacts/DT-001/runs/$1/final" ;;   # DT-001 arms (mech, controls)
  esac
}

for A in ${ARMS:-$DEFAULT_ARMS}; do
  PASS1="$D/artifacts/M4-$A"                       # pass 1 on the test notes (built for M4)
  resolve "$A"
  n_attr=$(ls "$PASS1"/*/attr.npz 2>/dev/null | wc -l)
  # Gate on CONTENT, not on a directory existing: a pass-2 job pointed at an empty pass-1 dir
  # processes nothing and still writes a success-looking readout (DT-000 incident 2026-09-19).
  [ "$n_attr" -gt 0 ] || { echo "SKIP $A (no pass-1 attr.npz in M4-$A)"; continue; }
  [ -f "$SETS" ] || { echo "SKIP $A (no head sets at $SETS)"; continue; }
  [ -f "$CKPT/config.json" ] || { echo "SKIP $A (no checkpoint at $CKPT)"; continue; }
  case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  # FULL_TEST=1: read every test note, not only the 20 that carry a causal pass. attr.npz is
  # needed for one column of the readout, so the other 130 are fully measurable without it, and
  # 20 notes give the paired sign test only 25% power against a 0.65 win rate (LOGBOOK 2026-09-20).
  RS_ARGS="--sets $SETS"; want=$n_attr
  if [ -n "${FULL_TEST:-}" ]; then
    RS_ARGS="$RS_ARGS --split ${SPLIT:-test} --no-attr"
    want=$(awk -v s="${SPLIT:-test}" -F'"' '$0 ~ "\"split\": \""s"\"" {n++} END{print n+0}' "$D/data/mimic4/$SRC_DATA/manifest.jsonl")
  fi
  n_read=$(ls "$PASS1"/*/read.done 2>/dev/null | wc -l)
  if [ "$n_read" -ge "$want" ]; then
    # the pass is done; the readout may not be (it is cheap, so just resubmit it)
    if [ -s "$PASS1/readside.json" ]; then
      echo "SKIP $A (read side $n_read/$want, readside.json present)"
    else
      R=$(OUT_NAME="M4-$A" SETS="$SETS" WANT="$want" sbatch --parsable -p cpu -J "m2m3r_$A" slurm/hd001_readside_readout.aicr.sbatch | cut -d';' -f1)
      echo "$A: read side already $n_read/$want -> readout $R"
    fi
  else
    ids=""
    for i in $(seq 0 $((LANES - 1))); do
      j=$(OUT_NAME="M4-$A" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM \
          SHARD=$i/$LANES EXTRA_ARGS="$RS_ARGS" \
          sbatch -p $P $G --time="${T_RS:-02:00:00}" -J "m2m3_$A" --parsable slurm/hd001_readside.sbatch | cut -d';' -f1)
      ids="$ids:$j"
    done
    R=$(OUT_NAME="M4-$A" SETS="$SETS" WANT="$want" sbatch --parsable --dependency=afterany:${ids#:} -J "m2m3r_$A" slurm/hd001_readside_readout.aicr.sbatch | cut -d';' -f1)
    echo "$A: read side ${ids#:} -> readout $R  (M4-$A/readside.json, $want notes)"
  fi
done

# M5 is pre-registered for Base / Vanilla / Mech only (PLAN/DT-001 §6): the locus pass is the
# expensive one and the question it answers -- does the student decide before the letter, where
# the teacher does -- is a three-way comparison, not a per-arm sweep.
for A in ${LOCUS_ARMS:-}; do
  PASS1="$D/artifacts/M4-$A"
  resolve "$A"
  n_attr=$(ls "$PASS1"/*/attr.npz 2>/dev/null | wc -l)
  [ "$n_attr" -gt 0 ] && [ -f "$SETS" ] || { echo "SKIP $A locus (pass 1 $n_attr, sets $SETS)"; continue; }
  case "$A" in Qwen3*) YF=2.0; EM=char ;; *) YF=1.0; EM=token ;; esac
  n_loc=$(ls "$PASS1"/*/locus.done 2>/dev/null | wc -l)
  [ "$n_loc" -ge "$n_attr" ] && { echo "SKIP $A locus (already $n_loc/$n_attr)"; continue; }
  ids=""
  for i in $(seq 0 $((LANES - 1))); do
    j=$(OUT_NAME="M4-$A" MODEL_NAME="$CKPT" YARN_FACTOR=$YF EVENT_MODE=$EM \
        SHARD=$i/$LANES EXTRA_ARGS="--sets $SETS" \
        sbatch -p $P $G --time="${T_LOC:-04:00:00}" -J "m5_$A" --parsable slurm/hd001_locus.sbatch | cut -d';' -f1)
    ids="$ids:$j"
  done
  R=$(OUT_NAME="M4-$A" EXTRA_ARGS="--sets $SETS" sbatch --parsable --dependency=afterany:${ids#:} -J "m5r_$A" slurm/hd001_locus_readout.aicr.sbatch | cut -d';' -f1)
  echo "$A: locus ${ids#:} -> readout $R  (M4-$A/locus.json)"
done
