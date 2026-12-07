#!/bin/bash
# DT-006 Stage 1c on AICR: the paper's own-heads chain for a Stage 1c arm, Stage 1b's bodies, flags and readers:
#   HD-S (slurm/hd001_attribute.sbatch, MODE=full, the 100 characterization traces tr006k / TR-007) -> readout
#   -> M4 knock-in (slurm/hd001_knockin.sbatch, --no-attr --bins 8,40, the 150 test notes dtk / TR-008) -> readout (WANT=150).
# ARMS entries: <cand>__base = the untrained model in models/<cand> (THE GATE), or a trained cell artifacts/DT-001/runs/<cell>/final
# (needs its done marker). Lanes are separate one-GPU jobs; every body resumes per note. Writes HD-S-<arm>/ and M6-<arm>/.
# Pre-registration: stamp reviews/results/DT-006-8B-otherfamily.md; lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json.
#   source slurm/site-aicr.sh && ARMS="Llama-3.1-8B-Instruct__base" bash scripts/dt006/stage1c_aicr_ownheads.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; cd "$D/repo"; source scripts/dt006/stage1c_cands.sh
export MISTILL_COMMIT=$(git rev-parse --short HEAD)
P="${PART:-rtx-devel,rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=8 --mem=96G"; T="${T_JOB:-04:00:00}"
LANES_HDS="${LANES_HDS:-2}"; LANES_M4="${LANES_M4:-3}"; A="$D/artifacts"
jid () { cut -d';' -f1; }
for X in ${ARMS:?set ARMS}; do
  CAND="${X%%__*}"; s1c_flags "$CAND"
  case "$X" in
    *__base) MP="$D/models/$CAND"; SETS="$A/HD-S-$CAND" ;;
    *) MP="$A/DT-001/runs/$X/final"; SETS="$A/HD-S-$X"
       [ -f "$A/DT-001/runs/$X/done" ] || { echo "$X: no done marker -- skipped"; continue; } ;;
  esac
  [ -f "$MP/config.json" ] || { echo "$X: no model at $MP -- skipped"; continue; }
  dep=""
  if [ ! -f "$SETS/head_sets_contrast.json" ]; then
    mkdir -p "$SETS"; ids=""
    for i in $(seq 0 $((LANES_HDS - 1))); do
      j=$(env SRC_DATA=tr006k SRC_RUN=TR-007 MODE=full LIMIT=0 OUT_NAME="$(basename "$SETS")" MODEL_NAME="$MP" YARN_FACTOR=$YF EVENT_MODE=$EM \
            SHARD=$i/$LANES_HDS STOP_AFTER=13200 EXTRA_ARGS="" sbatch --parsable -p $P $G --time=$T -J "s1chds_$X" slurm/hd001_attribute.sbatch | jid)
      ids="$ids:$j"
    done
    r=$(env OUT_NAME="$(basename "$SETS")" SRC_DATA=tr006k sbatch --parsable --dependency=afterany:${ids#:} -J "s1chdsr_$X" slurm/hd001_readout.aicr.sbatch | jid)
    dep="--dependency=afterok:$r"; echo "$X: HD-S ${ids#:} -> readout $r"
  fi
  OUT="M6-$X"; mkdir -p "$A/$OUT"; m=""
  for i in $(seq 0 $((LANES_M4 - 1))); do
    j=$(env SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT=0 OUT_NAME="$OUT" MODEL_NAME="$MP" YARN_FACTOR=$YF EVENT_MODE=$EM SHARD=$i/$LANES_M4 STOP_AFTER=13200 \
          EXTRA_ARGS="--sets $SETS/head_sets_contrast.json --no-attr --bins 8,40" sbatch --parsable -p $P $G --time=$T $dep -J "s1cm4_$X" slurm/hd001_knockin.sbatch | jid)
    m="$m:$j"
  done
  rr=$(env OUT_NAME="$OUT" WANT=150 sbatch --parsable --dependency=afterany:${m#:} -J "s1cm4r_$X" slurm/hd001_knockin_readout.aicr.sbatch | jid)
  echo "$X: M4 ${m#:} -> readout $rr   (YaRN $YF, events $EM, $P; commit $MISTILL_COMMIT; $(date -Is))"
done
