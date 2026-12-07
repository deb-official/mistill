#!/bin/bash
# DT-006 Stage 1c, lock amendments 11 / 15: the untrained base's own-heads knock-in RE-RUN on AICR's RTX Pro 6000 for a candidate whose gate ran on
# another host (C3 DeepSeek-R1-Distill-Llama-8B: Explorer H200) -- for the LEVELS comparison only, on the hardware of its trained arms' chains; the
# gate's decision stands as read. stage1c_aicr_ownheads.sh's M4 stage verbatim for <cand>__base (models/<cand>, the gate's head sets
# HD-S-<cand>/head_sets_contrast.json, dtk / TR-008 test 150 notes, --no-attr --bins 8,40, YaRN / events from stage1c_cands.sh, 6 lanes) except the
# output name M6-<cand>__base_aicr, so it never collides with the gate's M6-<cand>__base on the gate's host.
#   source slurm/site-aicr.sh && CAND=DeepSeek-R1-Distill-Llama-8B bash scripts/dt006/stage1c_aicr_base_rerun.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; cd "$D/repo"; source scripts/dt006/stage1c_cands.sh
export MISTILL_COMMIT=$(git rev-parse --short HEAD); A="$D/artifacts"
: "${CAND:?set CAND}"; s1c_flags "$CAND"
P="${PART:-rtx-devel,rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=8 --mem=96G"; T="${T_JOB:-02:00:00}"; LANES="${LANES_M4:-6}"
MP="$D/models/$CAND"; SETS="$A/HD-S-$CAND"; OUT="M6-${CAND}__base_aicr"
[ -f "$MP/config.json" ] && [ -f "$MP/.download_ok" ] && [ -f "$SETS/head_sets_contrast.json" ] || { echo "model or the gate's head sets missing -- refusing"; exit 1; }
[ -s "$A/$OUT/faithfulness2.json" ] && { echo "$OUT already read out -- nothing to do"; exit 0; }
mkdir -p "$A/$OUT"; m=""
for i in $(seq 0 $((LANES - 1))); do
  j=$(env SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT=0 OUT_NAME="$OUT" MODEL_NAME="$MP" YARN_FACTOR=$YF EVENT_MODE=$EM SHARD=$i/$LANES STOP_AFTER=13200 \
        EXTRA_ARGS="--sets $SETS/head_sets_contrast.json --no-attr --bins 8,40" sbatch --parsable -p $P $G --time=$T -J "s1cm4_${CAND}__base_aicr" slurm/hd001_knockin.sbatch | cut -d';' -f1)
  m="$m:$j"
done
rr=$(env OUT_NAME="$OUT" WANT=150 sbatch --parsable --dependency=afterany:${m#:} -J "s1cm4r_${CAND}__base_aicr" slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1)
echo "$OUT: M4 ${m#:} -> readout $rr   (YaRN $YF, events $EM, $P; commit $MISTILL_COMMIT; $(date -Is))"
