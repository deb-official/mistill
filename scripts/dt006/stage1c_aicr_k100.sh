#!/bin/bash
# DT-006 Stage 1c, lock amendment 12 -- EXPLORATORY, descriptive (chosen after the k = 40 read; outcome (A) unaffected): C1 Llama's
# own-heads knock-in at k = 100. Question: is the trained arms' deficit below the untrained model at k = 40 (medians MISTILL(0.03) 0.410,
# CoT-KD 0.397, untrained 0.445) a spread of the contrastive decision over more heads? stage1c_aicr_ownheads.sh's M4 stage verbatim (the
# same bodies, dtk / TR-008 test 150 notes, each model's own head sets, YaRN 1.0, token events, AICR RTX Pro 6000) except --bins 100 and
# the output prefix M6k100- (the locked M6- cells are never touched); jobs at --nice so the seed-1 chain and C3's AICR work go first.
#   submit: source slurm/site-aicr.sh && bash scripts/dt006/stage1c_aicr_k100.sh
#   read:   source slurm/site-aicr.sh && READ=1 srun -p cpu -c 4 --mem=16G -t 00:30:00 bash scripts/dt006/stage1c_aicr_k100.sh > <out>.md
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-aicr.sh}"; cd "$D/repo"; source scripts/dt006/stage1c_cands.sh
export MISTILL_COMMIT=$(git rev-parse --short HEAD); A="$D/artifacts"
CAND=Llama-3.1-8B-Instruct; s1c_flags "$CAND"; PFX="${PFX:-M6k100-}"; K="${K:-100}"   # PFX=M6- K=40 READ=1 = the end-to-end test on the locked cells
BASE="${CAND}__base"; COT="${CAND}__vanilla_bf16__s0"; MECH="${CAND}__mech_l0.03__s0"
if [ -n "${READ:-}" ]; then
  source "$D/envs/mistill/bin/activate"
  echo "# DT-006 Stage 1c — $CAND own-heads knock-in at k = $K, cells $PFX (EXPLORATORY, lock amendment 12; $(date '+%F %T %Z'), host $(hostname), job ${SLURM_JOB_ID:-none}, repo $MISTILL_COMMIT)"
  echo; echo "Guards:"
  for X in $BASE $COT $MECH; do
    np=$(ls $A/$PFX$X/*/pass2.done 2>/dev/null | wc -l); fj=$(ls $A/$PFX$X/faithfulness2.json 2>/dev/null | wc -l)
    echo "  $PFX$X: knock-in notes $np / 150, readout $fj"; [ "$np" = 150 ] && [ "$fj" = 1 ] || { echo "NOT COMPLETE: $X"; exit 3; }
  done
  run () { echo; echo "\`$*\`"; echo; "$@"; }
  echo; echo "## k = $K, P2C (the question): MISTILL − CoT-KD, MISTILL − untrained, CoT-KD − untrained, each pair on its own (note-clustered)"
  for p in $MECH:$COT $MECH:$BASE $COT:$BASE; do run python scripts/m4_paired.py --artifacts $A --prefix $PFX --kind P2C --k $K --min-range 1.0 --cluster-notes --markdown --pairs $p; done
  echo; echo "## for comparison: the same trained − untrained pairs at k = 40 from the locked M6- cells"
  for p in $MECH:$BASE $COT:$BASE; do run python scripts/m4_paired.py --artifacts $A --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes --markdown --pairs $p; done
  echo; echo "## descriptive: P1 and P2 at k = $K"
  for kd in P1 P2; do for p in $MECH:$COT $MECH:$BASE $COT:$BASE; do run python scripts/m4_paired.py --artifacts $A --prefix $PFX --kind $kd --k $K --min-range 1.0 --cluster-notes --markdown --pairs $p; done; done
  exit 0
fi
P="${PART:-rtx-devel,rtx-batch}"; G="--gres=gpu:1 --cpus-per-task=8 --mem=96G"; T="${T_JOB:-02:00:00}"; LANES="${LANES_M4:-6}"; NICE="${NICE:-200}"
for X in $BASE $COT $MECH; do
  case "$X" in *__base) MP="$D/models/$CAND"; SETS="$A/HD-S-$CAND" ;; *) MP="$A/DT-001/runs/$X/final"; SETS="$A/HD-S-$X" ;; esac
  [ -f "$MP/config.json" ] && [ -f "$SETS/head_sets_contrast.json" ] || { echo "$X: model or head sets missing -- refusing"; exit 1; }
  OUT="$PFX$X"; [ -s "$A/$OUT/faithfulness2.json" ] && { echo "$X: $OUT already read out -- skipped"; continue; }
  mkdir -p "$A/$OUT"; m=""
  for i in $(seq 0 $((LANES - 1))); do
    j=$(env SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT=0 OUT_NAME="$OUT" MODEL_NAME="$MP" YARN_FACTOR=$YF EVENT_MODE=$EM SHARD=$i/$LANES STOP_AFTER=13200 \
          EXTRA_ARGS="--sets $SETS/head_sets_contrast.json --no-attr --bins $K" sbatch --parsable -p $P $G --time=$T --nice=$NICE -J "s1ck100_$X" slurm/hd001_knockin.sbatch | cut -d';' -f1)
    m="$m:$j"
  done
  rr=$(env OUT_NAME="$OUT" WANT=150 sbatch --parsable --nice=$NICE --dependency=afterany:${m#:} -J "s1ck100r_$X" slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1)
  echo "$X: k100 M4 ${m#:} -> readout $rr   (nice $NICE, $P; commit $MISTILL_COMMIT; $(date -Is))"
done
