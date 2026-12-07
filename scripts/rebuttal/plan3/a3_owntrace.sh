#!/bin/bash
# a3_owntrace.sh -- DT-003 A3 / A4: own-trace own-heads knock-in (the W3.5 read, Table 49) for arms whose test eval and own
# head sets exist, on a cluster (the Oct 9 form ran on a Lambda box: scripts/rebuttal/lambda/run_w35.sh).
#   CPU half  : scripts/own_trace_run.py builds artifacts/REBUTTAL/W3.5/own/<arm>/examples/<ex>/{trace.txt, record.json} from
#               DT-001/eval/<arm>/generations (the student's own traces; events with the student's tokenizer, char mode).
#   GPU half  : hd001_multilane.sbatch + hd001_knockin.sbatch on that run (--no-attr, bins 8,40, the arm's HD-S sets), then
#               hd001_knockin_readout.aicr.sbatch -> artifacts/M6own-<arm>/faithfulness2.json (WANT = the own run's notes).
# Content-gated and resumable; skips an arm whose eval or HD-S sets are missing (says so). Site-aware like dt001_s6_chain.sh.
#   source slurm/site-<aicr|explorer>.sh && ARMS="Qwen3-4B__mech_fp32_l0.01__s1" bash scripts/rebuttal/plan3/a3_owntrace.sh
#   CPU_ONLY=1 ... builds the own runs without submitting the GPU jobs; DRY=1 prints.
#   EVAL_SUFFIX=_test ARMS="Qwen3-4B__mech_fp32_l0.01__s0" ... for a sweep-named arm whose UNSUFFIXED eval dir is the VAL eval
#               (tier-1 / seeds >= 1: unsuffixed = test): the own run is built from eval/<arm>_test/generations, while the run,
#               checkpoint, head sets and M6own-<arm> keep the arm's name (added 12:25 ET Oct 15 for the selected s0 cell).
set -uo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"
D="$MISTILL_DURABLE"; cd "$MISTILL_ROOT/repo"
case "${MISTILL_SITE:-}" in
  explorer) P="${PART:-multigpu}"; GR="${GRES:-gpu:h200:1}"; X=""; CP="${CPU_PART:-short}"; SR="srun -p short -t 30 -c 4 --mem=16G" ;;
  *)        P="${PART:-rtx-devel}"; GR="${GRES:-gpu:1}"; X="--exclude=${EXCLUDE:-a0009}"; CP="${CPU_PART:-cpu}"; SR="srun -p cpu -t 30 -c 4 --mem=16G" ;;
esac
T="${T:-04:00:00}"; LANES="${LANES:-3}"; OWN="${OWN:-REBUTTAL/W3.5/own}"; EVAL_SUFFIX="${EVAL_SUFFIX:-}"
SB="sbatch --parsable -p $P --gres=$GR $X --time=$T --cpus-per-task=${CPUS:-12} --mem=${MEM:-96G}"
RO="sbatch --parsable -p $CP"
for A in ${ARMS:?set ARMS}; do
  ST=${A%%__*}; case "$ST" in Qwen3*) YF=2.0; EM=char; TOK=Qwen3-4B ;; *) YF=1.0; EM=token; TOK=SmolLM3-3B ;; esac
  EV="$D/artifacts/DT-001/eval/${A}${EVAL_SUFFIX}"; CK=""; for R in DT-001 DT-000; do [ -f "$D/artifacts/$R/runs/$A/final/config.json" ] && { CK="$D/artifacts/$R/runs/$A/final"; break; }; done
  SETS="$D/artifacts/HD-S-$A/head_sets_contrast.json"; RUN="$D/artifacts/$OWN/$A"; OUT="$D/artifacts/M6own-$A"
  if [ ! -f "$EV/metrics.json" ] || [ ! -d "$EV/generations" ]; then echo "SKIP $A: no test eval with generations at $EV"; continue; fi
  if [ -z "$CK" ]; then echo "SKIP $A: no checkpoint"; continue; fi
  # CPU half
  if [ ! -d "$RUN/examples" ] || [ "$(ls -d "$RUN"/examples/*/ 2>/dev/null | wc -l)" -eq 0 ]; then
    # own_trace_run.py writes <out>/<arm>/examples/... AND <out>/summary.json (one file for every arm of the call), so a
    # per-arm call into the shared `own/` would overwrite W3.5's 8-arm summary (it did once, 07:55 ET Oct 15; restored from
    # Explorer): build into a temporary parent, then move the arm dir in and keep its summary as own/summary_<arm>.json.
    TMPO="$D/artifacts/$OWN/_build_$A"; rm -rf "$TMPO"; mkdir -p "$TMPO/evalroot"
    ln -s "$EV" "$TMPO/evalroot/$A"     # own_trace_run.py reads <eval-root>/<arm>/generations; the link carries EVAL_SUFFIX
    echo "$A: building the own-trace run under $RUN (via $TMPO; generations from $EV)"
    [ -n "${DRY:-}" ] || { $SR bash -c "source '$D/envs/mistill/bin/activate'; PYTHONPATH=src python scripts/own_trace_run.py --eval-root '$TMPO/evalroot' --arms '$A' --tokenizer '$D/models/$TOK' --mode $EM --data '$D/data/mimic4/dtk' --out '$TMPO'" 2>&1 | grep -v "^srun:" | tail -4
      [ -d "$TMPO/$A/examples" ] && { rm -rf "$RUN"; mv "$TMPO/$A" "$RUN"; }
      [ -f "$TMPO/summary.json" ] && mv "$TMPO/summary.json" "$D/artifacts/$OWN/summary_$A.json"; rm -rf "$TMPO"; sync; sleep 3; }
  fi
  WANT=$(ls -d "$RUN"/examples/*/ 2>/dev/null | wc -l)
  [ "$WANT" -eq 0 ] && { sleep 10; WANT=$(ls -d "$RUN"/examples/*/ 2>/dev/null | wc -l); }   # NFS attribute cache right after a compute-node write
  echo "$A: own run has $WANT notes with traces (coverage of 150)"
  [ -n "${CPU_ONLY:-}" ] && continue
  if [ ! -f "$SETS" ]; then echo "WAIT $A: no own head sets yet ($SETS) -- the Explorer / AICR chain's HD-S must land first"; continue; fi
  if [ -s "$OUT/faithfulness2.json" ] && [ "$(ls "$OUT"/*/pass2.done 2>/dev/null | wc -l)" -ge "$WANT" ]; then echo "$A: own-trace M4 done"; continue; fi
  [ "$WANT" -gt 0 ] || { echo "SKIP $A: empty own run"; continue; }
  if [ -n "${DRY:-}" ]; then echo "DRY $A: multilane knock-in on $RUN -> $OUT (lanes $LANES, $P $GR, $T), readout WANT=$WANT"; continue; fi
  mkdir -p "$OUT"
  j=$(env OUT_NAME="M6own-$A" MODEL_NAME="$CK" YARN_FACTOR=$YF EVENT_MODE=$EM SRC_DATA=dtk SRC_RUN="$OWN/$A" SPLIT=test LIMIT=0 MODE=full \
        LANES=$LANES EXTRA_ARGS="--sets $SETS --no-attr --bins 8,40" BODY=slurm/hd001_knockin.sbatch $SB -J "m4own_$A" slurm/hd001_multilane.sbatch | cut -d';' -f1)
  r=$(OUT_NAME="M6own-$A" WANT=$WANT $RO --dependency=afterany:$j -J "m4ownr_$A" slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1)
  echo "$A: own-trace M4 $j -> readout $r ($WANT notes)"
done
