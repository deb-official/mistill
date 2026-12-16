#!/bin/bash
# DT-012 Part T (PLAN/DT-012-T.md) on a rented box: one cell = its training (skipped if `done` exists), then its evaluation and,
# when CHAIN=1, its own-heads chain (STAGES "hds m4", LANES 3, as every reference cell). A COPY of scripts/dt012/box_cell.sh
# (which DT-012's lock hashes and which is not edited) with the student, the precision, lambda and the seed as parameters and
# the MISTILL recipe's --mech-targets (or, for RandHeads-L, its student pool) replaced. The Part T lock is checked before
# each stage.
#
# Own tree (the boxes are shared): everything is read and written under $DT012T_ROOT (default ~/dt012t/mistill: repo/ = a git
# archive of the branch, SOURCE_REV; artifacts/, data/, models/, hf_home/, logs/; envs/mistill and envs/opd = links to the box's
# envs, used read-only). The site file is NOT sourced (it hard-codes ~/mistill); its exports are set here on the own root.
#   GPUS=0 VARIANT=teven ST=SmolLM3-3B PREC=bf16 LAM=0.1 SEED=0 REF=SmolLM3-3B__mech__s0 EVAL=test CHAIN=1 \
#     setsid nohup bash ~/dt012t/mistill/repo/scripts/dt012/box_cell_t.sh > ~/dt012t/mistill/logs/cell_<run>.log 2>&1 < /dev/null &
#
# VARIANT   what replaces the MISTILL recipe's input                                   (PLAN/DT-012-T.md §1)
#   teven     --mech-targets DT-012/targets_mech_dtk_teven         (CPU-built; guard PASS required)
#   tshuf     --mech-targets DT-012/targets_mech_dtk_tshuf         (CPU-built; window rows = the stored ones; guard PASS)
#   tconst    --mech-targets DT-012/targets_mech_dtk_tconst        (CPU-built; R3's region mass + constant c; guard PASS)
#   tattn     --mech-targets DT-012/targets_mech_dtk_tattn_sp      (teacher pass, full scope, spliced; guard PASS)
#   tequal    --mech-targets DT-012/targets_mech_dtk_tequal_sp     (teacher pass, full scope, spliced; guard REPORTED)
#   tattnA / tequalA   the attention-scope sets (..._attn_sp), if the author adds them (PLAN/DT-012-T.md OPEN 6)
#   randl     the ranked targets; --heads random --pool-file DT-012/pools/<ST>_<LM>.json (RandHeads-L, built before training)
# ST: SmolLM3-3B | Qwen3-4B.  PREC: bf16 (--bf16-params, one GPU) | fp32 (fp32 master weights; GPUS names two cards).
# LAM: lambda_P1 = lambda_P2 = the matched MISTILL arm's; REF names that arm, and its dumped config.json must carry the same
#   lambda, terms and precision (checked before training; a mismatch stops the cell).
# OUT_ROOT_T: the artifacts dir of the run (default DT-001; the step-5 training smokes use DT-012/smoke_train, PLAN §5 item 5).
# EVAL: test (the 150 test notes into eval/<run>) | none.  LM: the RandHeads-L pool's name (default lm0 = pool seed 0).
# LANES: the chain's note shards on the one GPU (default 3, as the reference cells; a sharding of the same notes, results
#   unchanged; 6 on a 180 GB B200).
# Progress lines for the watcher: TRAIN_DONE / TRAIN_FAILED, EVAL_DONE / EVAL_FAILED, CELL_DONE / CHAIN_FAILED, LOCK MISMATCH,
# INPUT_REFUSED.
set -uo pipefail
D="${DT012T_ROOT:-$HOME/dt012t/mistill}"; cd "$D/repo" || exit 2
export MISTILL_DURABLE="$D" MISTILL_ROOT="$D" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$D/repo/src:$D/repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$D/hf_home" "$D/slurmlogs"
VARIANT="${VARIANT:?}" ST="${ST:?}" PREC="${PREC:?}" LAM="${LAM:?}" SEED="${SEED:?}" GPUS="${GPUS:?}" REF="${REF:?}"
EVAL="${EVAL:-test}" CHAIN="${CHAIN:-1}" LM="${LM:-lm0}"
L="$D/logs"; mkdir -p "$L"; LOCK="$D/artifacts/DT-012/LOCK_T.json"; T="$D/artifacts/DT-012"
stamp() { date -u +%H:%M:%S; }
lock_ok () { "$D/envs/mistill/bin/python" scripts/dt007/lock.py check --lock "$LOCK" --repo . > /dev/null || { echo "[$(stamp)] LOCK MISMATCH: stopping"; exit 3; }; }
refuse () { echo "[$(stamp)] INPUT_REFUSED $1"; exit 4; }
MISTILL_ARGS="--write-norm znote --probe-mode answer"
case "$ST" in
  SmolLM3-3B) KL=uld;  YF=1.0; EM=token ;;
  Qwen3-4B)   KL=topk; YF=2.0; EM=char ;;
  *) echo "unknown ST $ST"; exit 2 ;;
esac
case "$PREC" in bf16) BF=1 ;; fp32) BF="" ;; *) echo "unknown PREC $PREC"; exit 2 ;; esac
MECH_TGT="$D/artifacts/DT-001/targets_mech_dtk"; HEADS=""; GUARD=""
case "$VARIANT" in
  teven)   MECH_TGT="$T/targets_mech_dtk_teven";        GUARD="$T/divergence_teven.json" ;;
  tshuf)   MECH_TGT="$T/targets_mech_dtk_tshuf";        GUARD="$T/divergence_tshuf.json" ;;
  tconst)  MECH_TGT="$T/targets_mech_dtk_tconst";       GUARD="$T/divergence_tconst.json" ;;
  tattn)   MECH_TGT="$T/targets_mech_dtk_tattn_sp";     GUARD="$T/divergence_tattn.json" ;;
  tattnA)  MECH_TGT="$T/targets_mech_dtk_tattn_attn_sp"; GUARD="$T/divergence_tattnA.json" ;;
  tequal)  MECH_TGT="$T/targets_mech_dtk_tequal_sp";    GUARD="$T/divergence_tequal.json" ;;
  tequalA) MECH_TGT="$T/targets_mech_dtk_tequal_attn_sp"; GUARD="$T/divergence_tequalA.json" ;;
  randl)   POOL="$T/pools/${ST}_${LM}.json"; [ -f "$POOL" ] || refuse "no RandHeads-L pool $POOL"
           HEADS="--heads random --pool-file $POOL" ;;
  *) echo "unknown VARIANT $VARIANT"; exit 2 ;;
esac
TAG="t${VARIANT}"; [ "$VARIANT" = randl ] && TAG="randl_${LM}"
RUN="${ST}__mech_${TAG}_${PREC}_l${LAM}__s${SEED}"
NDEV=$(echo "$GPUS" | tr ',' '\n' | wc -l); G0=${GPUS%%,*}
[ "$PREC" = fp32 ] && [ "$NDEV" -lt 2 ] && refuse "fp32 needs two GPUs (GPUS=$GPUS)"
OR="${OUT_ROOT_T:-DT-001}"; R="$D/artifacts/$OR/runs/$RUN"
# the inputs: the full set (DT-009's rule: no partial set trains a student), its config, the guard's verdict
n_tgt=$(ls "$MECH_TGT"/*.mech.pt 2>/dev/null | wc -l)
[ "$n_tgt" -eq 493 ] || refuse "$n_tgt of 493 targets in $MECH_TGT"
[ -f "$MECH_TGT/mech_config.json" ] || refuse "no mech_config.json in $MECH_TGT"
if [ -n "$GUARD" ]; then
  V=$("$D/envs/mistill/bin/python" -c "import json,sys;print(json.load(open(sys.argv[1]))['dt012_t_guard']['verdict'])" "$GUARD" 2>/dev/null)
  case "$VARIANT:$V" in tequal*:REPORTED|*:PASS) ;; *) refuse "guard verdict '$V' in $GUARD" ;; esac
fi
# the matched MISTILL arm: same lambda, terms and precision (the λ of the comparison is the reference's, not a new choice)
RC="$D/artifacts/DT-001/runs/$REF/config.json"
[ -f "$RC" ] || refuse "no reference config $RC"
"$D/envs/mistill/bin/python" - "$RC" "$LAM" "$PREC" <<'EOF' || refuse "the reference $REF does not match lambda $LAM / $PREC / terms attn,inter"
import json, sys
c = json.load(open(sys.argv[1])); lam = float(sys.argv[2]); bf = sys.argv[3] == "bf16"
ok = (abs(c["lambda_p1"] - lam) < 1e-12 and abs(c["lambda_p2"] - lam) < 1e-12 and bool(c.get("bf16_params")) == bf
      and c.get("terms") == "attn,inter" and c.get("arm") == "mech" and c.get("heads", "hd") == "hd")
sys.exit(0 if ok else 1)
EOF
# the generation probe as the reference ran it (Qwen3-4B__mech__s0 and SmolLM3-3B__mech__s0: 0 = off)
PE=$("$D/envs/mistill/bin/python" -c "import json,sys;print(int(json.load(open(sys.argv[1])).get('probe_every') or 0))" "$RC")
PROBE=""; [ "$PE" -gt 0 ] && PROBE="--probe-every $PE"
echo "[$(stamp)] $RUN variant $VARIANT, $ST $PREC, lambda $LAM (= $REF), seed $SEED on GPUs $GPUS ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$G0")); targets $MECH_TGT ($n_tgt); source $(cat SOURCE_REV 2>/dev/null)"
if [ ! -f "$R/done" ]; then
  lock_ok
  env CUDA_VISIBLE_DEVICES="$GPUS" OUT_ROOT="$OR" RUN_NAME="$RUN" STUDENT="$ST" ARM=mech SEED="$SEED" THINKING=1 KL_MODE=$KL YARN_FACTOR=$YF LIMIT="" \
      MECH_TARGETS="$MECH_TGT" STUDENT_HEAD_SETS="$D/artifacts/HD-S-$ST/head_sets_contrast.json" \
      EPOCHS=2 GLOBAL_BATCH=8 ${BF:+BF16_PARAMS=1} STOP_AFTER=0 STUDENT_DEVICES="$NDEV" \
      EXTRA_ARGS="--terms attn,inter $MISTILL_ARGS --lambda-p1 $LAM --lambda-p2 $LAM $PROBE $HEADS" \
      bash slurm/dt_train_body.sh > "$L/train_$RUN.log" 2>&1
  [ -f "$R/done" ] || { echo "[$(stamp)] TRAIN_FAILED $RUN (no done; tail of $L/train_$RUN.log:)"; tail -5 "$L/train_$RUN.log"; exit 1; }
fi
echo "[$(stamp)] TRAIN_DONE $RUN"
ev () {  # ev <eval name> <data> <traces run> <split>
  local E="$D/artifacts/DT-001/eval/$1"
  if [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $1 (exists)"; return 0; fi
  lock_ok
  env CUDA_VISIBLE_DEVICES="$G0" SLURM_JOB_ID="box$$" OUT_ROOT=DT-001 RUN_NAME="$1" MODEL_PATH="$R/final" SRC_DATA="$2" SRC_RUN="$3" SPLIT="$4" \
      THINKING=1 EVENT_MODE=$EM YARN_FACTOR=$YF STOP_AFTER=0 bash slurm/dt_eval_body.sh > "$L/eval_$1.log" 2>&1
  # rule 37 / 65: accept an evaluation by its outputs and its backend, never by its exit code
  if grep -q "falling back to HF generate" "$L/eval_$1.log"; then echo "[$(stamp)] EVAL_FAILED $1 (HF fallback in the log)"; return 1; fi
  if [ -f "$E/metrics.json" ] && [ -f "$E/las.json" ] && [ -f "$E/mechanism.json" ]; then echo "[$(stamp)] EVAL_DONE $1"; return 0; fi
  echo "[$(stamp)] EVAL_FAILED $1 (outputs missing)"; tail -5 "$L/eval_$1.log"; return 1
}
case "$EVAL" in
  test) ev "$RUN" dtk TR-008 test ;;
  none) ;;
  *) echo "unknown EVAL $EVAL"; exit 2 ;;
esac
if [ "$CHAIN" = 1 ]; then
  lock_ok
  CUDA_VISIBLE_DEVICES="$G0" ARMS="$RUN" STAGES="hds m4" LANES="${LANES:-3}" bash slurm/lambda_dt001_chain.sh > "$L/chain_$RUN.log" 2>&1
  if grep -q "ARM_DONE $RUN" "$L/chain_$RUN.log" && grep -q "STAGE_DONE $RUN M4" "$L/chain_$RUN.log"; then echo "[$(stamp)] CELL_DONE $RUN"
  else echo "[$(stamp)] CHAIN_FAILED $RUN"; grep -E "FAILED|INCOMPLETE|SKIP" "$L/chain_$RUN.log" | tail -5; fi
else
  echo "[$(stamp)] CELL_DONE $RUN (no chain)"
fi
