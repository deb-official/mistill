#!/bin/bash
# DT-014 locks (PLAN/DT-014-R2-RUNS.md §7). lock.py never rewrites an existing lock; each lock is written before the first output
# it covers, then copied into PLAN/locks/DT-014/ and committed.
#   on a box (after `source slurm/site-lambda.sh` and its STAGE_OK):  bash scripts/dt014/lock_dt014.sh A_Q | A_S | B_SEL
#   on AICR (srun -p cpu, MISTILL_DURABLE=/scratch/saharoy_d_neu/dt014/tree): bash scripts/dt014/lock_dt014.sh A_READ | D_READ | B_READ
#   on Explorer (MISTILL_DURABLE=/projects/MLIRLab/mistill/dt014/tree):     bash scripts/dt014/lock_dt014.sh D
set -euo pipefail
WHAT="${1:?A_Q|A_S|B_SEL|B_READ|A_READ|D_READ|D}"
D="${MISTILL_DURABLE:?}"; A=$D/artifacts; PY=$D/envs/mistill/bin/python
cd "${MISTILL_ROOT:-$D}/repo"
# what a cell runs or imports (training, evaluation, the own-heads chain), plus this plan
RUNCODE=$(ls PLAN/DT-014-R2-RUNS.md src/mistill/*.py scripts/train_student.py scripts/eval_student.py scripts/eval_mechanism.py \
  scripts/vllm_generate.py scripts/las_simulator.py scripts/attribute_heads.py scripts/knockin_bins.py scripts/read_attribution.py \
  scripts/dt014/*.sh scripts/dt014/*.py scripts/dt007/lock.py slurm/*.sh slurm/*.sbatch)
# what a read imports (no plan: the plan's run log keeps growing; the rules are in the readers' docstrings and §A.3/§B/§D)
READCODE="scripts/dt014/read_a.py scripts/dt014/read_b.py scripts/dt014/read_d.py scripts/dt014/select_b.py scripts/dt012/read_psi.py
 scripts/m4_paired.py scripts/read_mech.py scripts/boot_corpus_f1.py scripts/dt007/lock.py $(ls src/mistill/*.py)"
case "$WHAT" in
  A_Q|A_S) B=${WHAT#A_}; ST=$([ "$B" = Q ] && echo Qwen3-4B || echo SmolLM3-3B)
       CODE=$RUNCODE; IN="$A/DT-014/inputs_$B.sha256 $A/DT-001/targets_mech_dtk/mech_config.json $A/HD-S-$ST/head_sets_contrast.json
       $D/data/mimic4/dtk/manifest.jsonl $D/data/mimic4/tr006k/manifest.jsonl"
       RULE="PLAN/DT-014-R2-RUNS.md §A (+ amendment 1): the corrected seed-0 cell(s) on box $B" ;;
  B_SEL) CODE=$RUNCODE; IN="$A/DT-014/inputs_S.sha256 $D/data/mimic4/tr006k_V1/manifest.jsonl $D/data/mimic4/tr006k_V2/manifest.jsonl"
       for l in 0.001 0.003 0.01 0.03 0.1; do IN="$IN $A/DT-001/runs/SmolLM3-3B__mech_fp32_l${l}__s0/config.json"; done
       IN="$IN $A/DT-000/runs/SmolLM3-3B__vanilla__s0/config.json"
       RULE="PLAN/DT-014-R2-RUNS.md §B.2: B's selection inputs (hds, v1, v2, valev) and select_b.py" ;;
  B_READ) CODE=$READCODE; IN="$A/DT-014/B_SELECTION.json"
       RULE="PLAN/DT-014-R2-RUNS.md §B.3: the read of the pick named in B_SELECTION.json; written before B's test step" ;;
  A_READ) CODE=$READCODE; IN=""; RULE="PLAN/DT-014-R2-RUNS.md §A.3 (+ amendment 1): read_a.py, written before any A cell output" ;;
  D_READ) CODE=$READCODE; IN=""; RULE="PLAN/DT-014-R2-RUNS.md §D.3: read_d.py, written before any D output" ;;
  D)   CODE=$RUNCODE; IN=""
       for arm in opd distillm2; do f=$A/DT-000/runs/Qwen3-4B__${arm}__s0/final; IN="$IN $f/config.json $(ls $f/*.safetensors)"; done
       IN="$IN $D/data/mimic4/dtk/manifest.jsonl $D/data/mimic4/tr006k/manifest.jsonl"
       RULE="PLAN/DT-014-R2-RUNS.md §D.2: OPD and DistiLLM-2 s0 own-heads chains on Explorer" ;;
  *) echo "unknown lock $WHAT"; exit 2 ;;
esac
mkdir -p "$A/DT-014"
"$PY" scripts/dt007/lock.py write --out "$A/DT-014/LOCK_$WHAT.json" --repo . --rule "$RULE" --code $CODE ${IN:+--inputs $IN}
"$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print('LOCKED',sys.argv[1],d['created'],len(d['code_sha256']),'code',len(d['input_sha256']),'inputs')" "$A/DT-014/LOCK_$WHAT.json"
