#!/bin/bash
# lambda_tr009.sh -- TR-009 (650 dtk notes) and TR-009v (100 tr006k notes) on a rented x86 box with N GPUs (PLAN/DT-002-QWQ.md
# Stage 1b; the Slurm form is tr009_vllm.sbatch). vLLM under envs/opd (tensor-parallel over the box's GPUs), then
# pack / normalize (D8) / read under envs/mistill. Stages, each skippable by its own content (generations are per
# example, so a restart resumes): smoke = the first 24 corpus notes + 2 validation notes (Stage 1a item 3; same seeds
# as the full run, the files ARE the first of TR-009 / TR-009v); gate = the first 50 corpus notes + the D3 readout
# (ESCALATE stops the chain with rc 3); corpus = all 650; val = all 100. Progress lines "STAGE_DONE <stage>" and
# "CHAIN_DONE" go to stdout (the laptop/AICR watchers grep them); the AICR pull loop brings artifacts/TR-009* back.
#
#   cd ~/mistill/repo && (setsid nohup bash scripts/dt002/lambda_tr009.sh > ~/mistill/logs/tr009_chain.log 2>&1 &)
#   STAGES="smoke" ... for the smoke alone; TP (default: GPU count), CHUNK (16).
set -uo pipefail
R="${MISTILL_DURABLE:-$HOME/mistill}"; cd "$R/repo"; source slurm/site-lambda.sh
TP="${TP:-$(nvidia-smi -L | wc -l)}"; CHUNK="${CHUNK:-16}"; STAGES="${STAGES:-smoke gate corpus val}"
want () { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
stamp () { date -u +%Y-%m-%dT%H:%M:%SZ; }
gen () {  # <run_id> <src_data> [limit] [shard]   (SHARD applies to the corpus / val stages only, never to the smoke or the D3 gate)
  ( source "$R/envs/opd/bin/activate"
    export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/inductor VLLM_CACHE_ROOT=/tmp/$USER/vllm
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
    python scripts/vllm_generate.py --model "$R/models/QwQ-32B" --data "$R/data/mimic4/$2" --split all --out "$R/artifacts/$1" \
      --max-new-tokens 16384 --yarn-factor 4.0 --seed 0 --tensor-parallel "$TP" --chunk "$CHUNK" ${3:+--limit "$3"} ${4:+--shard "$4"} )
}
pack () {  # <run_id> <src_data> <ref> <events_limit> <gate_first>
  ( source "$R/envs/mistill/bin/activate"
    python scripts/dt002/tr009_pack.py --data "$R/data/mimic4/$2" --run "$R/artifacts/$1" --model "$R/models/QwQ-32B" --run-id "$1" --max-new-tokens 16384 &&
    python scripts/dt002/tr009_normalize.py --run "$R/artifacts/$1" --tokenizer "$R/models/QwQ-32B" &&
    python scripts/dt002/tr009_read.py --run "$R/artifacts/$1" --data "$R/data/mimic4/$2" --reference "$R/artifacts/$3" \
      --model "$R/models/QwQ-32B-dt002" --events-limit "$4" --gate-first "$5" )
}
echo "=== [$(stamp)] tr009 chain on $(hostname): TP=$TP CHUNK=$CHUNK stages=[$STAGES] commit ${MISTILL_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || echo archive)}"
[ -d "$R/models/QwQ-32B-dt002" ] || bash scripts/dt002/make_model_dir.sh QwQ-32B QwQ-32B-dt002
if want smoke; then
  gen TR-009 dtk 24 && gen TR-009v tr006k 2 && pack TR-009 dtk TR-008 24 0 && pack TR-009v tr006k TR-007 2 0 && echo "=== [$(stamp)] STAGE_DONE smoke" || { echo "=== [$(stamp)] STAGE_FAILED smoke"; exit 1; }
fi
if want gate; then
  gen TR-009 dtk 50 && pack TR-009 dtk TR-008 50 50; rc=$?
  if [ $rc -eq 3 ]; then echo "=== [$(stamp)] GATE ESCALATE: projected n_train < 400 on the first 50 (PLAN D3) -- chain stopped"; exit 3; fi
  [ $rc -eq 0 ] && echo "=== [$(stamp)] STAGE_DONE gate" || { echo "=== [$(stamp)] STAGE_FAILED gate rc=$rc"; exit 1; }
fi
if want corpus; then
  gen TR-009 dtk "" "${SHARD:-}" && pack TR-009 dtk TR-008 50 50 && { [ -n "${SHARD:-}" ] || touch "$R/artifacts/TR-009/DONE"; } && echo "=== [$(stamp)] STAGE_DONE corpus${SHARD:+ (shard $SHARD)}" || { echo "=== [$(stamp)] STAGE_FAILED corpus"; exit 1; }
fi
if want val; then
  gen TR-009v tr006k "" "${SHARD:-}" && pack TR-009v tr006k TR-007 24 0 && { [ -n "${SHARD:-}" ] || touch "$R/artifacts/TR-009v/DONE"; } && echo "=== [$(stamp)] STAGE_DONE val${SHARD:+ (shard $SHARD)}" || { echo "=== [$(stamp)] STAGE_FAILED val"; exit 1; }
fi
echo "=== [$(stamp)] CHAIN_DONE"
