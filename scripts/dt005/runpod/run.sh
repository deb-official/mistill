#!/bin/bash
# DT-005 pilot on a rented H200 pod (Runpod; the user's 2026-10-28 choice: 3 training + 1 evaluation pod). Runs the LOCKED chain
# (scripts/dt005/pilot_chain.sbatch, with bash as its header allows) for one run, then the LOCKED evaluation (pilot_eval.sbatch) of
# that run; with EVAL_ONLY="<run> ..." it evaluates finished runs instead. Paths as on Explorer (${EXPLORER_DURABLE} ->
# /workspace/mistill); 8 CPU threads as Explorer's --cpus-per-task=8 (the pod shows the host's 96-192 CPUs under a 12-24 vCPU quota).
# Status lines -> /workspace/mistill/logs/pilot_status.
#   ARM=mech SEED=1 SEG=1445 nohup bash /workspace/run.sh > /dev/null 2>&1 &
#   EVAL_ONLY=Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s1 nohup bash /workspace/run.sh > /dev/null 2>&1 &
set -uo pipefail
export MISTILL_DURABLE=${EXPLORER_DURABLE} MISTILL_ROOT=${EXPLORER_DURABLE} CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
L=/workspace/mistill/logs; ST=$L/pilot_status; mkdir -p "$L"; cd ${EXPLORER_DURABLE}/repo || exit 1
say() { echo "$* $(date -Is)" >> "$ST"; }
if [ -z "${EVAL_ONLY:-}" ]; then
  case "${ARM:?}" in mech) RUN="Qwen3-4B__mech_bcb_l0.01__s${SEED:?}" ;; randheads) RUN="Qwen3-4B__mech_bcb_randheads_pool0_l0.01__s${SEED:?}" ;;
    *) say "BAD_ARM $ARM"; exit 2 ;; esac
  say "CHAIN_START $RUN SEG=${SEG:?}"
  ARM=$ARM SEED=$SEED SET=train2k SEG=$SEG bash scripts/dt005/pilot_chain.sbatch >> "$L/pilot_chain_$RUN.log" 2>&1; rc=$?
  say "CHAIN_RC $RUN $rc"; [ $rc -eq 0 ] || exit $rc
  RUNS=$RUN
else RUNS=$EVAL_ONLY; fi
for r in $RUNS; do
  say "EVAL_START $r"; RUN=$r bash scripts/dt005/pilot_eval.sbatch >> "$L/pilot_eval_$r.log" 2>&1; say "EVAL_RC $r $?"
done
say "ALL_DONE"
