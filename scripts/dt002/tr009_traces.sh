#!/bin/bash
# tr009_traces.sh <smoke|gate|corpus|val> -- submits the TR-009 / TR-009v vLLM trace jobs (scripts/dt002/tr009_vllm.sbatch)
# on the current cluster (source slurm/site-<host>.sh first). smoke = the first 24 corpus notes (Stage 1a item 3; they ARE
# the first 24 of TR-009, same seeds), gate = the first 50 (the D3 cap gate), corpus = all 650, val = the 100 tr006k notes
# (TR-009v, events against TR-007). On a rented box run the same python chain by hand (PLAN §6.2; the sbatch body shows
# the arguments) -- the HF shards (slurm/tr006_mimic_traces.sbatch, MODEL_NAME=QwQ-32B) remain the slow path.
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-<host>.sh}"
P="${P_TRACES:---partition=rtx-devel --gres=gpu:2}"
case "${1:-}" in
  smoke)  RUN_ID=TR-009  SRC_DATA=dtk    LIMIT=24 sbatch $P --array=1-1 scripts/dt002/tr009_vllm.sbatch ;;
  gate)   RUN_ID=TR-009  SRC_DATA=dtk    LIMIT=50 sbatch $P --array=1-2%1 scripts/dt002/tr009_vllm.sbatch ;;
  corpus) RUN_ID=TR-009  SRC_DATA=dtk    sbatch $P scripts/dt002/tr009_vllm.sbatch ;;
  val)    RUN_ID=TR-009v SRC_DATA=tr006k REF=TR-007 GATE_FIRST=0 sbatch $P --array=1-2%1 scripts/dt002/tr009_vllm.sbatch ;;
  *) echo "usage: $0 smoke|gate|corpus|val"; exit 2 ;;
esac
