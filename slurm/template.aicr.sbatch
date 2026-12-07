#!/bin/bash
# Reusable sbatch template for MISTILL runs on AICR (Blackwell cluster).
#
# Differences from the Explorer template that change how you should write jobs:
#   1. COMPUTE NODES HAVE INTERNET here (verified: w0003 reached the public net,
#      w0005 reached Explorer). The Explorer template's central constraint does
#      not apply. HF_HUB_OFFLINE=1 is still set below, now as a REPRODUCIBILITY
#      choice rather than a necessity -- it makes a missing local artifact fail
#      loudly instead of silently pulling a different revision from the Hub.
#   2. MULTI-GPU AND MULTI-NODE ARE PERMITTED (verified with sbatch --test-only:
#      gpu:1/2/4/8 and -N 2 all validate). Explorer refused multi-GPU for this
#      group. Nodes have 8 GPUs each.
#   3. WALLTIME CAP IS 24h on *-batch (4h on *-devel), not Explorer's 8h. Less
#      checkpoint pressure, but still make jobs resumable -- see RESUME below.
#   4. NCCL_IB_DISABLE=1 IS DELIBERATELY NOT SET. That flag exists in the
#      Explorer template to work around a segfault in NCCL 2.28.9 on Explorer's
#      RoCE/irdma0 plugin. AICR's fabric is different and untested for this
#      group. Setting it blind would silently cripple multi-node bandwidth.
#      VERIFY on the first distributed run before trusting either setting.
#
# PARTITION CHOICE -- read this before defaulting to B200s.
#   b200-batch  224 GPUs (8x B200, 178 GiB each)      ~2200 jobs PENDING
#   rtx-batch   136 GPUs (8x RTX Pro 6000)            ~156 jobs pending, ~half idle
#   Measured 2026-09-08. The B200 partition is heavily oversubscribed; the RTX
#   partition is not. For single-GPU work that fits in RTX memory, rtx-batch
#   will usually start far sooner. Re-check with:
#     squeue -h -p b200-batch -t PENDING | wc -l
#
# Usage:
#   source slurm/site-aicr.sh
#   sbatch --export=ALL,RUN_ID=TR-005,SHARD=0 slurm/template.aicr.sbatch
#
#SBATCH --job-name=mistill
#SBATCH --partition=rtx-batch            # see PARTITION CHOICE above
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00                  # cap is 24h on *-batch, 4h on *-devel
# NOTE: no --chdir. Slurm expands %u in --output/--error but NOT in --chdir,
# which silently falls back to /tmp. The script cds explicitly.
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A_%a.err
#
# Prefer many 1-GPU array tasks over one multi-GPU job: shorter queue, fault
# isolation. Add:  #SBATCH --array=0-7%4    (8 shards, 4 concurrent)

set -euo pipefail

DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE -- source slurm/site-aicr.sh}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"          # transient: slurm logs, temp
MODELS="$DURABLE/models"
OUT_ROOT="$DURABLE/artifacts"
# venv lives on durable /work: /scratch purges files older than 30 days.
source "$DURABLE/envs/mistill/bin/activate"

# --- offline: reproducibility, not necessity (see note 1) ---
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$DURABLE/hf_home"
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# --- node-local staging ---
export TMPDIR=/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

RUN_ID="${RUN_ID:?set RUN_ID, e.g. --export=ALL,RUN_ID=TR-005}"
SHARD="${SHARD:-${SLURM_ARRAY_TASK_ID:-0}}"
OUT="$OUT_ROOT/$RUN_ID"
mkdir -p "$OUT" "$PROJ/slurmlogs"

# --- provenance: recorded per LOGBOOK.md 2.2, before any work starts ---
{
  echo "run_id: $RUN_ID"
  echo "shard: $SHARD"
  echo "site: aicr"
  echo "slurm_job_id: ${SLURM_JOB_ID}"
  echo "partition: ${SLURM_JOB_PARTITION:-unset}"
  echo "node: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "local_tmp_free: $(df -h /tmp | awk 'NR==2{print $4}')"
  echo "started: $(date -Is)"
  echo "code_commit: ${MISTILL_COMMIT:-unset}"
  echo "python: $(python -V 2>&1)"
  echo "torch: $(python -c 'import torch;print(torch.__version__)' 2>/dev/null || echo n/a)"
} > "$OUT/env.shard${SHARD}.yaml"

# --- RESUME: jobs must be idempotent and restartable within the walltime cap ---
# Write progress to $OUT/progress.shard${SHARD}.jsonl and skip completed items on
# restart. To auto-requeue on timeout, add: #SBATCH --signal=B:USR1@300
# and trap USR1 to checkpoint then `scontrol requeue $SLURM_JOB_ID`.

echo "[$(date -Is)] starting $RUN_ID shard $SHARD on $(hostname)"

# ==== work goes here ====
# python -m mistill.<entrypoint> --run-id "$RUN_ID" --shard "$SHARD" --out "$OUT"

echo "[$(date -Is)] done"
