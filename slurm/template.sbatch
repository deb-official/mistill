#!/bin/bash
# Reusable sbatch template for MISTILL runs on the H200 cluster.
#
# Encodes four cluster facts that will silently break jobs otherwise:
#   1. COMPUTE NODES HAVE NO INTERNET. Everything (env, model weights, datasets)
#      must be staged from the login node first. HF_HUB_OFFLINE=1 makes a missing
#      artifact fail loudly at startup instead of hanging on a DNS timeout.
#   2. sbatch inherits the SUBMITTING shell's cwd, so --chdir and absolute output
#      paths are mandatory or artifacts scatter and provenance breaks.
#   3. Walltime is capped: gpu 8h, gpu-short 2h. multigpu is NOT permitted for this
#      group (sbatch --test-only: "User's group not permitted"). Long work must
#      checkpoint and resume; see RESUME below.
#   4. ANY distributed job needs NCCL_IB_DISABLE=1 or it dies with a bare SIGSEGV
#      and no traceback -- NCCL 2.28.9 segfaults on the RoCE/irdma0 net plugin.
#      Exported below so it is already set when this template grows a torchrun.
#
# Usage:
#   sbatch --export=ALL,RUN_ID=TR-005,SHARD=0 slurm/template.sbatch
#
# Paths use the Slurm %u token and $USER so nothing is hardcoded to one account;
# override the root with MISTILL_ROOT if the project lives elsewhere.
#
#SBATCH --job-name=mistill
#SBATCH --partition=gpu                 # gpu(8h) or gpu-short(2h); multigpu not permitted
#SBATCH --gres=gpu:h200:1               # 1 H200 = 141GB; Qwen3-14B fits with ~97GB spare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
# NOTE: no --chdir. Slurm expands %u in --output/--error but NOT in
# --chdir, which silently falls back to /tmp. The script cds explicitly.
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A_%a.err
#
# QOS caps: gpu -> 4 GPUs / 4 running jobs.
# Prefer many 1-GPU array tasks over one multi-GPU job: shorter queue, fault isolation.
# Add:  #SBATCH --array=0-7%4    (8 shards, 4 concurrent)

set -euo pipefail

DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE, e.g. /projects/<group>/mistill}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"          # transient: slurm logs, temp
MODELS="$DURABLE/models"
OUT_ROOT="$DURABLE/artifacts"
# venv lives on durable storage too: /scratch is purged monthly and rebuilding costs
# ~25 min of login-node time that the process reaper likes to interrupt.
source "$DURABLE/envs/mistill/bin/activate"

# --- offline: compute nodes cannot reach the internet ---
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$DURABLE/hf_home"
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# --- distributed: harmless for 1-GPU jobs, mandatory for anything with a process
# group. Single-node traffic goes over NVLink/P2P, so disabling IB costs nothing.
export NCCL_IB_DISABLE=1

# --- fast local staging: 298GB NVMe on the compute node ---
export TMPDIR=/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

RUN_ID="${RUN_ID:?set RUN_ID, e.g. --export=ALL,RUN_ID=TR-005}"
SHARD="${SHARD:-${SLURM_ARRAY_TASK_ID:-0}}"
OUT="$OUT_ROOT/$RUN_ID"
mkdir -p "$OUT" "$PROJ/slurmlogs"

# --- provenance: recorded per LOGBOOK.md §2.2, before any work starts ---
{
  echo "run_id: $RUN_ID"
  echo "shard: $SHARD"
  echo "slurm_job_id: ${SLURM_JOB_ID}"
  echo "node: $(hostname)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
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
