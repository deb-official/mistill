#!/bin/bash
#SBATCH --job-name=dteval
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-000 §0.3: evaluate a checkpoint on a split (resumable per example). MODEL_PATH = absolute
# path or a name under $DURABLE/models; RUN_NAME names the output dir under artifacts/DT-000/eval.
# YARN_FACTOR: the student's static YaRN (Qwen3-4B: 2.0, SmolLM3-3B: 1.0; mistill.rope), used
# for generation and every teacher-forced metric alike.
set -euo pipefail
# sbatch spools this script but not the body, so resolve the body via the repo -- and run a node-local COPY of it:
# bash reads a script as it executes, and a `git pull` on the login node replaces the repo file on NFS, where a file
# deleted by another client is gone for this one too -- bash's next read fails, reads as EOF, and the job exits 0
# with its later steps (LAS, M1) never run (1032091, 2026-09-23).
B="${MISTILL_ROOT:-/scratch/$USER/mistill}/repo/slurm/dt_eval_body.sh"; C="${TMPDIR:-/tmp}/dt_eval_body.${SLURM_JOB_ID:-$$}.sh"
cp "$B" "$C" && exec bash "$C"
