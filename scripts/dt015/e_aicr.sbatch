#!/bin/bash
#SBATCH --job-name=dt015e
#SBATCH --partition=rtx-devel,rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --exclude=a0009
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/dt015_code/logs/%x.%j.out
# DT-015 run E on AICR RTX PRO 6000 (PLAN/DT-015-PLACEBO-R6.md §3, amendment 3 item 4): one shard of one pass through
# scripts/dt015/box_e.sh, from the locked tree DT015_REPO, artifacts under /work (DT015_ROOT). --stop-after leaves the note
# in flight room inside the 4-h devel wall; an unfinished shard is resubmitted (resumable per note).
#   sbatch --export=ALL,DT015_REPO=<tree>,STEP=null,HD=HD-001,SHARD=0/2 scripts/dt015/e_aicr.sbatch
set -uo pipefail
_site_local="$DT015_REPO/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
export DT015_ROOT="${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}" DT015_REPO="${DT015_REPO:?}" GPU="${CUDA_VISIBLE_DEVICES:-0}" GATE_HW=aicr-rtx
export STOP_AFTER="${STOP_AFTER:-12600}"
bash "$DT015_REPO/scripts/dt015/box_e.sh"
