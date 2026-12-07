#!/bin/bash
#SBATCH --job-name=dt005pc
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 programming pilot (record §6.5): ONE training run (ARM, SEED; SET=train2k) as a chain of exact-resume segments inside one job --
# each segment a FRESH process of pilot_train.sbatch with STOP_AFTER=$SEG seconds (the attention arms' in-process memory growth;
# SEG measured on this device by the reliability test), until final/ exists; stops at the first failure or after MAX_SEG segments. The
# ARTIFACTS lock is checked by pilot_train.sbatch at every segment.
#   sbatch -p multigpu --gres=gpu:h200:1 --export=ALL,ARM=mech,SEED=0,SET=train2k,SEG=800 scripts/dt005/pilot_chain.sbatch
set -uo pipefail
ARM="${ARM:?}"; SEED="${SEED:?}"; SET="${SET:-train2k}"; SEG="${SEG:-80000}"; MAX_SEG="${MAX_SEG:-60}"; LAM="${LAM:-0.01}"
P="${MISTILL_DURABLE:?}/artifacts/DT-005/pilot"
case "$ARM" in vanilla) RUN="Qwen3-4B__vanilla_bcb__s$SEED" ;; mech) RUN="Qwen3-4B__mech_bcb_l${LAM}__s$SEED" ;;
  randheads) RUN="Qwen3-4B__mech_bcb_randheads_pool0_l${LAM}__s$SEED" ;; *) echo "bad ARM"; exit 2 ;; esac
for i in $(seq 1 "$MAX_SEG"); do
  [ -f "$P/runs/$RUN/final/config.json" ] && { echo "[$(date -Is)] $RUN final/ present after $((i - 1)) segments"; exit 0; }
  echo "[$(date -Is)] $RUN segment $i (STOP_AFTER $SEG s)"
  ARM=$ARM SEED=$SEED SET=$SET LAM=$LAM STOP_AFTER=$SEG bash "${MISTILL_ROOT:?}/repo/scripts/dt005/pilot_train.sbatch"; rc=$?
  [ $rc -eq 0 ] || { echo "[$(date -Is)] $RUN segment $i failed rc=$rc; the chain stops"; exit $rc; }
done
echo "[$(date -Is)] $RUN not finished after $MAX_SEG segments"; exit 4
