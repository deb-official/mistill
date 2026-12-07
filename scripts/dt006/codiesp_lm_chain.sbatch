#!/bin/bash
#SBATCH --job-name=dt006lmc
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 the LAYER-MATCHED RANDOM CONTROL's chain (PLAN §7, 2026-10-31 ≈ 20:30): codiesp_pilot_chain.sbatch (locked, untouched) with
# ARM=lm only and each segment run by codiesp_lm_train.sbatch. The rest of this header is the pilot chain's, verbatim:
# DT-006 CodiEsp pilot (PLAN/DT-006-CODIESP.md §7; the programming pilot's pilot_chain.sbatch): ONE training run (ARM, SEED, LAM) as a
# chain of exact-resume segments inside one job -- each segment a FRESH process of codiesp_pilot_train.sbatch with STOP_AFTER=$SEG
# seconds (the attention arms' in-process memory growth, playbook rule 66; SEG from the device's measured growth, or the wall limit
# minus a margin), until final/ exists; stops at the first failure or after MAX_SEG segments. The ARTIFACTS lock is checked by
# codiesp_pilot_train.sbatch at every segment. The run dir is the scratch symlink the train launcher makes ($A/DT-006/codiesp/pilot/runs/<RUN>).
#   sbatch -p rtx-batch --export=ALL,ARM=mech,SEED=0,SEG=3600 scripts/dt006/codiesp_pilot_chain.sbatch
set -uo pipefail
ARM="${ARM:?}"; SEED="${SEED:?}"; SEG="${SEG:-80000}"; MAX_SEG="${MAX_SEG:-60}"; LAM="${LAM:-0.1}"
P="${MISTILL_DURABLE:?}/artifacts/DT-006/codiesp/pilot"
case "$ARM" in lm) RUN="Qwen3-4B__mech_ce_randheads_lm0_l${LAM}__s$SEED" ;; *) echo "bad ARM (lm only)"; exit 2 ;; esac
for i in $(seq 1 "$MAX_SEG"); do
  [ -f "$P/runs/$RUN/final/config.json" ] && { echo "[$(date -Is)] $RUN final/ present after $((i - 1)) segments"; exit 0; }
  echo "[$(date -Is)] $RUN segment $i (STOP_AFTER $SEG s)"
  ARM=$ARM SEED=$SEED LAM=$LAM STOP_AFTER=$SEG bash "${MISTILL_ROOT:?}/repo/scripts/dt006/codiesp_lm_train.sbatch"; rc=$?
  [ $rc -eq 0 ] || { echo "[$(date -Is)] $RUN segment $i failed rc=$rc; the chain stops"; exit $rc; }
done
echo "[$(date -Is)] $RUN not finished after $MAX_SEG segments"; exit 4
