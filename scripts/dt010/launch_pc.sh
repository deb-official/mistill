#!/bin/bash
# DT-010's submissions on AICR, from the login node (sbatch / scontrol only), after scripts/dt010/prep_pc.sh has written
# artifacts/DT-010/prep_ok.txt at this commit:
#
#   bash scripts/dt010/launch_pc.sh          DRY=1 prints what would be submitted
#
# PC-R: its chain (slurm/dt001_s6_arm.sbatch: HD-S on the 100 validation traces, then M4 on the 150 test notes;
#       STAGES="hds m4", LANES 3, as every DT-009 chain) on rtx-devel (RTX PRO 6000), 160 GB, 4 h wall, and an afterany
#       continuation (a chain can outlast the wall; each pass resumes per note).
# PC-T: the training (slurm/dt001_grid.sh MODE=tier1 with the stored targets, seed 0, on rtx-devel with STOP_AFTER 13500:
#       the two-task resume array, the card and budget MISTILL s0 trained with) and its evaluation (rtx-devel, vLLM; HELD
#       at submission and released once PC-T's chain has started, so the chain takes the slot first); the chain behind the
#       training (afterok) and its afterany continuation, as PC-R's.
set -uo pipefail
cd ${AICR_DURABLE}/repo && source slurm/site-aicr.sh
A=$MISTILL_DURABLE/artifacts; S=SmolLM3-3B; R="${S}__mech_pcread__s0"; T="${S}__mech_pctrain_t1__s0"
c=$(git rev-parse --short HEAD)
grep -q "^prep ok $c " "$A/DT-010/prep_ok.txt" 2>/dev/null || { echo "NOT SUBMITTED: no DT-010/prep_ok.txt for commit $c (run scripts/dt010/prep_pc.sh inside srun -p cpu first)"; exit 1; }
[ -f "$A/DT-001/runs/$R/final/config.json" ] || { echo "NOT SUBMITTED: PC-R's checkpoint is missing"; exit 1; }
EU="-u LIMIT -u MAX_NEW -u BATCH -u EVAL_SEED -u NO_VLLM -u LAS_SIM -u FORCE_M1 -u NO_M1 -u VLLM_ATTENTION_BACKEND -u SRC_DATA -u SRC_RUN -u TARGETS_ROOT -u LR -u TEACHER_YARN -u STUDENT_DEVICES -u EPOCHS -u GLOBAL_BATCH -u EXTRA_ARGS -u SBATCH_ARRAY_INX -u LOCUS_ARMS -u PREFIX -u SPLIT -u M4_BINS -u LIMIT -u STOP_AFTER"
CH="sbatch --parsable -p rtx-devel --gres=gpu:1 --time=04:00:00 --mem=160G --cpus-per-task=12"
sub () { if [ -n "${DRY:-}" ]; then echo "DRY: $*" >&2; echo "<id>"; else "$@" | cut -d';' -f1; fi; }
# PC-R
j1=$(sub env $EU ARM="$R" STAGES="hds m4" LANES=3 $CH -J "s6_$R" slurm/dt001_s6_arm.sbatch)
j2=$(sub env $EU ARM="$R" STAGES="hds m4" LANES=3 $CH --dependency=afterany:$j1 -J "s6c_$R" slurm/dt001_s6_arm.sbatch)
echo "PC-R $R: chain $j1 -> continuation $j2"
# PC-T: training and evaluation through the launcher of every tier-1 cell
out=$(env $EU STUDENT=$S MODE=tier1 TRAIN_LIMIT="" LP1=0.1 LP2=0.1 P_TRAIN=rtx-devel T_TRAIN=04:00:00 STOP_AFTER=13500 \
      P_EVAL=rtx-devel T_EVAL=04:00:00 NAME_SUFFIX=_pctrain_t1 SEEDS=0 MECH_TARGETS="$A/DT-001/targets_mech_dtk" \
      ${DRY:+DRY=1} bash slurm/dt001_grid.sh 2>&1 | grep -v "^note:")
echo "$out"
if [ -n "${DRY:-}" ]; then tj="<train>"; ej="<eval>"; else
  tj=$(echo "$out" | sed -n "s/^$T: train \([0-9]*\) -> eval \([0-9]*\)$/\1/p"); ej=$(echo "$out" | sed -n "s/^$T: train \([0-9]*\) -> eval \([0-9]*\)$/\2/p")
  [ -n "$tj" ] && [ -n "$ej" ] || { echo "PC-T: could not parse the training / evaluation ids; PC-T's chain NOT submitted"; exit 1; }
  scontrol hold "$ej" && echo "PC-T evaluation $ej held (release it once PC-T's chain has started)"
fi
j3=$(sub env $EU ARM="$T" STAGES="hds m4" LANES=3 $CH --dependency=afterok:$tj -J "s6_$T" slurm/dt001_s6_arm.sbatch)
j4=$(sub env $EU ARM="$T" STAGES="hds m4" LANES=3 $CH --dependency=afterany:$j3 -J "s6c_$T" slurm/dt001_s6_arm.sbatch)
echo "PC-T $T: train $tj -> chain $j3 -> continuation $j4; evaluation $ej (held)"
