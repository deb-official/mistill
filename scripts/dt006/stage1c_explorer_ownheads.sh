#!/bin/bash
# DT-006 Stage 1c on Explorer multigpu: the own-heads chain for Stage 1c arms in Stage 1b's layout (one GPU per arm, two arms per job,
# scripts/dt006/stage1c_pair.sbatch; HD-S 2 lanes per H200 -> readouts -p short -> M4 3 lanes per H200 -> readouts WANT=150).
# PAIRS: ';'-separated groups of one or two arms (<cand>__base = the untrained model: THE GATE). Idempotent per stage output.
# Pre-registration: stamp reviews/results/DT-006-8B-otherfamily.md; lock PLAN/locks/DT-006-8B-OTHERFAMILY.lock.json.
#   source slurm/site-explorer.sh && PAIRS="Falcon3-7B-Instruct__base DeepSeek-R1-Distill-Llama-8B__base" bash scripts/dt006/stage1c_explorer_ownheads.sh
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-explorer.sh}"; cd "$MISTILL_ROOT/repo"
export MISTILL_COMMIT=$(git rev-parse --short HEAD) PREFIX="${PREFIX:-M6-}"
LANES_HDS="${LANES_HDS:-2}"; LANES_M4="${LANES_M4:-3}"; SB="sbatch --parsable -p ${PART:-multigpu}"; RO="sbatch --parsable -p short"
T_HDS="${T_HDS:-08:00:00}"; T_M4="${T_M4:-14:00:00}"; A="$D/artifacts"; jid () { cut -d';' -f1; }
IFS=';' read -ra GROUPS_ <<< "${PAIRS:?set PAIRS}"
for P in "${GROUPS_[@]}"; do
  n=$(echo $P | wc -w | tr -d ' '); [ "$n" -ge 1 ] && [ "$n" -le 2 ] || { echo "bad group [$P]"; exit 2; }
  GR="--gres=gpu:h200:$n --cpus-per-task=$((12 * n)) --mem=$((110 * n))G"
  sets_ok=1; for X in $P; do S=$A/HD-S-$X; case "$X" in *__base) S=$A/HD-S-${X%%__*};; esac; [ -f "$S/head_sets_contrast.json" ] || sets_ok=0; done
  h=""; deps=""
  if [ $sets_ok = 0 ]; then
    h=$(STAGE=hds LANES=$LANES_HDS ARMS="$P" $SB $GR --time="$T_HDS" -J s1chds scripts/dt006/stage1c_pair.sbatch | jid)
    for X in $P; do O=HD-S-$X; case "$X" in *__base) O=HD-S-${X%%__*};; esac
      r=$(OUT_NAME="$O" SRC_DATA=tr006k $RO --dependency=afterany:$h -J "s1chdsr_$X" slurm/hd001_readout.aicr.sbatch | jid); deps="$deps:$r"; done
  fi
  m=$(STAGE=m4 LANES=$LANES_M4 ARMS="$P" $SB $GR --time="$T_M4" ${deps:+--dependency="afterany${deps}"} -J s1cm4 scripts/dt006/stage1c_pair.sbatch | jid)
  rr=""; for X in $P; do r=$(OUT_NAME="${PREFIX}$X" WANT=150 $RO --dependency=afterany:$m -J "s1cm4r_$X" slurm/hd001_knockin_readout.aicr.sbatch | jid); rr="$rr $r"; done
  echo "group [$P]: HD-S ${h:-(sets exist)} -> readouts${deps:-(none)} -> M4 $m -> readouts$rr   (commit $MISTILL_COMMIT; $(date -Is))"
done
