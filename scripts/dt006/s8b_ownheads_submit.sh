#!/bin/bash
# DT-006 Stage 1b (2026-11-08): the own-heads chain for the seven Qwen3-8B models on Explorer multigpu in ONE wave
# (QOS: 4 running jobs, 8 GPUs, 8 submitted per user):
#   3 HD-S pair jobs (2 GPUs each) -> 6 HD-S readouts (-p short) -> 3 M4 pair jobs (2 GPUs; afterany on both readouts)
#   -> 6 M4 readouts (-p short); plus the untrained Qwen3-8B's M4 (1 GPU; its HD-S exists) -> its readout.
# Idempotent: the body skips an arm whose stage output exists; the knock-in readouts gate on 150 notes and say what is missing.
#   source slurm/site-explorer.sh && bash scripts/dt006/s8b_ownheads_submit.sh         # the wave
#   SMOKE=1 bash scripts/dt006/s8b_ownheads_submit.sh                                    # untrained 8B M4, LIMIT 3 notes, 1 GPU, 1.5 h
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-explorer.sh}"; cd "$MISTILL_ROOT/repo"
export MISTILL_COMMIT=$(git rev-parse --short HEAD) PREFIX="${PREFIX:-M6-}"
LANES_HDS="${LANES_HDS:-2}"; LANES_M4="${LANES_M4:-3}"   # attribution lanes carry gradients (2 per H200); knock-in lanes 3 (smoke: 93.5 GB GPU peak, 21 GB host)
SB="sbatch --parsable -p multigpu"; RO="sbatch --parsable -p short"
T_HDS="${T_HDS:-05:00:00}"; T_M4="${T_M4:-14:00:00}"
MEM_PAIR="${MEM_PAIR:-220G}"; MEM_SINGLE="${MEM_SINGLE:-110G}"   # host RAM per job; sized from the smoke (node RAM 512 GB)
jid () { cut -d';' -f1; }
if [ "${SMOKE:-0}" = 1 ]; then
  j=$(STAGE=m4 LANES=$LANES_M4 ARMS="Qwen3-8B__base" LIMIT="${LIMIT:-3}" $SB --gres=gpu:h200:1 --cpus-per-task=12 --mem="$MEM_SINGLE" --time="${T_SMOKE:-01:30:00}" -J s8bsmoke scripts/dt006/s8b_ownheads_pair.sbatch | jid)
  echo "smoke $j: M4 on Qwen3-8B__base, LIMIT ${LIMIT:-3}, $LANES_M4 lanes, 1 H200 (commit $MISTILL_COMMIT)"; exit 0
fi
PAIRS=("Qwen3-8B__mech_l0.1__s0 Qwen3-8B__vanilla_bf16__s0"
       "Qwen3-8B__mech_randheads_pool0_l0.1__s0 Qwen3-8B__mech_l0.1__s1"
       "Qwen3-8B__vanilla_bf16__s1 Qwen3-8B__mech_randheads_pool0_l0.1__s1")
A="$D/artifacts"
done_sets () { for X in $1; do [ -f "$A/HD-S-$X/head_sets_contrast.json" ] || return 1; done; }
done_m4   () { for X in $1; do [ -f "$A/${PREFIX}$X/faithfulness2.json" ] && [ "$(ls "$A/${PREFIX}$X"/*/pass2.done 2>/dev/null | wc -l)" -ge 150 ] || return 1; done; }
for P in "${PAIRS[@]}"; do
  if done_m4 "$P"; then echo "pair [$P]: M4 complete -- nothing to submit"; continue; fi
  if done_sets "$P"; then h=""; deps=""; echo "pair [$P]: HD-S sets exist -- M4 only"; else
  h=$(STAGE=hds LANES=$LANES_HDS ARMS="$P" $SB --gres=gpu:h200:2 --cpus-per-task=24 --mem="$MEM_PAIR" --time="$T_HDS" -J s8bhds scripts/dt006/s8b_ownheads_pair.sbatch | jid)
  deps=""
  for X in $P; do r=$(OUT_NAME="HD-S-$X" SRC_DATA=tr006k $RO --dependency=afterany:$h -J "hdsr_$X" slurm/hd001_readout.aicr.sbatch | jid); deps="$deps:$r"; done
  fi
  m=$(STAGE=m4 LANES=$LANES_M4 ARMS="$P" $SB --gres=gpu:h200:2 --cpus-per-task=24 --mem="$MEM_PAIR" --time="$T_M4" ${deps:+--dependency="afterany${deps}"} -J s8bm4 scripts/dt006/s8b_ownheads_pair.sbatch | jid)
  rr=""; for X in $P; do r=$(OUT_NAME="${PREFIX}$X" WANT=150 $RO --dependency=afterany:$m -J "m4r_$X" slurm/hd001_knockin_readout.aicr.sbatch | jid); rr="$rr $r"; done
  echo "pair [$P]: HD-S ${h:-(done)} -> readouts${deps:-(none)} -> M4 $m -> readouts$rr"
done
if done_m4 "Qwen3-8B__base"; then echo "untrained Qwen3-8B: M4 complete -- nothing to submit"; exit 0; fi
b=$(STAGE=m4 LANES=$LANES_M4 ARMS="Qwen3-8B__base" $SB --gres=gpu:h200:1 --cpus-per-task=12 --mem="$MEM_SINGLE" --time="$T_M4" -J s8bm4b scripts/dt006/s8b_ownheads_pair.sbatch | jid)
r=$(OUT_NAME="${PREFIX}Qwen3-8B__base" WANT=150 $RO --dependency=afterany:$b -J m4r_Qwen3-8B__base slurm/hd001_knockin_readout.aicr.sbatch | jid)
echo "untrained Qwen3-8B: M4 $b -> readout $r   (commit $MISTILL_COMMIT; submitted $(date -Is))"
