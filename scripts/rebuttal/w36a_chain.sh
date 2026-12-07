#!/bin/bash
# ON EXPLORER: W3.6(a) neutral-prompt mini-campaign after the traces. HD-001's bodies and settings (Qwen3-14B, YaRN x4,
# char events), multigpu H200s, readouts on `short`:
#   attribution (2 shards) -> readout -> knock-in on the RE-RANKED sets (2 shards) -> readout
#                                     -> prose locus (2 shards) -> readout
#   knock-in on HD-001's ORIGINAL global sets (--no-attr, 2 shards; needs only the traces) -> readout
# Usage: bash scripts/rebuttal/w36a_chain.sh <trace array job id> [<trace array job id> ...]
set -uo pipefail
cd ${EXPLORER_DURABLE}/repo && source slurm/site-explorer.sh >/dev/null
D=$MISTILL_DURABLE; export MISTILL_COMMIT=$(git rev-parse --short HEAD)
TR=$(IFS=:; echo "$*"); [ -n "$TR" ] || { echo "usage: $0 <trace job id> ..."; exit 1; }
G="-p multigpu --gres=gpu:h200:1"
COMMON="MODEL_NAME=Qwen3-14B SRC_DATA=tr006_w36a SRC_RUN=REBUTTAL/W3.6/TR-A YARN_FACTOR=4.0 EVENT_MODE=char"
HD=REBUTTAL/W3.6/HD-A; KO=REBUTTAL/W3.6/KI-A-orig
A=""; for i in 0 1; do j=$(env $COMMON OUT_NAME=$HD SHARD=$i/2 sbatch --parsable $G --dependency=afterany:$TR -J w36a_attr$i slurm/hd001_attribute.sbatch); echo "attribution $i/2 $j"; A="$A:$j"; done
R=$(OUT_NAME=$HD SRC_DATA=tr006_w36a sbatch --parsable -p short --dependency=afterany:${A#:} -J w36a_read slurm/hd001_readout.aicr.sbatch); echo "readout $R"
K=""; for i in 0 1; do j=$(env $COMMON OUT_NAME=$HD SHARD=$i/2 STOP_AFTER=19800 sbatch --parsable $G --dependency=afterok:$R -J w36a_ki$i slurm/hd001_knockin.sbatch); echo "knock-in (re-ranked) $i/2 $j"; K="$K:$j"; done
KR=$(OUT_NAME=$HD WANT=30 sbatch --parsable -p short --dependency=afterany:${K#:} -J w36a_kiread slurm/hd001_knockin_readout.sbatch); echo "knock-in readout $KR"
L=""; for i in 0 1; do j=$(env $COMMON OUT_NAME=$HD SHARD=$i/2 SUFFIX=A sbatch --parsable $G --dependency=afterok:$R -J w36a_locus$i slurm/hd001_locus.sbatch); echo "locus $i/2 $j"; L="$L:$j"; done
LR=$(OUT_NAME=$HD sbatch --parsable -p short --dependency=afterany:${L#:} -J w36a_locread slurm/hd001_locus_readout.aicr.sbatch); echo "locus readout $LR"
O=""; for i in 0 1; do j=$(env $COMMON OUT_NAME=$KO SHARD=$i/2 STOP_AFTER=19800 EXTRA_ARGS="--no-attr --sets $D/artifacts/HD-001/head_sets_contrast.json" sbatch --parsable $G --dependency=afterany:$TR -J w36a_kio$i slurm/hd001_knockin.sbatch); echo "knock-in (original sets) $i/2 $j"; O="$O:$j"; done
OR=$(OUT_NAME=$KO WANT=30 sbatch --parsable -p short --dependency=afterany:${O#:} -J w36a_kioread slurm/hd001_knockin_readout.sbatch); echo "knock-in (original) readout $OR"
echo "$A $R $K $KR $L $LR $O $OR" > ~/w36a_chain.jobs
