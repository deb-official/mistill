#!/bin/bash
# ON AICR: second-teacher stage 2 after the attribution is complete: readout -> knock-in (2 B200 shards) + prose locus
# (2 B200 shards) -> readouts -> locus sets -> readout. Same bodies and settings as HD-001, model QwQ-32B, YaRN x4.
D=${AICR_DURABLE}; cd $D/repo; export MISTILL_DURABLE=$D MISTILL_COMMIT=$(git rev-parse --short HEAD)
OUT=REBUTTAL/S2-C/HD-QWQ; n=$(ls $D/artifacts/$OUT/*/attr.npz | wc -l); [ "$n" = 100 ] || { echo "only $n/100 attributed -- not submitting"; exit 1; }
COMMON="MODEL_NAME=QwQ-32B SRC_DATA=tr006 SRC_RUN=REBUTTAL/S2-C/TR-QWQ OUT_NAME=$OUT YARN_FACTOR=4.0 EVENT_MODE=char STOP_AFTER=12600"
R=$(OUT_NAME=$OUT SRC_DATA=tr006 sbatch --parsable -p cpu -J s2c_qwq_read slurm/hd001_readout.aicr.sbatch | cut -d';' -f1); echo "readout $R"
KI=""; for i in 0 1; do j=$(env $COMMON SHARD=$i/2 sbatch --parsable -p b200-devel --gres=gpu:1 --mem=184G -c 12 -t 04:00:00 --array=1-5%1 --dependency=afterok:$R -J s2c_qwq_ki$i slurm/hd001_knockin.sbatch | cut -d';' -f1); echo "knock-in shard $i/2 $j"; KI="$KI:$j"; done
KR=$(OUT_NAME=$OUT WANT=100 sbatch --parsable -p cpu --dependency=afterany:${KI#:} -J s2c_qwq_kiread slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1); echo "knock-in readout $KR"
LO=""; for i in 0 1; do j=$(env $COMMON SHARD=$i/2 SUFFIX=A sbatch --parsable -p b200-devel --gres=gpu:1 --mem=184G -c 12 -t 04:00:00 --array=1-5%1 --dependency=afterok:$R -J s2c_qwq_locus$i slurm/hd001_locus.sbatch | cut -d';' -f1); echo "locus shard $i/2 $j"; LO="$LO:$j"; done
LR=$(OUT_NAME=$OUT sbatch --parsable -p cpu --dependency=afterany:${LO#:} -J s2c_qwq_locusread slurm/hd001_locus_readout.aicr.sbatch | cut -d';' -f1); echo "locus readout $LR"
LS=$(env $COMMON sbatch --parsable -p b200-devel --gres=gpu:1 --mem=184G -c 12 -t 04:00:00 --array=1-3%1 --dependency=afterok:$LR -J s2c_qwq_locsets slurm/hd001_locus_sets.sbatch | cut -d';' -f1); echo "locus sets $LS"
LSR=$(OUT_NAME=$OUT sbatch --parsable -p cpu --dependency=afterany:$LS -J s2c_qwq_locsetsread slurm/hd001_locus_sets_readout.aicr.sbatch | cut -d';' -f1); echo "locus sets readout $LSR"
echo "$R $KI $KR $LO $LR $LS $LSR" > ~/s2c_stage2.jobs
