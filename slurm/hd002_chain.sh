#!/bin/bash
# HD-002: HD-001 replicated on the shortlist prompts (DT-000 §0.0), as one dependency chain
# on AICR. Every pass is the HD-001 job file with SRC_DATA / SRC_RUN / OUT_NAME overridden;
# scripts are unchanged. Sequences are ≈ 36k tokens (vs 107k), so the whole chain is ≈ 4×
# cheaper than HD-001 and the grad pass no longer needs a B200 (GQA-expanded K/V ≈ 29 GiB).
#
#   source slurm/site-aicr.sh && bash slurm/hd002_chain.sh            # after TR-007 is 100/100
#
# Lanes: LANES attribution shards, then the knock-in, read-side and locus passes each on
# LANES shards, each followed by its readout gate (100/100 or exit 1). All passes resume
# per note, so a lane that dies is resubmitted with the same SHARD.
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh}"
P="${PART:-rtx-devel}"; G="--gres=gpu:1 --cpus-per-task=4"
LANES="${LANES:-2}"
export SRC_DATA=tr006k SRC_RUN=TR-007 OUT_NAME=HD-002 YARN_FACTOR=4.0
export MISTILL_COMMIT=$(git rev-parse --short HEAD)
D=$MISTILL_DURABLE
want=$(wc -l < $D/data/mimic4/tr006k/manifest.jsonl); have=$(ls $D/artifacts/TR-007/examples/*/record.json 2>/dev/null | wc -l)
[ "$have" -eq "$want" ] || { echo "TR-007 incomplete: $have/$want"; exit 1; }
mkdir -p $D/artifacts/HD-002

dep() { local ids="$1"; [ -n "$ids" ] && echo "--dependency=afterany:${ids// /:}" || echo ""; }
lanes() {  # lanes <sbatch file> <job name> <time> <dependency ids>
  local ids=""
  for i in $(seq 0 $((LANES - 1))); do
    j=$(SHARD=$i/$LANES sbatch -p $P $G --time=$3 -J $2 $(dep "$4") --parsable "$1" | cut -d';' -f1); ids="$ids $j"
  done
  echo "${ids# }"
}
if [ "$(ls $D/artifacts/HD-002/*/attr.npz 2>/dev/null | wc -l)" -eq "$want" ]; then A=""; echo "attribution already complete"; else
A=$(lanes slurm/hd001_attribute.sbatch hd002a 04:00:00 "");                                  echo "attribution lanes: $A"; fi
RA=$(sbatch --parsable $(dep "$A") slurm/hd001_readout.aicr.sbatch | cut -d';' -f1);          echo "attribution readout: $RA"
K=$(STOP_AFTER=13500 lanes slurm/hd001_knockin.sbatch hd002k 04:00:00 "$RA");                 echo "knock-in lanes: $K"
RK=$(sbatch --parsable $(dep "$K") slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1);  echo "knock-in readout: $RK"
S=$(STOP_AFTER=13500 lanes slurm/hd001_readside.sbatch hd002s 04:00:00 "$RA");                echo "read-side lanes: $S"
RS=$(sbatch --parsable $(dep "$S") slurm/hd001_readside_readout.aicr.sbatch | cut -d';' -f1); echo "read-side readout: $RS"
L=$(SUFFIX=B STOP_AFTER=13500 lanes slurm/hd001_locus.sbatch hd002l 04:00:00 "$RA");          echo "locus A lanes: $L"
RL=$(sbatch --parsable $(dep "$L") slurm/hd001_locus_readout.aicr.sbatch | cut -d';' -f1);    echo "locus A readout: $RL"
B=$(STOP_AFTER=13500 lanes slurm/hd001_locus_sets.sbatch hd002b 04:00:00 "$RL");              echo "locus B lanes: $B"
RB=$(sbatch --parsable $(dep "$B") slurm/hd001_locus_sets_readout.aicr.sbatch | cut -d';' -f1); echo "locus B readout: $RB"
echo "chain submitted; final readout $RB. Compare with: python scripts/compare_hd.py --a artifacts/HD-001 --b artifacts/HD-002 --out artifacts/HD-002/compare.json"
