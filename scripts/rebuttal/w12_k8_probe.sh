#!/bin/bash
# ON AICR: k = 8 ranking-boundary probe. For each arm, a copy of its own head sets where L35H26 is moved into P2C rank 8
# (the displaced head goes to rank 9; everything else unchanged), then the own-heads knock-in at k = 8 only.
D=${AICR_DURABLE}; cd $D/repo; source slurm/site-aicr.sh; export MISTILL_DURABLE=$D MISTILL_COMMIT=$(git rev-parse --short HEAD) LANES=3
for A in Qwen3-4B__mech_fp32_l0.01__s0 Qwen3-4B__mech_fp32__s0; do
  P=$D/artifacts/REBUTTAL/W1.2/k8probe/$A; mkdir -p $P
  python3 - $D/artifacts/HD-S-$A/head_sets_contrast.json $P/head_sets_contrast.json <<'PY'
import json,sys
j=json.load(open(sys.argv[1])); r=j["P2C"]["ranking_contrast"]; old=r.index("L35H26")
r.pop(old); r.insert(7,"L35H26"); j["P2C"]["ranking_contrast"]=r
json.dump(j,open(sys.argv[2],"w")); print(sys.argv[2].split("/")[-2], "L35H26 moved from rank", old+1, "to 8; new top-8:", r[:8])
PY
  O=M6probe-$A; mkdir -p $D/artifacts/$O
  j=$(OUT_NAME=$O MODEL_NAME=$D/artifacts/DT-001/runs/$A/final YARN_FACTOR=2.0 EVENT_MODE=char SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test LIMIT=0 EXTRA_ARGS="--sets $P/head_sets_contrast.json --no-attr --bins 8" BODY=slurm/hd001_knockin.sbatch sbatch --parsable -p rtx-devel --gres=gpu:1 --exclude=a0009 --time=04:00:00 --cpus-per-task=12 --mem=96G -J k8probe_$A slurm/hd001_multilane.sbatch | cut -d';' -f1)
  r=$(OUT_NAME=$O WANT=150 sbatch --parsable -p cpu --dependency=afterany:$j -J k8prober_$A slurm/hd001_knockin_readout.aicr.sbatch | cut -d';' -f1)
  echo "$A: probe $j -> readout $r"
done
