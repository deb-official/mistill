#!/bin/bash
#SBATCH --job-name=shortlist
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# Build shortlist prompts for a set with the RT-003 retriever (DT-000 §0.0). Run once per
# source set: SRC=tr006 OUT_NAME=tr006k (HD-002 / validation), SRC=dt OUT_NAME=dtk (corpus).
# ARM and TOPK are the bake-off's choice; record them in the LOGBOOK with the recall.
# DT-003 EF-conf: SRC=ef_conf_corpus OUT_NAME=ef_conf_src ARM_FILTER=nodx RETRIEVER=RT-003e (the retriever retrained with the EF-conf subjects excluded).
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
python scripts/build_mimic_shortlist_set.py \
  --src "$DURABLE/data/mimic4/${SRC:?set SRC}" \
  --out "$DURABLE/data/mimic4/${OUT_NAME:?set OUT_NAME}" \
  --retriever "$DURABLE/artifacts/${RETRIEVER:-RT-003}/retriever" \
  --arm "${ARM:-linear+dense}" --topk "${TOPK:-1000}" --complete-top "${COMPLETE_TOP:-200}" ${ARM_FILTER:+--arm-filter "$ARM_FILTER"}
chmod -R go-rwx "$DURABLE/data/mimic4"
