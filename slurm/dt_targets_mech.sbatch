#!/bin/bash
#SBATCH --job-name=dttgtmech
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-001 §2.1: the teacher's EVENT-LEVEL mech targets for every trace of a set (resumable,
# SHARD=i/n). Separate from dt_targets.sbatch on purpose: that job's output is consumed by every
# DT-000 arm and its argument contract must not move (Slurm snapshots the batch script at
# submission, not the repo), so the mech pass gets its own script and its own output directory.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
cd "$PROJ/repo"
HD="${HD_RUN:-HD-002}"
# TGT_SUFFIX / LOCUS_HD are additive (DT-002 add-on D1', PLAN §6.3): a second target set under the same OUT_NAME
# (targets_mech_<set><suffix>) whose contrast pool comes from one characterization and whose P1 window pool from another.
python scripts/precompute_targets.py --mech --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
  --data "$DURABLE/data/mimic4/${SRC_DATA:?}" --traces "$DURABLE/artifacts/${SRC_RUN:?}" \
  --out "$DURABLE/artifacts/${OUT_NAME:-DT-001}/targets_mech_${SRC_DATA}${TGT_SUFFIX:-}" \
  --head-sets "$DURABLE/artifacts/$HD/head_sets_contrast.json" \
  --locus-sets "$DURABLE/artifacts/${LOCUS_HD:-$HD}/head_sets_locus.json" \
  --k "${K:-40}" --tau-scale "${TAU_SCALE:-1.0}" --window "${WINDOW:-8}" \
  --event-mode "${EVENT_MODE:-char}" --yarn-factor "${YARN_FACTOR:-4.0}" \
  --stop-after "${STOP_AFTER:-13500}" ${SPLIT:+--split "$SPLIT"} ${LIMIT:+--limit "$LIMIT"} \
  ${SHARD:+--shard "$SHARD"} \
  ${TEACHER_HEADS:+--teacher-heads "$TEACHER_HEADS" --teacher-pool-seed "${TEACHER_POOL_SEED:-0}" --out-attn "$DURABLE/artifacts/${OUT_NAME:-DT-001}/targets_mech_${SRC_DATA}${TGT_SUFFIX:-}_attn"}
