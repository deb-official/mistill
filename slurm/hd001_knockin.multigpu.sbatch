#!/bin/bash
#SBATCH --job-name=hd001ki4
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:h200:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
#
# HD-001 pass 2 on multigpu: N_LANES independent single-GPU processes on one node, one shard
# each (--shard i/N_LANES). Same per-note done-marker as the single-GPU shards, so this and
# slurm/hd001_knockin.sbatch can be queued together as hedges.
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"
PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
N=${N_LANES:-4}
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"
echo "[$(date -Is)] HD-001 pass 2, $N lanes on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ',')"
pids=()
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i python scripts/knockin_bins.py \
    --model "$DURABLE/models/${MODEL_NAME:-Qwen3-14B}" \
    --data "$DURABLE/data/mimic4/${SRC_DATA:-tr006}" \
    --run-dir "$DURABLE/artifacts/${SRC_RUN:-TR-006}" \
    --out "$DURABLE/artifacts/${OUT_NAME:-HD-001}" \
    --stop-after "${STOP_AFTER:-26400}" --shard "$i/$N" ${EXTRA_ARGS:-} \
    > "/scratch/$USER/mistill/slurmlogs/hd001ki4.${SLURM_JOB_ID}.lane$i.out" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "[$(date -Is)] lanes exited rc=$rc; done: $(ls "$DURABLE/artifacts/${OUT_NAME:-HD-001}"/*/pass2.done 2>/dev/null | wc -l) notes"
exit $rc
