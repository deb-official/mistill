#!/bin/bash
#SBATCH --job-name=dtpack
#SBATCH --partition=multigpu
#SBATCH --gres=gpu:h200:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --array=1-2%1
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A_%a.out
# Several independent DT runs in ONE Slurm job, one per GPU (Explorer's multigpu QOS allows
# 8 GPUs but only 4 jobs per user, so single-GPU jobs leave the quota idle). Each run is the
# same resumable `train_student.py` / `eval_student.py` invocation the single-run job files
# make, with its own log under slurmlogs/pack/<RUN_NAME>.log; a finished run exits at once,
# so the array chain resumes whatever a wall-time kill left unfinished.
#
#   PACK = one spec per line (newline-separated), each a list of KEY=VALUE words:
#     KIND=train RUN_NAME=Qwen3-4B__mech__s0 STUDENT=Qwen3-4B ARM=mech SEED=0 THINKING=1 KL_MODE=topk YARN_FACTOR=2.0
#     KIND=eval  RUN_NAME=Qwen3-4B__mech__s0 MODEL_PATH=<abs path> SPLIT=test THINKING=1 EVENT_MODE=char YARN_FACTOR=2.0
#     KIND=traineval ... (train, then the test evaluation of runs/<RUN_NAME>/final in the same GPU slot)
#   Up to as many specs as GPUs requested; extra specs run when a GPU frees.
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"
mkdir -p "$PROJ/slurmlogs/pack"
NG=$(nvidia-smi -L | wc -l)
echo "[$(date -Is)] pack on $(hostname): $NG GPUs, commit $(git rev-parse --short HEAD)"
mapfile -t SPECS < <(printf '%s\n' "${PACK:?set PACK}" | sed '/^\s*$/d')
run_one() {   # run_one <gpu index> <spec>
  local gpu=$1; shift; local spec="$*"
  local kind name; kind=$(echo "$spec" | tr ' ' '\n' | sed -n 's/^KIND=//p'); name=$(echo "$spec" | tr ' ' '\n' | sed -n 's/^RUN_NAME=//p')
  echo "[$(date -Is)] gpu $gpu: $kind $name"
  case "$kind" in
    train) env $spec CUDA_VISIBLE_DEVICES=$gpu bash slurm/dt_train_body.sh >> "$PROJ/slurmlogs/pack/$name.train.log" 2>&1 ;;
    eval)  env $spec CUDA_VISIBLE_DEVICES=$gpu bash slurm/dt_eval_body.sh >> "$PROJ/slurmlogs/pack/$name.eval.log" 2>&1 ;;
    traineval)                                       # train, then evaluate the final checkpoint on the test split in the same slot
      env $spec CUDA_VISIBLE_DEVICES=$gpu bash slurm/dt_train_body.sh >> "$PROJ/slurmlogs/pack/$name.train.log" 2>&1 &&
      env $spec MODEL_PATH="$DURABLE/artifacts/DT-000/runs/$name/final" SPLIT=test CUDA_VISIBLE_DEVICES=$gpu bash slurm/dt_eval_body.sh >> "$PROJ/slurmlogs/pack/$name.eval.log" 2>&1 ;;
    *) echo "bad KIND in: $spec"; return 1 ;;
  esac
  echo "[$(date -Is)] gpu $gpu: $kind $name exit $?"
}
i=0; pids=(); gpus=()
for spec in "${SPECS[@]}"; do
  while [ "${#pids[@]}" -ge "$NG" ]; do            # every GPU busy: wait for any run to finish, free its GPU
    for k in "${!pids[@]}"; do
      if ! kill -0 "${pids[$k]}" 2>/dev/null; then wait "${pids[$k]}"; unset "pids[$k]" "gpus[$k]"; fi
    done
    pids=("${pids[@]}"); gpus=("${gpus[@]}"); [ "${#pids[@]}" -ge "$NG" ] && sleep 30
  done
  free=$(comm -23 <(seq 0 $((NG - 1)) | sort) <(printf '%s\n' "${gpus[@]:-}" | sort) | head -1)
  run_one "$free" $spec & pids+=($!); gpus+=("$free")
done
wait
echo "[$(date -Is)] pack done"
