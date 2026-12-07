#!/bin/bash
#SBATCH --job-name=ef_screen
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-003 A1 Stage 5b: the teacher's ELIGIBILITY-SCREEN traces on the EF-conf shortlist prompts (memo A1 §1.1 EF-conf row:
# run id TR-010e, Qwen3-14B, the vLLM path, TR-008's decoding -- temperature 0.6 / top-p 0.95 / top-k 20 / per-example seed
# from --seed 0 / 16,384 new tokens -- YaRN x2; events later by mistill.events inside ef_build_cases.py). Screen output only:
# never scored as a result, never compared with any arm. Resumable (vllm_generate.py skips finished examples); then
# `tr009_pack.py` writes examples/<ex>/{trace.txt, record.json} (ef_build_cases.py reads record["pred"]).
#   source slurm/site-aicr.sh (or site-explorer.sh); DATA=ef_conf_src RUN=TR-010e sbatch [-p multigpu --gres=gpu:h200:1] slurm/ef_screen.sbatch
set -euo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
cd "$PROJ/repo"
DATA="${DATA:-ef_conf_src}"; RUN="${RUN:-TR-010e}"; MODEL="${MODEL:-$DURABLE/models/Qwen3-14B}"
echo "[$(date -Is)] ef_screen $RUN on $DATA ($(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?}) commit $(git rev-parse --short HEAD 2>/dev/null || echo archive)"
[ -f "$DURABLE/data/mimic4/$DATA/manifest.jsonl" ] || { echo "FATAL: no $DATA manifest"; exit 2; }
( source slurm/vllm_env.sh
  python scripts/vllm_generate.py --model "$MODEL" --data "$DURABLE/data/mimic4/$DATA" --split "${SPLIT:-test}" --out "$DURABLE/artifacts/$RUN" \
    --thinking --max-new-tokens "${MAX_NEW:-16384}" --temperature 0.6 --top-p 0.95 --top-k 20 --seed 0 --yarn-factor "${YF:-2.0}" \
    --chunk "${CHUNK:-32}" --stop-after "${STOP_AFTER:-13000}" ${SHARD:+--shard "$SHARD"} ${LIMIT:+--limit "$LIMIT"} )
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
python scripts/dt002/tr009_pack.py --data "$DURABLE/data/mimic4/$DATA" --run "$DURABLE/artifacts/$RUN" --model "$MODEL" --run-id "$RUN" --max-new-tokens "${MAX_NEW:-16384}"
echo "[$(date -Is)] ef_screen $RUN: $(ls "$DURABLE/artifacts/$RUN/examples" | wc -l) examples packed; exit"
