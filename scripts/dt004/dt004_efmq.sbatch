#!/bin/bash
#SBATCH --job-name=dt004ef
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 7 (memo B2 §1b §8 step 3): the EF-MQ behavioural half for ONE model — vLLM, the four conditions (original, flipped, irrelevant,
# control) x N = 4 samples per (pair, condition), pair-generation seed = 0 + 1000 x case index + k (shared across conditions and arms), cap
# 16,384, YaRN off -> REBUTTAL/B2/ef_mq_behav/<NAME>/<cond>/. The built set holds 17 cases; the frozen cohort is 16 (FROZEN.txt) — the readers
# take `--ledger approval_ledger.csv --accepted-only`, so the rejected case's generations are never read. MODEL = `base` or a run name.
# Refuses unless ef_generate / vllm_generate match ARTIFACTS.lock.json and FROZEN.txt exists. DRY=1 prints the command.
#   sbatch -p rtx-batch -J dt004ef_<name> --export=ALL,MODEL=Qwen3-4B__mech_mq_l0.01__s0 scripts/dt004/dt004_efmq.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; B="$A/REBUTTAL/B2"
M="${MODEL:?base | <run name under DT-004/runs>}"
if [ "$M" = base ]; then MP="$D/models/Qwen3-4B"; NAME="Qwen3-4B__base_mq"; else MP="$A/DT-004/runs/$M/final"; NAME="$M"; fi
OUT="$B/ef_mq_behav/$NAME"
[ -f "$MP/config.json" ] || { echo "no model at $MP"; exit 2; }
[ -f "$B/ef_mq/FROZEN.txt" ] || { echo "EF-MQ not frozen"; exit 2; }
source "$D/envs/mistill/bin/activate"
python - "$A" <<'PY' || { echo "ARTIFACTS.lock check failed; not running"; [ -n "${DRY:-}" ] || exit 3; }
import hashlib, json, sys
from pathlib import Path
L = json.loads((Path(sys.argv[1]) / "DT-004/ARTIFACTS.lock.json").read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [f for f in ("scripts/rebuttal/ef_generate.py", "scripts/rebuttal/ef_common.py", "scripts/vllm_generate.py") if sha(f) != L["code_sha256"][f]]
print("ARTIFACTS.lock check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
echo "[$(date -Is)] EF-MQ behaviour $NAME on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) commit $(git rev-parse --short HEAD) -> $OUT"
( source slurm/vllm_env.sh
  ${DRY:+echo} python scripts/rebuttal/ef_generate.py --model "$MP" --yarn-factor 1.0 --data-root "$D/data/musique" --set-prefix ef_mq \
    --n-samples 4 --out "$OUT" --max-new-tokens 16384 --conds original,flipped,irrelevant,control ); rc=$?
[ -n "${DRY:-}" ] && exit 0
echo "[$(date -Is)] behaviour rc $rc; files $(find "$OUT" -name '*.txt' -path '*generations*' | wc -l) / $((17 * 4 * 4)); DT004_EFMQ_DONE"
