#!/bin/bash
#SBATCH --job-name=dt004ev
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 7 (memo B2 §1b §3, §7): the reserved native-QA evaluation of ONE model on all 1,610 `mq_eval` questions (split `test`; every
# question in the denominator), vLLM on an RTX Pro 6000 (the backend of every DT-004 evaluation), seed 0 (per-question seed = index), then
# `verify_eval` on this job's own log -> DT-004/eval/<NAME>_test/ (+ _verify/<NAME>_test.json). MODEL = `base` (the untrained Qwen3-4B) or a
# run name under DT-004/runs (its final/). Refuses unless the evaluator matches ARTIFACTS.lock.json and LOCK.json pins mq_eval's ids (checked by
# sha256 of the rendered manifest order). Resumable (eval_student generates only the missing ids). DRY=1 prints the command.
#   sbatch -p rtx-batch -J dt004ev_<name> --export=ALL,MODEL=Qwen3-4B__mech_mq_l0.01__s0 scripts/dt004/dt004_eval.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; VPY="$D/envs/opd/bin/python"; source "$D/envs/mistill/bin/activate"
M="${MODEL:?base | <run name under DT-004/runs>}"; DATA="$D/data/musique/mq_eval"
if [ "$M" = base ]; then MP="$D/models/Qwen3-4B"; NAME="Qwen3-4B__base_mq"; else MP="$A/DT-004/runs/$M/final"; NAME="$M"; fi
OUT="$A/DT-004/eval/${NAME}_test"; LOG="/scratch/$USER/mistill/slurmlogs/${SLURM_JOB_NAME}.${SLURM_JOB_ID}.out"
[ -f "$MP/config.json" ] || { echo "no model at $MP"; exit 2; }
python - "$A" "$DATA" <<'PY' || { echo "lock check failed; not evaluating"; [ -n "${DRY:-}" ] || exit 3; }
import hashlib, json, sys
from pathlib import Path
A, data = Path(sys.argv[1]), Path(sys.argv[2])
L = json.loads((A / "DT-004/ARTIFACTS.lock.json").read_text()); K = json.loads((A / "DT-004/LOCK.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [f for f in ("scripts/eval_student.py", "scripts/vllm_generate.py") if sha(f) != L["code_sha256"][f]]
ids = [json.loads(l)["example_id"] for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
if hashlib.sha256("\n".join(ids).encode()).hexdigest() != K["sets"]["mq_eval"]["ids_sha256"] or len(ids) != K["sets"]["mq_eval"]["n"]: bad.append("mq_eval ids")
print("lock check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
echo "[$(date -Is)] mq_eval $NAME on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) commit $(git rev-parse --short HEAD) -> $OUT"
${DRY:+echo} python scripts/eval_student.py --task musique --model "$MP" --data "$DATA" --traces "$A/TR-011-none" --split test \
  --out "$OUT" --thinking --max-new-tokens 16384 --yarn-factor 1.0 --vllm-python "$VPY" --seed 0
rc=$?; [ -n "${DRY:-}" ] && exit 0; echo "[$(date -Is)] eval rc $rc"
python scripts/dt004/verify_eval.py --eval-dir "$OUT" --data "$DATA" --split test --model "$MP" --log "$LOG" --record "$A/DT-004/eval/_verify/${NAME}_test.json"; vrc=$?
echo "[$(date -Is)] $NAME $(python -c "import json;m=json.load(open('$OUT/metrics.json'));print('F1',round(m['answer_f1'],4),'EM',round(m['answer_em'],4),'valid',round(m['answer_valid_rate'],4),'n',m['n'])" 2>/dev/null) verify rc $vrc; DT004_EVAL_DONE"
