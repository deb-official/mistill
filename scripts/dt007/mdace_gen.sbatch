#!/bin/bash
#SBATCH --job-name=dt007Egen
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%j.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%j.err
# DT-007 Stage E (PLAN/DT-007-EXPLAIN.md §7 item 3): the teacher's MDACE traces.
#   MODE=gen SHARD=i/n  scripts/vllm_generate.py at TR-008's decoding (T 0.6 / top-p 0.95 / top-k 20 / per-example seed / 16,384 new
#                       tokens / thinking) with YaRN x2 -> $A/DT-007/E/teacher/GEN-mdace/generations (resumable by file; --stop-after)
#   MODE=pack (cpu)     scripts/dt002/tr009_pack.py (TR-008's validity fields) -> examples/<ex>/{trace.txt, record.json}, then
#                       PACK_SUMMARY.json: counts, validity, the teacher's micro-F1 against the MDACE gold (numbers only)
# The traces quote the notes: the tree is DUA storage (umask 077).
#   cd ${AICR_DURABLE}/repo && MODE=gen SHARD=0/2 sbatch -p rtx-batch,rtx-devel --export=ALL scripts/dt007/mdace_gen.sbatch
#   MODE=pack sbatch -p cpu --gres=none --mem=16G --dependency=afterok:<gen jobs> --export=ALL scripts/dt007/mdace_gen.sbatch
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; S="$D/data/mimic3/mdace/k"; R="$A/DT-007/E/teacher/GEN-mdace"; M="$D/models/Qwen3-14B"
umask 077; cd "$D/repo"; mkdir -p "$R"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false
MODE="${MODE:?gen or pack}"
echo "[$(date -Is)] DT-007 E teacher traces MODE=$MODE ${SHARD:+SHARD=$SHARD} on $(hostname) commit $(git rev-parse --short HEAD)"
if [ "$MODE" = gen ]; then
  module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
  # 1624959 died in FlashInfer's sampler JIT (no ninja / nvcc on the AICR nodes): vLLM's PyTorch top-k / top-p sampler instead, the
  # same decoding parameters and per-example seeds (every read is teacher-forced: the sampler enters no measurement, D9); ninja on PATH
  export VLLM_USE_FLASHINFER_SAMPLER=0 PATH="$D/envs/opd/bin:$PATH"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
  "$D/envs/opd/bin/python" scripts/vllm_generate.py --model "$M" --data "$S" --split test --out "$R" --thinking --max-new-tokens 16384 \
    --yarn-factor 2.0 --chunk 50 --stop-after "${STOP_AFTER:-12600}" ${SHARD:+--shard "$SHARD"}; r=$?
  echo "[$(date -Is)] gen rc=$r generations=$(ls "$R/generations/" 2>/dev/null | grep -c '\.txt$') / $(wc -l < "$S/manifest.jsonl")"
  echo "[$(date -Is)] DT007_EGEN_DONE rc=$r"; exit $r
fi
ng=$(ls "$R/generations/" 2>/dev/null | grep -c '\.txt$'); nm=$(wc -l < "$S/manifest.jsonl")
[ "$ng" -lt "$nm" ] && { echo "[$(date -Is)] INCOMPLETE generations $ng / $nm: not packing (resubmit MODE=gen)"; exit 2; }
source "$D/envs/mistill/bin/activate"
python scripts/dt002/tr009_pack.py --data "$S" --run "$R" --model "$M" --run-id DT-007-E-teacher; r=$?
python - "$S" "$R" <<'EOF'
import json, sys
from pathlib import Path
S, R = Path(sys.argv[1]), Path(sys.argv[2])
man = [json.loads(l) for l in (S / "manifest.jsonl").read_text().splitlines()]
recs = [json.loads((R / "examples" / m["example_id"] / "record.json").read_text()) for m in man if (R / "examples" / m["example_id"] / "record.json").exists()]
tp = sum(len(set(r["pred"]) & set(r["gold"])) for r in recs); npred = sum(len(set(r["pred"])) for r in recs); ngold = sum(len(set(r["gold"])) for r in recs)
p, rc = tp / max(npred, 1), tp / max(ngold, 1)
med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
summ = {"rule": "PLAN/DT-007-EXPLAIN.md §7 item 3", "manifest": len(man), "packed": len(recs),
        "think_closed": sum(r["think_closed"] for r in recs), "answer_valid": sum(r["answer_valid"] for r in recs),
        "degenerate": sum(r["degenerate"] for r in recs), "hit_token_cap": sum(r["hit_token_cap"] for r in recs),
        "n_prompt_tokens_median": med([r["n_prompt_tokens"] for r in recs if r.get("n_prompt_tokens")]),
        "n_gen_tokens_median": med([r["n_gen_tokens"] for r in recs]),
        "teacher_micro_f1_vs_mdace_gold": round(2 * p * rc / max(p + rc, 1e-12), 4), "micro_p": round(p, 4), "micro_r": round(rc, 4)}
out = R / "PACK_SUMMARY.json"
if out.exists():
    print(f"exists, not overwritten: {out}")
else:
    out.write_text(json.dumps(summ, indent=1))
print(json.dumps(summ))
EOF
echo "[$(date -Is)] DT007_EPACK_DONE rc=$r"; exit $r
