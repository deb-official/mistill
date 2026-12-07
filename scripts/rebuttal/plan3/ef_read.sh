#!/bin/bash
# DT-003 A1: read one tag's evidence-flip outputs (behavioural arms under $A/<tag>/gen/*, HF roots under $A/<tag>/hf/*)
# with ef_score.py and read_ef.py; arm names map to the memo's labels (teacher / mistill / cotkd / ...). CPU only; run
# inside `srun -p cpu -c 4 --mem=16G` on AICR. Prints numbers; writes $A/<tag>/{score_behav.json, read_ef.json, read_ef.md}.
#   source slurm/site-aicr.sh; srun -p cpu -c 4 --mem=16G bash scripts/rebuttal/plan3/ef_read.sh smoke_dev3 ef_smoke3 [LEDGER]
set -euo pipefail
: "${MISTILL_DURABLE:?source slurm/site-aicr.sh first}"
TAG="${1:?tag}"; PREFIX="${2:?set prefix}"; LEDGER="${3:-}"
D="$MISTILL_DURABLE"; A="$D/artifacts/REBUTTAL/A1/$TAG"
source "$D/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$D/repo"
label() { case "$1" in teacher) echo teacher ;; Qwen3-4B__mech__s0) echo mistill ;; Qwen3-4B__vanilla_bf16__s0) echo cotkd ;;
                       Qwen3-4B__mech_fp32_l0.01__s0) echo mistill_fp32 ;; Qwen3-4B__vanilla__s0) echo cotkd_fp32 ;;
                       Qwen3-4B__mech_uniform_t1__s0) echo generic ;; *) echo "$1" ;; esac; }
LED=(); [ -n "$LEDGER" ] && LED=(--ledger "$LEDGER" --accepted-only)
B=(); for d in "$A"/gen/*/; do [ -d "$d" ] || continue; B+=(--arm "$(label "$(basename "$d")")=$d"); done
H=(); for d in "$A"/hf/*/; do [ -d "$d" ] || continue; H+=(--hf "$(label "$(basename "$d")")=$d"); done
INV="$D/data/mimic4/${PREFIX}_original/inventory.json"
if [ ${#B[@]} -gt 0 ]; then
  python scripts/rebuttal/ef_score.py --cases "$A/cases.jsonl" --inventory "$INV" "${B[@]}" --pair mistill:cotkd --power 0.1,0.2,0.3 --n-available 30 "${LED[@]}" --out "$A/score_behav.json"
fi
BB=(); for x in "${B[@]}"; do [ "$x" = --arm ] && BB+=(--behav) || BB+=("$x"); done
python scripts/rebuttal/read_ef.py --cases "$A/cases.jsonl" --inventory "$INV" "${BB[@]}" "${H[@]}" --pair mistill:cotkd "${LED[@]}" --out "$A/read_ef.json" --md "$A/read_ef.md"
echo "timing (vLLM):"; for d in "$A"/gen/*/timing.json; do [ -f "$d" ] && python -c "import json,sys; t=json.load(open('$d')); t=t if isinstance(t,list) else [t]; print('  $(basename "$(dirname "$d")")', [{k:x[k] for k in ('load_s','gen_s','n_generations','gen_tokens','gen_tok_per_s')} for x in t])"; done
echo "timing (HF):"; for d in "$A"/hf/*/timing.jsonl; do [ -f "$d" ] || continue; python - "$d" <<'PY'
import json, sys, statistics
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print("  ", sys.argv[1].split("/")[-2], len(rows), "generations;", "prefill s median", statistics.median(r["prefill_s"] for r in rows), "; steps/s median", statistics.median(r["steps_per_s"] for r in rows), "; wall s total", round(sum(r["wall_s"] for r in rows)), "; steps median", statistics.median(r["steps"] for r in rows))
PY
done
true
