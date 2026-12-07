#!/bin/bash
#SBATCH --job-name=dt004tr
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-004 Stage 5 (memo B2 §1b §3, §7, §13, §14): render one locked set and generate the teacher's traces on it (Qwen3-14B, thinking, temp
# 0.6 / top-p 0.95 / top-k 20, cap 16,384, YaRN off; per-question seed = 0 + index), then pack (+ event yields). SET:
#   train2k  the 2,000 training ids of DT-004/LOCK.json (order_v2 prefix; the rendered ids are checked against the lock) -> TR-011-train2k
#   rank     mq_rank (102) -> TR-011-rank            val  mq_val (1,203) -> TR-011-val
#   pairs    the 385 two-hop mq_pairs screening bases, ORIGINAL questions only (the declared pre-freeze eligibility exception) -> TR-011-pairs-orig
#   for s in train2k rank val pairs; do sbatch -p rtx-batch -t 06:00:00 -J dt004tr_$s --export=ALL,SET=$s scripts/dt004/dt004_traces.sbatch; done
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.$SLURM_JOB_ID" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.$SLURM_JOB_ID"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; M="$D/data/musique"; LOCK="$A/DT-004/LOCK.json"; TEACHER="$D/models/Qwen3-14B"; VPY="$D/envs/opd/bin/python"
source "$D/envs/mistill/bin/activate"; SET="${SET:?train2k|rank|val|pairs}"
[ -f "$LOCK" ] || { echo "no $LOCK: Stage 5 needs the verified lock"; exit 2; }
case "$SET" in
  train2k) NAME=mq_train2k; SPLIT=train; RENDER=(--sets mq_train --order "$M/split_v1_orders/mq_train_order_v2.json" --order-key order --limit 2000 --name mq_train2k);;
  rank)    NAME=mq_rank;    SPLIT=train; RENDER=(--sets mq_rank);;
  val)     NAME=mq_val;     SPLIT=train; RENDER=(--sets mq_val);;
  pairs)   NAME=mq_pairs_screen; SPLIT=test
           python -c "import json; L=json.load(open('$LOCK')); json.dump({'screen': L['sets']['ef_mq_screening']['ids']}, open('$A/DT-004/ef_mq_screening_order.json','w'))"
           RENDER=(--sets mq_pairs --order "$A/DT-004/ef_mq_screening_order.json" --order-key screen --name mq_pairs_screen);;
  *) echo "unknown SET $SET"; exit 2;;
esac
DATA="$M/$NAME"; TR="$A/TR-011-${SET/pairs/pairs-orig}"
echo "[$(date -Is)] DT-004 Stage-5 traces SET=$SET on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD) -> $DATA, $TR"
[ -f "$DATA/manifest.jsonl" ] || python scripts/dt004/build_musique_sets.py render --out "$M" "${RENDER[@]}"
grep -q '"prompt_version": "v2"' "$DATA/manifest.jsonl" || { echo "manifest is not prompt v2"; exit 2; }
python - <<PY || exit 3
import json
L = json.load(open("$LOCK")); ids = [json.loads(l)["example_id"] for l in open("$DATA/manifest.jsonl") if l.strip()]
want = {"train2k": L["sets"]["mq_train_ids"]["ids"], "pairs": L["sets"]["ef_mq_screening"]["ids"]}.get("$SET")
n = {"rank": L["sets"]["mq_rank"]["n"], "val": L["sets"]["mq_val"]["n"]}.get("$SET")
assert (want is None or ids == want) and (n is None or len(ids) == n), f"rendered ids differ from the lock ({len(ids)})"
print(f"rendered {len(ids)} ids match the lock")
PY
N=$(wc -l < "$DATA/manifest.jsonl")
if [ "$(ls "$TR/generations/"*.txt 2>/dev/null | wc -l)" -lt "$N" ]; then
  "$VPY" scripts/vllm_generate.py --model "$TEACHER" --data "$DATA" --split "$SPLIT" --out "$TR" --thinking --max-new-tokens 16384 --yarn-factor 1.0 --chunk 50 --seed 0
fi
python scripts/dt004/pack_traces.py --data "$DATA" --run "$TR" --model "$TEACHER" --max-new-tokens 16384 | tee "$TR/PACK.txt"
[ "$SET" = pairs ] || python scripts/dt004/events_yield.py --data "$DATA" --run "$TR" --model "$TEACHER" --out "$A/REBUTTAL/B2/events_s5_$SET.json" > "$TR/EVENTS.txt" 2>&1
echo "[$(date -Is)] SET=$SET: $(ls "$TR/generations/"*.txt 2>/dev/null | wc -l) / $N traces; DT004_TRACES_DONE"
