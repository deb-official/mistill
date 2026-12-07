#!/bin/bash
#SBATCH --job-name=dt005pp
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 programming pilot, preparation (the author's gates 3-4, 2026-10-28; record §6.5), after gate 1 passed (CHAR_LOCK.json exists):
# the teacher's traces on the frozen 2,000 KodCode items (kodcode/train2k; the frozen Stage B decoding), packed, the ACTUAL r1 event yield
# (EVENTS_train2k.json), the logit targets (top-32), the first-mention mech targets from gate 1's teacher r1 sets (k 40, site trace), the
# no-event list (those items train on L_CoT only, in every arm), and the student pools from the untrained Qwen3-4B's r1 ranking (gate 1's
# base eval). Every stage skips on content. Then pilot_lock.py writes the lock before any training.
#   sbatch -p multigpu --gres=gpu:h200:1 --export=ALL scripts/dt005/pilot_prep.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; P="$A/DT-005/pilot"; K="$D/data/bigcodebench/kodcode/train2k"; R="$P/TR-train2k"; T=bigcodebench_tci_r1
TM="$D/models/Qwen3-14B"; TS="$A/DT-005/$T/HD-rank-b02/head_sets_contrast_trace.json"; SS="$P/eval/base/HD-rank-b02/head_sets_contrast_trace.json"
source "$D/envs/mistill/bin/activate"; VPY="$D/envs/opd/bin/python"
[ -s "$A/DT-005/CHAR_LOCK.json" ] || { echo "gate 1 has not passed (no CHAR_LOCK.json): not preparing the pilot"; exit 3; }
for f in "$K/manifest.jsonl" "$K/api_kinds.json" "$TS" "$SS"; do [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
tlog () { echo "{\"task\": \"pilot\", \"tag\": \"prep\", \"step\": \"$1\", \"wall_s\": $2, \"n\": ${3:-0}, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] pilot prep on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null)"
N=$(wc -l < "$K/manifest.jsonl")
if [ "$(ls "$R/generations/"*.txt 2>/dev/null | wc -l)" -lt "$N" ]; then
  t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$TM" --data "$K" --split train --out "$R" --thinking --max-new-tokens 16384 --yarn-factor 1.0 --chunk 50; echo "teacher gen rc=$?"; tlog teacher_gen $(( $(date +%s) - t )) $N
fi
python scripts/dt005/pack_screen.py --task bigcodebench --data "$K" --run "$R" --model "$TM" --max-new-tokens 16384 > "$R/PACK.log" 2>&1; echo "pack rc=$?"; tail -4 "$R/PACK.log"
[ -s "$P/EVENTS_train2k.json" ] || python scripts/dt005/screen_events.py --task $T --data "$K" --run "$R" --model "$TM" --out "$P/EVENTS_train2k.json" > /dev/null
t=$(date +%s); python scripts/precompute_targets.py --task $T --model "$TM" --data "$K" --traces "$R" --out "$P/targets_train2k" --split train; echo "logit targets rc=$?"; tlog targets_logit $(( $(date +%s) - t )) $N
t=$(date +%s); python scripts/precompute_targets.py --task $T --model "$TM" --data "$K" --traces "$R" --out "$P/targets_mech_train2k" --split train \
  --mech --head-sets "$TS" --k 40 --site trace; echo "mech targets rc=$?"; tlog targets_mech $(( $(date +%s) - t )) $N
python scripts/dt005/mech_no_events_task.py --task $T --site trace --data "$K" --traces "$R" --mech-dir "$P/targets_mech_train2k" --model "$TM"; echo "no_events rc=$?"
[ -s "$P/pools/mistill_hd.json" ] || python scripts/dt005/pilot_pools.py --task $T --head-sets "$SS" --model "$D/models/Qwen3-4B" --out "$P/pools"
python - "$P" <<'PY'
import json, sys
from pathlib import Path
P = Path(sys.argv[1]); rows = json.loads((P / "EVENTS_train2k.json").read_text())["rows"]
ne = json.loads((P / "targets_mech_train2k" / "no_events.json").read_text())
p2c = [r.get("P2C_trace", 0) for r in rows]; p2 = [r.get("P2_trace", 0) for r in rows]
print(f"train2k: {len(rows)} items; first-mention P2C in {sum(1 for x in p2c if x > 0)} (events {sum(p2c)}); first-mention P2 in {sum(1 for x in p2 if x > 0)}"
      f" (events {sum(p2)}); no first-mention event: {len(ne['ids'])} of {ne['n_usable']} usable ({ne['counts']}); with mech targets {ne['n_with_targets']}")
PY
echo "[$(date -Is)] DT005_PILOT_PREP_DONE"
