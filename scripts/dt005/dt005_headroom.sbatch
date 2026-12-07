#!/bin/bash
#SBATCH --job-name=dt005h
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 screen, additional test 1 (record §1.7): STUDENT HEADROOM at the teacher's contrastive events, for one task and one
# untrained student (STUDENT = Qwen3-4B | SmolLM3-3B): (a) M1 -- teacher-forced margin agreement at the teacher's P2 / P2C events
# (eval_mechanism.py; events re-derived under the student's tokenizer) on the ranking and assessment batches, plus the teacher's own
# M1 as the reference; (b) the student's OWN heads: attribution on the ranking batch's teacher traces -> contrast -> knock-in /
# necessity of those sets vs random / bottom on the assessment batch (--no-attr) -> screen_causal_read. Development only.
#   TASK=eurlex RTAG=b0 ATAG=b1 STUDENT=Qwen3-4B DATA_ROOT=$D/data/eurlex57k/screen sbatch -p rtx-batch --export=ALL scripts/dt005/dt005_headroom.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"
TASK="${TASK:?}"; RTAG="${RTAG:?}"; ATAG="${ATAG:?}"; ROOT="${DATA_ROOT:?}"; S="${STUDENT:-Qwen3-4B}"
OUT="$A/DT-005/$TASK"; RD="$ROOT/$RTAG"; AD="$ROOT/$ATAG"; TRR="$OUT/TR-$RTAG"; TRA="$OUT/TR-$ATAG"
SM="$D/models/$S"; MODE=$([ "$S" = "SmolLM3-3B" ] && echo token || echo char)
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
tlog () { echo "{\"task\": \"$TASK\", \"tag\": \"headroom-$S\", \"step\": \"$1\", \"wall_s\": $2, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] dt005 headroom $TASK $S on $(hostname) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
for B in "$RTAG:$RD:$TRR" "$ATAG:$AD:$TRA"; do IFS=: read -r tag dd tt <<< "$B"
  [ -f "$OUT/M1-$S-$tag/mechanism.json" ] || { t=$(date +%s); PYTHONPATH="$HFPP" python scripts/eval_mechanism.py --task "$TASK" --model "$SM" --data "$dd" --traces "$tt" --split dev --out "$OUT/M1-$S-$tag" --event-mode $MODE; tlog "m1_$tag" $(( $(date +%s) - t )); }
done
[ -f "$OUT/M1-Qwen3-14B-$RTAG/mechanism.json" ] || PYTHONPATH="$HFPP" python scripts/eval_mechanism.py --task "$TASK" --model "$D/models/Qwen3-14B" --data "$RD" --traces "$TRR" --split dev --out "$OUT/M1-Qwen3-14B-$RTAG"
HR="$OUT/HD-S-$S-rank-$RTAG"; HA="$OUT/HD-S-$S-assess-$ATAG"
NR=$(wc -l < "$RD/manifest.jsonl"); NA=$(wc -l < "$AD/manifest.jsonl")
if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task "$TASK" --model "$SM" --data "$RD" --run-dir "$TRR" --out "$HR" --mode full --yarn-factor 1.0 --split dev --event-mode $MODE; echo "student attribution rc=$?"; tlog s_attribution $(( $(date +%s) - t ))
fi
python scripts/read_attribution.py --contrast --run-dir "$HR" --out "$HR/head_sets_contrast.json" > "$HR/CONTRAST.log" 2>&1; echo "contrast rc=$?"; grep -n "CONTRAST P2\|BH at\|calibration" "$HR/CONTRAST.log" | head -8
NKI=${KI_LIMIT:-$NA}; [ "$NKI" -gt "$NA" ] && NKI=$NA   # KI_LIMIT: the first n assessment inputs (your §4: up to 30 eligible units)
if [ "$(ls "$HA/"*/pass2.done 2>/dev/null | wc -l)" -lt "$NKI" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task "$TASK" --model "$SM" --data "$AD" --run-dir "$TRA" --out "$HA" --sets "$HR/head_sets_contrast.json" --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site final ${KI_LIMIT:+--limit $KI_LIMIT} --event-mode $MODE; echo "student knockin rc=$?"; tlog s_knockin $(( $(date +%s) - t ))
fi
for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --out "$OUT/CAUSAL-S-$S-${ATAG}_$K"; done
python - "$OUT" "$S" "$RTAG" "$ATAG" <<'PY'
import json, sys
out, s, r, a = sys.argv[1:]
for tag in (f"M1-Qwen3-14B-{r}", f"M1-{s}-{r}", f"M1-{s}-{a}"):
    try:
        j = json.load(open(f"{out}/{tag}/mechanism.json"))
        print(tag, {k: (j[k]["n_events"], round(j[k]["frac_positive"], 3), round(j[k]["median_margin"], 2)) for k in j if isinstance(j[k], dict) and "n_events" in j[k]})
    except Exception as e:
        print(tag, "missing", e)
PY
echo "[$(date -Is)] DT005_HEADROOM_DONE $TASK $S"
