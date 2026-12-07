#!/bin/bash
#SBATCH --job-name=dt005g1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 gate 1 (the author's gates, 2026-10-28; record §6.5): validate the corrected assay for ONE task -- the teacher's r1 first-mention
# ranking on the development ranking batch (EURLEX b0; programming the b0 + b2 view), through null_view.py (inputs without a NULL baseline
# left out, counted), the contrast at the trace site; the calibration on the disjoint b1 -- knock-in / necessity at k = 8 / 40 against
# count-matched random and bottom heads, with the all-heads ceiling (knockin_bins --no-attr) -- the reader per kind; the read-back on b1
# (P2C top-40 against the P2C bottom-40, the P2 top-40 and random heads). The verdict bands are the record's §1.5 (CALIBRATED: ranked - random
# > 0 with the 95% interval above 0 and both split halves positive, ceiling |all - clean| median < 0.05 nat, >= 50% of P2C events
# evaluable); if the assay does not separate the heads from the controls or support is inadequate, the pilot pauses (the author's §4).
#   TASK=eurlex sbatch -p b200-devel --export=ALL scripts/dt005/gate1_teacher.sbatch       (TASK = eurlex | bigcodebench)
# Works on a rented box (bash; MISTILL_DURABLE / MISTILL_ROOT). Every stage skips on content.
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; SM="$D/models/Qwen3-14B"; source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
TASK="${TASK:?eurlex|bigcodebench}"
case "$TASK" in
  eurlex)       T=eurlex_to_r1; DS=eurlex57k; RB=b0; TR="$A/DT-005/eurlex/TR-b0"; TA="$A/DT-005/eurlex/TR-b1" ;;
  bigcodebench) T=bigcodebench_tci_r1; DS=bigcodebench; RB=b02; TR="$A/DT-005/bigcodebench/TR-b02"; TA="$A/DT-005/bigcodebench/TR-b1" ;;
  codiesp)      T=codiesp; DS=codiesp; RB=b0; TR="$A/DT-005/codiesp/TR-b0"; TA="$A/DT-005/codiesp/TR-b1" ;;   # DT-006 step 2: site "trace" = reasoning mentions (tasks/codiesp.py)
  *) echo "TASK must be eurlex or bigcodebench"; exit 2 ;;
esac
O="$A/DT-005/$T"; RD="$D/data/$DS/screen/$RB"; AD="$D/data/$DS/screen/b1"; HR="$O/HD-rank-$RB"; HA="$O/HD-assess-b1"; mkdir -p "$O"
tlog () { echo "{\"task\": \"$T\", \"tag\": \"gate1\", \"step\": \"$1\", \"wall_s\": $2, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] gate 1 $T on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
test -s "$SM/config.json" -a -s "$RD/manifest.jsonl" -a -s "$AD/manifest.jsonl" -a -d "$TR/examples" -a -d "$TA/examples" || { echo "inputs missing"; exit 2; }
NR=$(wc -l < "$RD/manifest.jsonl")
if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$SM" --data "$RD" --run-dir "$TR" --out "$HR" --mode full --yarn-factor 1.0 --split dev --event-mode char; echo "attribution rc=$?"; tlog rank $(( $(date +%s) - t ))
fi
V="$O/HD-rank-$RB.nullview"; python scripts/dt005/null_view.py "$HR" "$V"
python scripts/read_attribution.py --contrast --run-dir "$V" --out "$HR/head_sets_contrast_trace.json" --site trace > "$HR/CONTRAST_trace.log" 2>&1; echo "contrast rc=$?"
grep -n "CONTRAST P2\|BH at\|calibration\|notes" "$HR/CONTRAST_trace.log" | head -10
if [ ! -s "$O/CAUSAL_b1_P2C.json" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$SM" --data "$AD" --run-dir "$TA" --out "$HA" --sets "$HR/head_sets_contrast_trace.json" --yarn-factor 1.0 --split dev --bins 8,40 --no-attr --site trace --event-mode char; echo "knockin rc=$?"; tlog calibrate $(( $(date +%s) - t ))
  for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --out "$O/CAUSAL_b1_$K"; done
fi
if [ ! -s "$O/READBACK_b1/READBACK.json" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/dt005/screen_readback.py --task $T --site trace --model "$SM" --data "$AD" --run-dir "$TA" --sets "$HR/head_sets_contrast_trace.json" --out "$O/READBACK_b1"; echo "readback rc=$?"; tlog readback $(( $(date +%s) - t ))
fi
echo "[$(date -Is)] DT005_GATE1_DONE $T"
