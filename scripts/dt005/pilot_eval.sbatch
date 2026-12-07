#!/bin/bash
#SBATCH --job-name=dt005pe
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 programming pilot (record §6.5, the author's §7.6): the evaluation of ONE model -> $A/DT-005/pilot/eval/<RUN>/. RUN = a pilot
# run name (its runs/<RUN>/final) or "base" (the untrained Qwen3-4B, the reference on the r1 population). Teacher-forced on the TEACHER's
# traces at its r1 first-mention events (bigcodebench_tci_r1, site trace), as the paper's M4 protocol: (1) the model's OWN heads ranked on
# the ranking batch (the b0 + b2 view, combine_batches.py) -> head_sets_contrast_trace.json; (2) knock-in / necessity of those sets at
# k = 29 and 40 (k = 40 primary, 29 the prespecified sensitivity) against count-matched random and bottom heads on the disjoint
# assessment batch b1 (--no-attr) -> screen_causal_read per kind; (3) M1 margins at the teacher's events on b1; (4) native generations
# with the frozen decoding on b0 / b1 / b2 (180 dev tasks), packed -- pass@1 is executed on AICR in the sandbox (bcb/exec_runs.sh), never
# on this host. STEPS (default "rank assess m1 gen") picks stages; every stage skips on content. Works on a rented box (bash).
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; P="$A/DT-005/pilot"; B="$A/DT-005/bigcodebench"; S="$D/data/bigcodebench/screen"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; VPY="$D/envs/opd/bin/python"
RUN="${RUN:?run name or base}"; T=bigcodebench_tci_r1; STEPS="${STEPS:-rank assess m1 gen}"; has() { [[ " $STEPS " == *" $1 "* ]]; }
M=$([ "$RUN" = base ] && echo "$D/models/Qwen3-4B" || echo "$P/runs/$RUN/final"); O="$P/eval/$RUN"; mkdir -p "$O"
[ -s "$M/config.json" ] || { echo "no model at $M"; exit 2; }
tlog () { echo "{\"task\": \"pilot\", \"tag\": \"$RUN\", \"step\": \"$1\", \"wall_s\": $2, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] pilot eval $RUN on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
HR="$O/HD-rank-b02"; HA="$O/HD-assess-b1"
if has rank; then
  NR=$(wc -l < "$S/b02/manifest.jsonl")
  if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
    t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$M" --data "$S/b02" --run-dir "$B/TR-b02" --out "$HR" --mode full --yarn-factor 1.0 --split dev --event-mode char; echo "attribution rc=$?"; tlog rank $(( $(date +%s) - t ))
  fi
  # inputs whose final code makes no module-qualified call have no NULL baseline: rank on a null_view.py view (those left out, counted),
  # as the screen ranked the trace site (box3); the shared reader stays as pinned
  V="$O/HD-rank-b02.nullview"; python scripts/dt005/null_view.py "$HR" "$V"
  python scripts/read_attribution.py --contrast --run-dir "$V" --out "$HR/head_sets_contrast_trace.json" --site trace > "$HR/CONTRAST_trace.log" 2>&1; echo "contrast rc=$?"
fi
if has assess; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$M" --data "$S/b1" --run-dir "$B/TR-b1" --out "$HA" --sets "$HR/head_sets_contrast_trace.json" --yarn-factor 1.0 --split dev --bins 29,40 --no-attr --site trace --event-mode char; echo "knockin rc=$?"; tlog assess $(( $(date +%s) - t ))
  for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --ks 29,40 --out "$O/CAUSAL-b1_$K"; done
fi
if has m1; then
  [ -f "$O/M1-b1/mechanism.json" ] || { t=$(date +%s); PYTHONPATH="$HFPP" python scripts/eval_mechanism.py --task $T --model "$M" --data "$S/b1" --traces "$B/TR-b1" --split dev --out "$O/M1-b1" --event-mode char; tlog m1 $(( $(date +%s) - t )); }
fi
if has gen; then
  for BT in b0 b1 b2; do
    R="$O/GEN-$BT"; N=$(wc -l < "$S/$BT/manifest.jsonl")
    if [ "$(ls "$R/generations/"*.txt 2>/dev/null | wc -l)" -lt "$N" ]; then
      t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$M" --data "$S/$BT" --split dev --out "$R" --thinking --max-new-tokens 16384 --yarn-factor 1.0 --chunk 50; echo "gen $BT rc=$?"; tlog "gen_$BT" $(( $(date +%s) - t ))
    fi
    python scripts/dt005/pack_screen.py --task bigcodebench --data "$S/$BT" --run "$R" --model "$M" --max-new-tokens 16384 > "$R/PACK.log" 2>&1; echo "pack $BT rc=$?"
  done
fi
echo "[$(date -Is)] DT005_PILOT_EVAL_DONE $RUN"
