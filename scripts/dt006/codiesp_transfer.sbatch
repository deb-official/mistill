#!/bin/bash
#SBATCH --job-name=dt006tx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 step 2b (PLAN/DT-006-CODIESP.md §6, pre-registered 2026-10-30 before any output): the LOCKED clinical checkpoints evaluated
# ZERO-SHOT on CodiEsp-D -- no CodiEsp training. For each ARM in $ARMS (a DT-001 / DT-000 run name, or base-Qwen3-4B):
#   gen   the frozen Stage B decoding on the 100 fresh `conf` inputs (vLLM, thinking, 16,384 cap, YaRN 2.0 -- the clinical students'
#         convention), packed through the codiesp adapter -> $A/DT-006/codiesp/transfer/<ARM>/GEN-conf/ (examples/<ex>/record.json).
#   mech  the model's OWN heads ranked on b0 (teacher-forced on the teacher's b0 traces, the NULL view, contrast at site trace), then the
#         knock-in / necessity of that set at k = 8 / 40 on the disjoint b1 against count-matched random and bottom heads (the gate-1
#         protocol; the pilot's primary readout) -> <ARM>/HD-rank-b0, <ARM>/HD-assess-b1, <ARM>/CAUSAL-b1_{P2C,P2}.{json,md}.
#   mechconf (§6b) the same sets knocked in on the fresh conf batch -> CAUSAL-conf_*; GEN_BATCHES="conf test250" adds the test-split task batch (§6b).
#         §6c: MECH_BATCHES="conf conf_en" knocks the sets in on each batch tag (traces $A/DT-005/codiesp/TR-<tag>, batch $S/<tag>) -> HD-assess-<tag>, CAUSAL-<tag>_*.
# Per-arm convention (§6c item 1, the clinical HD-S's cross-tokenizer path): SmolLM3 arms (SmolLM3-3B__*, base-SmolLM3-3B) run at --yarn-factor 1.0
# with --event-mode token (slurm/hds_trained_chain.sh); Qwen3 arms at YF (2.0) with char events; ARM_YF overrides the Qwen3 factor only.
# Every step skips on content. The read is scripts/dt006/codiesp_transfer_read.py (CPU), after every arm is complete.
#   ARMS="Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0" STEPS=gen sbatch -p rtx-devel --export=ALL scripts/dt006/codiesp_transfer.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.${SLURM_JOB_ID:-box}" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.${SLURM_JOB_ID:-box}"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; T=codiesp; S="$D/data/codiesp/screen"; CD="$S/conf"; RD="$S/b0"; AD="$S/b1"
TRB0="$A/DT-005/codiesp/TR-b0"; TRB1="$A/DT-005/codiesp/TR-b1"; O="$A/DT-006/codiesp/transfer"; mkdir -p "$O"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; VPY="$D/envs/opd/bin/python"
export CODIESP_INVENTORY="$CD/inventory.json"
ARMS="${ARMS:?space-separated run names}"; STEPS="${STEPS:-gen}"; has() { [[ " $STEPS " == *" $1 "* ]]; }; YF="${YF:-2.0}"
tlog () { echo "{\"task\": \"codiesp_transfer\", \"tag\": \"$1\", \"step\": \"$2\", \"wall_s\": $3, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; base-SmolLM3-3B) echo "$D/models/SmolLM3-3B" ;; teacher) echo "$D/models/Qwen3-14B" ;; *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
echo "[$(date -Is)] codiesp transfer steps=$STEPS arms=$ARMS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
for f in "$CD/manifest.jsonl" "$RD/manifest.jsonl" "$AD/manifest.jsonl" "$TRB0/PACK.json" "$TRB1/PACK.json"; do [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
NC=$(wc -l < "$CD/manifest.jsonl"); NR=$(wc -l < "$RD/manifest.jsonl")
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M -- skipped"; continue; }
  OA="$O/$ARM"; mkdir -p "$OA"
  case "$ARM" in SmolLM3*|base-SmolLM3-3B) AYF=1.0; EM=token ;; *) AYF="${ARM_YF:-$YF}"; EM=char ;; esac
  if has gen; then
    for TAG in ${GEN_BATCHES:-conf}; do                      # §6b: GEN_BATCHES="conf test250" -- each batch's split label comes from its manifest
      BD="$S/$TAG"; R="$OA/GEN-$TAG"; NB=$(wc -l < "$BD/manifest.jsonl"); SP=$(head -1 "$BD/manifest.jsonl" | python -c 'import sys, json; print(json.loads(sys.stdin.read()).get("split", "dev"))')
      if [ "$(ls "$R/generations/"*.txt 2>/dev/null | wc -l)" -lt "$NB" ]; then
        t=$(date +%s); CODIESP_INVENTORY="$BD/inventory.json" "$VPY" scripts/vllm_generate.py --model "$M" --data "$BD" --split "$SP" --out "$R" --thinking --max-new-tokens 16384 --yarn-factor "$AYF" --chunk 50; echo "[$(date -Is)] $ARM gen $TAG rc=$?"; tlog "$ARM" "gen_$TAG" $(( $(date +%s) - t ))
      fi
      CODIESP_INVENTORY="$BD/inventory.json" python scripts/dt005/pack_screen.py --task $T --data "$BD" --run "$R" --model "$M" --max-new-tokens 16384 > "$R/PACK.log" 2>&1; echo "[$(date -Is)] $ARM pack $TAG rc=$? gens=$(ls "$R/generations/"*.txt 2>/dev/null | wc -l) records=$(ls "$R/examples/"*/record.json 2>/dev/null | wc -l)"
    done
  fi
  if has mech; then
    HR="$OA/HD-rank-b0"; HA="$OA/HD-assess-b1"
    if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
      t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$M" --data "$RD" --run-dir "$TRB0" --out "$HR" --mode full --yarn-factor "$AYF" --split dev --event-mode $EM; echo "[$(date -Is)] $ARM attribution rc=$?"; tlog "$ARM" rank_b0 $(( $(date +%s) - t ))
    fi
    V="$OA/HD-rank-b0.nullview"; python scripts/dt005/null_view.py "$HR" "$V"
    python scripts/read_attribution.py --contrast --run-dir "$V" --out "$HR/head_sets_contrast_trace.json" --site trace > "$HR/CONTRAST_trace.log" 2>&1; echo "[$(date -Is)] $ARM contrast rc=$?"
    if [ ! -s "$OA/CAUSAL-b1_P2C.json" ] && [ -s "$HR/head_sets_contrast_trace.json" ]; then
      t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$M" --data "$AD" --run-dir "$TRB1" --out "$HA" --sets "$HR/head_sets_contrast_trace.json" --yarn-factor "$AYF" --split dev --bins 8,40 --no-attr --site trace --event-mode $EM; echo "[$(date -Is)] $ARM knockin rc=$?"; tlog "$ARM" assess_b1 $(( $(date +%s) - t ))
      for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --ks 8,40 --out "$OA/CAUSAL-b1_$K"; done
    fi
    echo "[$(date -Is)] $ARM mech: attr=$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)/$NR causal=$([ -s "$OA/CAUSAL-b1_P2C.json" ] && echo yes || echo no)"
  fi
  if has mechconf; then                                      # §6b replication / §6c language axis: the same own-heads sets knocked in on each MECH_BATCHES tag
    HR="$OA/HD-rank-b0"
    [ -s "$HR/head_sets_contrast_trace.json" ] || { echo "[$(date -Is)] $ARM mechconf: no own-heads sets (run mech first)"; continue; }
    for TAG in ${MECH_BATCHES:-conf}; do                     # conf: the 100 fresh documents (TR-conf); conf_en: their English translation (TR-conf_en), same shortlists
      BD="$S/$TAG"; HC="$OA/HD-assess-$TAG"; TRC="$A/DT-005/codiesp/TR-$TAG"
      [ -s "$BD/manifest.jsonl" ] && [ -s "$TRC/PACK.json" ] || { echo "[$(date -Is)] $ARM mechconf $TAG: missing $BD/manifest.jsonl or $TRC/PACK.json -- skipped"; continue; }
      if [ ! -s "$OA/CAUSAL-${TAG}_P2C.json" ]; then
        t=$(date +%s); CODIESP_INVENTORY="$BD/inventory.json" PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$M" --data "$BD" --run-dir "$TRC" --out "$HC" --sets "$HR/head_sets_contrast_trace.json" --yarn-factor "$AYF" --split dev --bins 8,40 --no-attr --site trace --event-mode $EM; echo "[$(date -Is)] $ARM knockin $TAG rc=$?"; tlog "$ARM" "assess_$TAG" $(( $(date +%s) - t ))
        for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HC" --kind $K --ks 8,40 --out "$OA/CAUSAL-${TAG}_$K"; done
      fi
      echo "[$(date -Is)] $ARM mechconf $TAG: causal=$([ -s "$OA/CAUSAL-${TAG}_P2C.json" ] && echo yes || echo no)"
    done
  fi
done
echo "[$(date -Is)] DT006_TRANSFER_DONE steps=$STEPS arms=$ARMS"
