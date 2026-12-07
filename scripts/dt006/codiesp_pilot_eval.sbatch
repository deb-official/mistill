#!/bin/bash
#SBATCH --job-name=dt006cpe
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 CodiEsp pilot (PLAN/DT-006-CODIESP.md §7; the programming pilot's pilot_eval.sbatch with codiesp_transfer.sbatch's flags): the
# evaluation of ONE model -> $A/DT-006/codiesp/pilot/eval/<RUN>/. RUN = a pilot run name (its runs/<RUN>/final, the scratch symlink) or
# "base" (the untrained Qwen3-4B, the reference; its b0 ranking is the prep's HD-S-Qwen3-4B-b0, linked, not recomputed). Teacher-forced on
# the TEACHER's traces at its trace-site events (tasks/codiesp.py, site trace, char events, YaRN 2.0), the gate-1 protocol:
#   rank    the model's OWN heads ranked on b0 (attribute_heads full, the NULL view) -> HD-rank-b0/head_sets_contrast_trace.json
#   assess  knock-in / necessity of that set at k = 8 and 40 (k = 40 primary, 8 the prespecified sensitivity) against count-matched random
#           and bottom heads on the disjoint b1 (--no-attr) -> HD-assess-b1, screen_causal_read per kind -> CAUSAL-b1_{P2C,P2}.{json,md}
#   gen     native generations on `conf` (100 fresh docs -- NOT b0: conf is the batch where the teacher's native score and the reference
#           exist, gate 2 / NATIVE_conf.json; no student has seen it) with the frozen decoding (temperature 0.6, top-p 0.95, top-k 20,
#           thinking, 16,384 cap, YaRN 2.0), packed through the codiesp adapter -> GEN-conf/examples/<ex>/record.json (micro-F1 is
#           read by codiesp_pilot_compare.py, never here).
# STEPS (default "rank assess gen") picks stages; every stage skips on content. One GPU on rtx-devel / rtx-batch (vLLM: not the B200
# partitions). Works on a rented box (bash).
#   RUN=Qwen3-4B__mech_ce_l0.1__s0 sbatch -p rtx-devel --export=ALL scripts/dt006/codiesp_pilot_eval.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.${SLURM_JOB_ID:-box}" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.${SLURM_JOB_ID:-box}"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; T=codiesp; P="$A/DT-006/codiesp/pilot"; S="$D/data/codiesp/screen"; CD="$S/conf"; RD="$S/b0"; AD="$S/b1"
TRB0="$A/DT-005/codiesp/TR-b0"; TRB1="$A/DT-005/codiesp/TR-b1"; YF="${YF:-2.0}"; CAP="${CAP:-16384}"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; VPY="$D/envs/opd/bin/python"
export CODIESP_INVENTORY="$CD/inventory.json"
RUN="${RUN:?run name or base}"; STEPS="${STEPS:-rank assess gen}"; has() { [[ " $STEPS " == *" $1 "* ]]; }
M=$([ "$RUN" = base ] && echo "$D/models/Qwen3-4B" || echo "$P/runs/$RUN/final"); O="$P/eval/$RUN"; mkdir -p "$O"
[ -s "$M/config.json" ] || { echo "no model at $M"; exit 2; }
for f in "$CD/manifest.jsonl" "$RD/manifest.jsonl" "$AD/manifest.jsonl" "$TRB0/PACK.json" "$TRB1/PACK.json"; do [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
gpu() { nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1; }
tlog () { echo "{\"task\": \"codiesp_pilot\", \"tag\": \"$RUN\", \"step\": \"$1\", \"wall_s\": $2, \"host\": \"$(hostname)\", \"gpu\": \"$(gpu)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] codiesp pilot eval $RUN steps=$STEPS model=$M on $(hostname) $(gpu) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
HR="$O/HD-rank-b0"; HA="$O/HD-assess-b1"; NR=$(wc -l < "$RD/manifest.jsonl"); NC=$(wc -l < "$CD/manifest.jsonl")
if has rank; then
  if [ "$RUN" = base ] && [ ! -e "$HR" ] && [ "$(ls "$P/HD-S-Qwen3-4B-b0/"*/attr.npz 2>/dev/null | wc -l)" -ge "$NR" ]; then
    ln -s "$(readlink -f "$P/HD-S-Qwen3-4B-b0")" "$HR"; echo "[$(date -Is)] base: HD-rank-b0 linked to the prep's HD-S-Qwen3-4B-b0"
  fi
  if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
    t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$M" --data "$RD" --run-dir "$TRB0" --out "$HR" --mode full --yarn-factor "$YF" --split dev --event-mode char; echo "[$(date -Is)] attribution rc=$?"; tlog rank_b0 $(( $(date +%s) - t ))
  fi
  # the NULL view: inputs without a NULL baseline are left out of the ranking (counted); the shared reader stays as pinned
  V="$O/HD-rank-b0.nullview"; python scripts/dt005/null_view.py "$HR" "$V"
  python scripts/read_attribution.py --contrast --run-dir "$V" --out "$HR/head_sets_contrast_trace.json" --site trace > "$O/CONTRAST_trace.log" 2>&1; echo "[$(date -Is)] contrast rc=$?"
fi
if has assess; then
  [ -s "$HR/head_sets_contrast_trace.json" ] || { echo "no own-heads sets at $HR; run the rank stage first"; exit 2; }
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$M" --data "$AD" --run-dir "$TRB1" --out "$HA" --sets "$HR/head_sets_contrast_trace.json" --yarn-factor "$YF" --split dev --bins 8,40 --no-attr --site trace --event-mode char; echo "[$(date -Is)] knockin rc=$?"; tlog assess_b1 $(( $(date +%s) - t ))
  for KD in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $KD --ks 8,40 --out "$O/CAUSAL-b1_$KD"; done
fi
if has gen; then
  R="$O/GEN-conf"
  if [ "$(ls "$R/generations/"*.txt 2>/dev/null | wc -l)" -lt "$NC" ]; then
    t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$M" --data "$CD" --split dev --out "$R" --thinking --max-new-tokens "$CAP" --yarn-factor "$YF" --chunk 50; echo "[$(date -Is)] gen conf rc=$?"; tlog gen_conf $(( $(date +%s) - t ))
  fi
  python scripts/dt005/pack_screen.py --task $T --data "$CD" --run "$R" --model "$M" --max-new-tokens "$CAP" > "$R/PACK.log" 2>&1; echo "[$(date -Is)] pack conf rc=$? gens=$(ls "$R/generations/"*.txt 2>/dev/null | wc -l) records=$(ls "$R/examples/"*/record.json 2>/dev/null | wc -l)"
fi
echo "[$(date -Is)] $RUN: attr=$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)/$NR sets=$([ -s "$HR/head_sets_contrast_trace.json" ] && echo yes || echo no) causal=$([ -s "$O/CAUSAL-b1_P2C.json" ] && echo yes || echo no) conf_records=$(ls "$O/GEN-conf/examples/"*/record.json 2>/dev/null | wc -l)/$NC"
echo "[$(date -Is)] DT006_PILOT_EVAL_DONE $RUN"
