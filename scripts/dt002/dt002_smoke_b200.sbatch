#!/bin/bash
#SBATCH --job-name=dt002smoke
#SBATCH --partition=b200-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# Stage 1a items 3 (HF half), 4 and 5 on one B200 (PLAN/DT-002-QWQ.md §6.1): (a) 2 corpus notes through the HF runner
# (pilot_teacher_mimic.py, the TR-008 path, QwQ-32B's own template) for the vLLM-vs-HF comparison; (b) wait for the
# vLLM smoke traces (>= 24 packed + normalized under artifacts/TR-009, pulled from the box); (c) logit targets and
# mech targets of those notes through models/QwQ-32B-dt002 (D8) with HD-QWQ's pools (D1); check_targets_self;
# event_coverage (char, Qwen3-4B); (d) --limit 16 --epochs 1 training smoke of both arms (D7 trace-id check, D2
# step-0 terms) under artifacts/DT-002/smoke. Every step is resumable / skips on content. Peak GPU memory is sampled
# to smoke/mem.<step>.log (the RTX-vs-B200 decision for the full target pass).
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
source "$DURABLE/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PROJ/repo"; D="$DURABLE"; S="$D/artifacts/DT-002/smoke"; mkdir -p "$S"
N="${N_SMOKE:-24}"; stamp () { date -Is; }
memlog () { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "$S/mem.$1.log" 2>/dev/null & echo $!; }
peak () { sort -n "$S/mem.$1.log" 2>/dev/null | tail -1; }
echo "[$(stamp)] dt002 smoke on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD)"
# (a) HF traces, 2 notes
if [ "$(ls "$S/TR-009-hf/examples/"*/record.json 2>/dev/null | wc -l)" -lt 2 ]; then
  m=$(memlog hf)
  python scripts/pilot_teacher_mimic.py --model "$D/models/QwQ-32B" --data "$D/data/mimic4/dtk" --out "$S/TR-009-hf" --run-id DT-002/smoke/TR-009-hf \
    --limit 2 --yarn-factor 4.0 --seed 0 --stop-after 5400; kill $m 2>/dev/null
  echo "[$(stamp)] HF traces done; peak MiB $(peak hf)"
fi
# (b) wait for the vLLM smoke traces
t0=$(date +%s)
while :; do
  n=$(ls "$D/artifacts/TR-009/examples/"*/record.json 2>/dev/null | wc -l)
  [ "$n" -ge "$N" ] && [ -f "$D/artifacts/TR-009/NORMALIZED.json" ] && break
  [ $(( $(date +%s) - t0 )) -gt "${WAIT_MAX:-5400}" ] && { echo "[$(stamp)] gave up waiting for TR-009 smoke traces ($n/$N)"; exit 2; }
  sleep 60
done
echo "[$(stamp)] TR-009 smoke traces present: $n"
# (c) targets through the trimmed-template dir
m=$(memlog logit)
python scripts/precompute_targets.py --model "$D/models/QwQ-32B-dt002" --data "$D/data/mimic4/dtk" --traces "$D/artifacts/TR-009" \
  --out "$S/targets_dtk" --yarn-factor 4.0 --limit "$N" --stop-after 3600; kill $m 2>/dev/null
echo "[$(stamp)] logit targets: $(ls "$S/targets_dtk/"*.pt 2>/dev/null | wc -l) files; peak MiB $(peak logit)"
m=$(memlog mech)
python scripts/precompute_targets.py --mech --model "$D/models/QwQ-32B-dt002" --data "$D/data/mimic4/dtk" --traces "$D/artifacts/TR-009" \
  --out "$S/targets_mech_dtk" --head-sets "$D/artifacts/REBUTTAL/S2-C/HD-QWQ/head_sets_contrast.json" --locus-sets "$D/artifacts/REBUTTAL/S2-C/HD-QWQ/head_sets_locus.json" \
  --k 40 --tau-scale 1.0 --window 8 --event-mode char --yarn-factor 4.0 --split train --limit "$N" --stop-after 3600; kill $m 2>/dev/null
echo "[$(stamp)] mech targets: $(ls "$S/targets_mech_dtk/"*.mech.pt 2>/dev/null | wc -l) files; peak MiB $(peak mech)"
python scripts/dt002/check_targets_self.py --targets "$S/targets_mech_dtk" --n-layers 64 --n-heads 40 --layer-range 32-63 \
  --expect-model QwQ-32B-dt002 --expect-heads HD-QWQ --logit-targets "$S/targets_dtk" || echo "[$(stamp)] SELFCHECK FAILED"
python scripts/event_coverage.py --data "$D/data/mimic4/dtk" --traces "$D/artifacts/TR-009" --targets "$S/targets_mech_dtk" \
  --student "$D/models/Qwen3-4B" --mode char --out "$S/coverage_qwen3-4b.json" || echo "[$(stamp)] coverage FAILED"
# (d) training smoke, both arms (the DT-001 tier-1 body with the DT-002 sources)
for ARM in mech vanilla; do
  RN="Qwen3-4B__${ARM}_qwq_smoke__s0"; [ -f "$S/runs/$RN/final/config.json" ] && continue
  m=$(memlog train_$ARM)
  OUT_ROOT=DT-002/smoke TARGETS_ROOT=DT-002/smoke SRC_DATA=dtk SRC_RUN=TR-009 TEACHER=QwQ-32B-dt002 STUDENT=Qwen3-4B ARM=$ARM SEED=0 RUN_NAME=$RN \
    LIMIT=16 EPOCHS=1 GLOBAL_BATCH=8 THINKING=1 KL_MODE="${KL_MODE:-topk}" YARN_FACTOR=2.0 BF16_PARAMS=1 STOP_AFTER=2400 \
    MECH_TARGETS=$( [ "$ARM" = mech ] && echo "$S/targets_mech_dtk" ) STUDENT_HEAD_SETS=$( [ "$ARM" = mech ] && echo "$D/artifacts/HD-S-Qwen3-4B/head_sets_contrast.json" ) \
    EXTRA_ARGS="--log-every 1 $( [ "$ARM" = mech ] && echo "--terms attn,inter --write-norm znote --probe-mode answer --lambda-p1 0.1 --lambda-p2 0.1 --event-mode char" )" \
    bash slurm/dt_train_body.sh; rc=$?; kill $m 2>/dev/null
  echo "[$(stamp)] training smoke $ARM rc=$rc; peak MiB $(peak train_$ARM); first metrics: $(head -1 "$S/runs/$RN/metrics.jsonl" 2>/dev/null)"
done
echo "[$(stamp)] DT002_SMOKE_DONE"
