#!/bin/bash
# DT-005 gate 3 (the author's 2026-10-28 gates; record §6.5): training reliability ON THE ACTUAL DEVICE before any full pilot run, with the
# pilot's exact recipe (pilot_train.sbatch) on the smoke's 100 KodCode items and its stand-in pools / teacher sets (mechanics and costs
# are the object here, not values):
#   (1) throughput and memory growth per arm (CoT-KD / MISTILL / random-head): 80 items x 2 epochs = 20 steps at global batch 8;
#   (2) the longest items' peak memory: one global batch of the 8 longest smoke items, 3 steps, per arm;
#   (3) the exact-resume test for the two segmented arms: the same 12-step run uninterrupted (U), stopped by --stop-after and resumed in
#       a fresh process (S), and uninterrupted again (U2: the device's run-to-run floor), logged every step; resume_check.py compares S
#       with U within the U2-vs-U floor (lr and loss per step, the resume's epoch / cursor / step, the final parameters).
# Run dirs on scratch ($MISTILL_ROOT/pilot_reliability/<device>); metrics, logs and the comparison go to $A/DT-005/pilot/reliability/<device>.
# Works under Slurm (one GPU) or on a box: MISTILL_DURABLE / MISTILL_ROOT set.
set -uo pipefail
D="${MISTILL_DURABLE:?}"; RT="${MISTILL_ROOT:?}"; cd "$RT/repo"; source "$D/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="$D/artifacts/DT-005"; P="$A/pilot"; K="$D/data/bigcodebench/kodcode/smoke"; SS="$A/bigcodebench_tci/HD-S-Qwen3-4B-rank-b0/head_sets_contrast_trace.json"
DEV=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_'); W="$RT/pilot_reliability/$DEV"; O="$P/reliability/$DEV"; mkdir -p "$W" "$O"
for f in "$K/manifest.jsonl" "$P/targets_smoke" "$P/targets_mech_smoke/no_events.json" "$P/pools_smoke/mistill_hd.json" "$P/pools_smoke/randheads_pool0.json" "$SS"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
echo "[$(date -Is)] pilot reliability on $(hostname) $DEV commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
COMMON=(--task bigcodebench_tci_r1 --student "$D/models/Qwen3-4B" --data "$K" --traces "$P/TR-smoke" --targets "$P/targets_smoke" --split train
        --global-batch 8 --lr 1e-5 --warmup 0.05 --weight-decay 0 --seed 0 --bf16-params --thinking --yarn-factor 1.0)
MECH=(--arm mech --mech-targets "$P/targets_mech_smoke" --student-head-sets "$SS" --k 40 --terms attn,inter --write-norm znote --lambda-p1 0.01 --lambda-p2 0.01 --phases p2)
arm_args () { case "$1" in vanilla) echo "--arm vanilla" ;; mech) echo "${MECH[*]} --heads hd --pool-file $P/pools_smoke/mistill_hd.json" ;;
              randheads) echo "${MECH[*]} --heads random --pool-seed 0 --pool-file $P/pools_smoke/randheads_pool0.json" ;; esac; }
memwatch () { while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | awk -v t=$(date +%s) '{print t, $1}' >> "$1"; sleep 5; done; }
run () {   # run <name> <arm> <extra args...>: one training process, its log and the memory trajectory
  local name=$1 arm=$2; shift 2; mkdir -p "$W/$name"; memwatch "$O/mem_$name.txt" & local mw=$!
  local t=$(date +%s); python scripts/train_student.py "${COMMON[@]}" $(arm_args "$arm") --out "$W/$name" "$@" >> "$O/$name.log" 2>&1; local rc=$?
  kill $mw 2>/dev/null; echo "{\"run\": \"$name\", \"arm\": \"$arm\", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - t )), \"at\": \"$(date -Is)\"}" >> "$O/RUNS.jsonl"
  cp "$W/$name/metrics.jsonl" "$O/metrics_$name.jsonl" 2>/dev/null; cp "$W/$name/config.json" "$O/config_$name.json" 2>/dev/null; return $rc
}
# (1) throughput and memory growth
for ARM in vanilla mech randheads; do [ -s "$O/metrics_tput_$ARM.jsonl" ] || run "tput_$ARM" $ARM --limit 80 --epochs 2 --log-every 5; done
# (2) the 8 longest smoke items, one global batch, 3 steps
LONG=$(python - "$P/TR-smoke" <<'PY'
import json, sys
from pathlib import Path
r = [json.loads((d / "record.json").read_text()) for d in sorted((Path(sys.argv[1]) / "examples").iterdir())]
r = sorted(r, key=lambda x: x.get("n_prompt_tokens", 0) + x.get("n_gen_tokens", 0), reverse=True)[:8]
print(",".join(x["example_id"] for x in r))
PY
)
echo "longest 8: $LONG"
for ARM in vanilla mech randheads; do [ -s "$O/metrics_long_$ARM.jsonl" ] || run "long_$ARM" $ARM --only "$LONG" --epochs 3 --log-every 1; done
# (3) the exact-resume test (the two segmented arms): U, S (stop, then resume in a fresh process), U2
for ARM in mech randheads; do
  [ -s "$O/metrics_U_$ARM.jsonl" ]  || run "U_$ARM"  $ARM --limit 96 --epochs 1 --log-every 1
  if [ ! -s "$O/metrics_S_$ARM.jsonl" ]; then
    run "S_$ARM" $ARM --limit 96 --epochs 1 --log-every 1 --stop-after "${STOP1:-60}"     # segment 1: checkpoints and exits 0
    run "S_$ARM" $ARM --limit 96 --epochs 1 --log-every 1                                 # segment 2: resumes from checkpoint.pt
  fi
  [ -s "$O/metrics_U2_$ARM.jsonl" ] || run "U2_$ARM" $ARM --limit 96 --epochs 1 --log-every 1
  python scripts/dt005/resume_check.py --u "$W/U_$ARM" --s "$W/S_$ARM" --u2 "$W/U2_$ARM" --log "$O/S_$ARM.log" --out "$O/RESUME_CHECK_$ARM"
done
# the run dirs' weights stay on scratch only long enough for the comparison; the test weights carry no information beyond it
for d in "$W"/*/; do rm -rf "$d/final" "$d/checkpoint.pt"; done
echo "[$(date -Is)] DT005_PILOT_RELIABILITY_DONE $DEV"
