#!/bin/bash
#SBATCH --job-name=dt006xt
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 §6c item 2 (PLAN/DT-006-CODIESP.md, pre-registered 2026-10-31 before any output): the CLINICAL students' own decision heads on the
# paper's OTHER tasks' events -- the task-family axis of the OOD diversity read. For each ARM in $ARMS (a DT-001 / DT-000 run name, or
# base-Qwen3-4B) and TASK=musique | bigcodebench, the task's own HD-S protocol applied to the clinical checkpoint, flags copied from the
# task's existing launcher (no new convention):
#   musique      dt004_hds.sbatch: attribution on the 102 `mq_rank` questions teacher-forced on the teacher's TR-011-rank traces (--split train
#                --limit 102, --yarn-factor 1.0, event mode char), the FINAL-site contrast (head_sets_contrast_final.json), then knock-in /
#                necessity of that set at k = 8 / 40 at final-site events on the SAME batch (--site final; DT-004's own cell is rank + knock-in
#                on mq_rank). The DT-004 estimand = own-heads P2 recovery at k = 40.
#   bigcodebench pilot_eval.sbatch: attribution on the ranking batch b02 (TR-b02, bigcodebench_tci_r1, --event-mode char, --yarn-factor 1.0),
#                the NULL view, the TRACE-site contrast, then knock-in on the disjoint assessment batch b1 (TR-b1) at k = 8 / 40
#                (--no-attr --site trace --event-mode char). The DT-005 estimand = own-heads P2C recovery at k = 40.
# Knock-in goes to its own HD-assess dir with --no-attr for both tasks (knockin_bins: the global / random / bottom numbers the readers consume
# are the same measurement; only the unread `local` configs and the exact refinement are skipped), so the layout is uniform:
#   $A/DT-006/xtask/<task>/<arm>/{HD-rank, HD-assess, CAUSAL-assess_{P2,P2C}.{json,md}}   (screen_causal_read.py per kind; both kinds, same files)
# STEPS="rank assess" (default both); every step skips on content. The read is scripts/dt006/xtask_read.py (CPU) with groups/qwen_bf16.json.
#   TASK=musique ARMS="Qwen3-4B__mech__s0 Qwen3-4B__vanilla_bf16__s0" sbatch -p rtx-devel --export=ALL scripts/dt006/xtask_mech.sbatch
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
TASK="${TASK:?musique | bigcodebench}"; ARMS="${ARMS:?space-separated run names}"; STEPS="${STEPS:-rank assess}"; has() { [[ " $STEPS " == *" $1 "* ]]; }
case "$TASK" in
  musique)      T=musique; RD="$D/data/musique/mq_rank"; AD="$RD"; TRR="$A/TR-011-rank"; TRA="$TRR"; SITE=final; SPLIT=train; LIM=102; NULLVIEW=0; EMFLAG="" ;;
  bigcodebench) T=bigcodebench_tci_r1; RD="$D/data/bigcodebench/screen/b02"; AD="$D/data/bigcodebench/screen/b1"; TRR="$A/DT-005/bigcodebench/TR-b02"; TRA="$A/DT-005/bigcodebench/TR-b1"
                SITE=trace; SPLIT=dev; LIM=0; NULLVIEW=1; EMFLAG="--event-mode char" ;;
  *) echo "unknown TASK $TASK"; exit 2 ;;
esac
YF=1.0                                                   # both tasks' launchers rank and knock in the Qwen3 students at YaRN 1.0
O="$A/DT-006/xtask/$TASK"; mkdir -p "$O"
tlog () { echo "{\"task\": \"xtask_$TASK\", \"tag\": \"$1\", \"step\": \"$2\", \"wall_s\": $3, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
model_of () { case "$1" in base-Qwen3-4B) echo "$D/models/Qwen3-4B" ;; base-SmolLM3-3B) echo "$D/models/SmolLM3-3B" ;; teacher) echo "$D/models/Qwen3-14B" ;; *) m="$A/DT-001/runs/$1/final"; [ -d "$m" ] || m="$A/DT-000/runs/$1/final"; echo "$m" ;; esac; }
limflag () { [ "$LIM" -gt 0 ] && echo "--limit $LIM" || true; }
echo "[$(date -Is)] xtask $TASK steps=$STEPS arms=$ARMS on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
for f in "$RD/manifest.jsonl" "$AD/manifest.jsonl"; do [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
NR=$(wc -l < "$RD/manifest.jsonl"); [ "$LIM" -gt 0 ] && [ "$LIM" -lt "$NR" ] && NR=$LIM
NA=$(wc -l < "$AD/manifest.jsonl"); [ "$LIM" -gt 0 ] && [ "$LIM" -lt "$NA" ] && NA=$LIM
# The traces as the steps read them (attribute_heads / knockin_bins: <run>/examples/<id>/trace.txt). Not a PACK.json: MuSiQue's pack writes
# PACK.txt (TR-011-rank) and the BigCodeBench ranking dir TR-b02 is a VIEW (VIEW.json + linked examples) -- the first submission died on that.
ntr () { ls "$1"/examples/*/trace.txt 2>/dev/null | wc -l; }
for p in "$TRR:$NR" "$TRA:$NA"; do d="${p%:*}"; n="${p##*:}"; [ "$(ntr "$d")" -ge "$n" ] || { echo "traces short in $d: $(ntr "$d")/$n"; exit 2; }; done
for ARM in $ARMS; do
  M=$(model_of "$ARM"); [ -s "$M/config.json" ] || { echo "[$(date -Is)] $ARM: no model at $M -- skipped"; continue; }
  OA="$O/$ARM"; mkdir -p "$OA"; HR="$OA/HD-rank"; HA="$OA/HD-assess"; SETS="$HR/head_sets_contrast_$SITE.json"
  if has rank; then
    if [ "$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
      t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$M" --data "$RD" --run-dir "$TRR" --out "$HR" --mode full --yarn-factor "$YF" --split "$SPLIT" $(limflag) $EMFLAG; echo "[$(date -Is)] $ARM attribution rc=$?"; tlog "$ARM" rank $(( $(date +%s) - t ))
    fi
    if [ "$NULLVIEW" = 1 ]; then                           # programming: inputs without NULL events have no baseline -> rank on the view (pilot_eval / box3)
      V="$HR.nullview"; python scripts/dt005/null_view.py "$HR" "$V"
    else
      V="$HR"
    fi
    python scripts/read_attribution.py --contrast --run-dir "$V" --out "$SETS" --site "$SITE" > "$HR/CONTRAST_$SITE.log" 2>&1; echo "[$(date -Is)] $ARM contrast rc=$?"
    grep -n "calibration\|BH at" "$HR/CONTRAST_$SITE.log" | head -4
  fi
  if has assess; then
    [ -s "$SETS" ] || { echo "[$(date -Is)] $ARM assess: no own-heads sets at $SETS (run rank first)"; continue; }
    if [ ! -s "$OA/CAUSAL-assess_P2C.json" ] || [ ! -s "$OA/CAUSAL-assess_P2.json" ]; then
      t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$M" --data "$AD" --run-dir "$TRA" --out "$HA" --sets "$SETS" --yarn-factor "$YF" --split "$SPLIT" $(limflag) --bins 8,40 --no-attr --site "$SITE" $EMFLAG; echo "[$(date -Is)] $ARM knockin rc=$?"; tlog "$ARM" assess $(( $(date +%s) - t ))
      for K in P2 P2C; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --ks 8,40 --out "$OA/CAUSAL-assess_$K"; done
    fi
  fi
  echo "[$(date -Is)] $ARM $TASK: attr=$(ls "$HR/"*/attr.npz 2>/dev/null | wc -l)/$NR sets=$([ -s "$SETS" ] && echo yes || echo no) pass2=$(ls "$HA/"*/pass2.done 2>/dev/null | wc -l) causal=$([ -s "$OA/CAUSAL-assess_P2C.json" ] && [ -s "$OA/CAUSAL-assess_P2.json" ] && echo yes || echo no)"
done
echo "[$(date -Is)] DT006_XTASK_DONE task=$TASK steps=$STEPS arms=$ARMS"
