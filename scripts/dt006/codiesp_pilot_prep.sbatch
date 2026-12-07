#!/bin/bash
#SBATCH --job-name=dt006cpp
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-006 CodiEsp pilot, PREPARATION (PLAN/DT-006-CODIESP.md §3 "Pilot", §7; the programming pilot's pilot_prep.sbatch on the codiesp task),
# after gate 1 passed (CHAR_LOCK_codiesp.json exists). One GPU on rtx-devel / rtx-batch (vLLM does NOT start on the B200 partitions).
# Stages (STEPS, default all; every stage skips on content):
#   rank     the held-out 5-fold candidate lists for the 500 train docs (codiesp_pilot_rank_train.py; the kNN self-match leak fix; CPU, the
#            retriever's env $CPU_PY) -> stageA/retrieval_v1/train_heldout_{top500.jsonl,pool.txt,metrics.json}
#   render   the train batch, the dev batches' rule (k 500 + category completion of the top-50, 3,000 doc tokens, the per-example shuffle)
#            from the held-out lists, split label `train` -> $D/data/codiesp/screen/train500 (500 prompts, inventory.json, RENDER.json)
#   teacher  Qwen3-14B's traces on train500 (vLLM, thinking, 16,384 cap, YaRN 2.0 = the Stage B / C convention, chunk 50) + pack_screen
#            through the codiesp adapter (CODIESP_INVENTORY = the batch's inventory) -> $P/TR-train500; screen_events -> EVENTS_train500.json
#   targets  the logit targets (top-32) and the mech targets from the TEACHER's trace-site contrast sets (gate 1's HD-rank-b0, k 40, site
#            trace, char events; the teacher loaded under YaRN 2.0, as its traces were made) -> $P/targets_train500, $P/targets_mech_train500;
#            then the no-event list (those items train on L_CoT only, in every arm) -> targets_mech_train500/no_events.json
#   srank    the UNTRAINED Qwen3-4B's OWN trace-site ranking on b0 against the teacher's b0 traces (attribute_heads full, the NULL view,
#            contrast at site trace) -> $P/HD-S-Qwen3-4B-b0/head_sets_contrast_trace.json (BASE_RANK_DIR=<an existing HD-rank-b0 of the
#            untrained 4B, e.g. the transfer's base-Qwen3-4B/HD-rank-b0> links it instead of recomputing)
#   pools    the student pools (MISTILL top-40 + the matched random pool 0) from that ranking -> $P/pools/{mistill_hd,randheads_pool0}.json
#   summary  counts (items, P2C / P2 first-mention yield, no-event count); DT006_PILOT_PREP_DONE only after every output is checked
#            (an exit-0 marker over empty outputs is a known failure mode).
# PREP_LIMIT=N: a throughput smoke -- the first N train prompts through teacher / targets only (no no-event list, no pools, no marker).
#   sbatch -p rtx-devel --export=ALL scripts/dt006/codiesp_pilot_prep.sbatch
#   STEPS="rank render" srun -p cpu --mem 32G bash scripts/dt006/codiesp_pilot_prep.sbatch     # the CPU stages alone, ahead of the GPU job
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER/inductor.${SLURM_JOB_ID:-box}" VLLM_CACHE_ROOT="${TMPDIR:-/tmp}/$USER/vllm.${SLURM_JOB_ID:-box}"; mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; T=codiesp; SA="$D/data/codiesp/stageA"; S="$D/data/codiesp/screen"; K="$S/train500"
P="$A/DT-006/codiesp/pilot"; R="$P/TR-train500"; TM="$D/models/Qwen3-14B"; SM="$D/models/Qwen3-4B"; YF="${YF:-2.0}"; CAP="${CAP:-16384}"
TS="$A/DT-005/codiesp/HD-rank-b0/head_sets_contrast_trace.json"; HS="$P/HD-S-Qwen3-4B-b0"; SS="$HS/head_sets_contrast_trace.json"
TRB0="$A/DT-005/codiesp/TR-b0"; RD="$S/b0"; CPU_PY="${CPU_PY:-$D/envs/dt005_cpu/bin/python}"
source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"; VPY="$D/envs/opd/bin/python"
STEPS="${STEPS:-rank render teacher targets srank pools summary}"; has() { [[ " $STEPS " == *" $1 "* ]]; }
LIM=(); [ -n "${PREP_LIMIT:-}" ] && LIM=(--limit "$PREP_LIMIT")
gpu() { nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1; }
tlog () { echo "{\"task\": \"codiesp_pilot\", \"tag\": \"prep\", \"step\": \"$1\", \"wall_s\": $2, \"n\": ${3:-0}, \"host\": \"$(hostname)\", \"gpu\": \"$(gpu)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] codiesp pilot prep steps=$STEPS on $(hostname) $(gpu) commit $(git rev-parse --short HEAD 2>/dev/null || cat .archive_sha 2>/dev/null)"
[ -s "$A/DT-005/CHAR_LOCK_codiesp.json" ] || { echo "gate 1 has not passed (no CHAR_LOCK_codiesp.json): not preparing the pilot"; exit 3; }
for f in "$TS" "$SA/inventory.json" "$SA/retrieval_v1/config.json" "$SA/retrieval_v1/ret_val_top500.jsonl" "$SA/split_dev_v1/order.json" "$RD/manifest.jsonl" "$TRB0/PACK.json"; do
  [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
mkdir -p "$P"
# ---- rank: the held-out candidate lists (CPU, the retriever's env)
if has rank && [ ! -s "$SA/retrieval_v1/train_heldout_top500.jsonl" ]; then
  t=$(date +%s); "$CPU_PY" -I scripts/dt006/codiesp_pilot_rank_train.py --raw "$D/data/codiesp/raw" --stagea "$SA"; echo "[$(date -Is)] rank_train rc=$?"; tlog rank_train $(( $(date +%s) - t )) 500
fi
# ---- render: the train batch (the dev batches' render rule; gold from train/trainD.tsv via --source-split train)
if has render && [ "$(wc -l < "$K/manifest.jsonl" 2>/dev/null || echo 0)" -lt 500 ]; then
  [ -s "$SA/retrieval_v1/train_heldout_top500.jsonl" ] || { echo "no held-out lists; run the rank stage first"; exit 2; }
  t=$(date +%s); python scripts/dt005/render_screen.py --task $T --raw "$D/data/codiesp/raw" --source-split train --pool-list "$SA/retrieval_v1/train_heldout_pool.txt" \
    --ranking "$SA/retrieval_v1/train_heldout_top500.jsonl" --inventory "$SA/inventory.json" --k 500 --complete-top 50 --doc-tokens 3000 \
    --offset 0 --n 500 --split-label train --tok "$TM" --out "$K"; echo "[$(date -Is)] render rc=$?"; tlog render $(( $(date +%s) - t )) 500
fi
[ -s "$K/manifest.jsonl" ] || { echo "no train batch at $K"; exit 2; }
export CODIESP_INVENTORY="$K/inventory.json"
N=$(wc -l < "$K/manifest.jsonl"); NEED=$N; [ -n "${PREP_LIMIT:-}" ] && [ "$PREP_LIMIT" -lt "$N" ] && NEED=$PREP_LIMIT
# ---- teacher: traces, pack, events
if has teacher; then
  if [ "$(ls "$R/generations/"*.txt 2>/dev/null | wc -l)" -lt "$NEED" ]; then
    t=$(date +%s); "$VPY" scripts/vllm_generate.py --model "$TM" --data "$K" --split train --out "$R" --thinking --max-new-tokens "$CAP" --yarn-factor "$YF" --chunk 50 ${LIM[@]+"${LIM[@]}"}; echo "[$(date -Is)] teacher gen rc=$?"; tlog teacher_gen $(( $(date +%s) - t )) "$NEED"
  fi
  python scripts/dt005/pack_screen.py --task $T --data "$K" --run "$R" --model "$TM" --max-new-tokens "$CAP" > "$R/PACK.log" 2>&1; echo "[$(date -Is)] pack rc=$? gens=$(ls "$R/generations/"*.txt 2>/dev/null | wc -l) records=$(ls "$R/examples/"*/record.json 2>/dev/null | wc -l)"; tail -4 "$R/PACK.log"
  if [ -z "${PREP_LIMIT:-}" ] && [ ! -s "$P/EVENTS_train500.json" ]; then
    t=$(date +%s); python scripts/dt005/screen_events.py --task $T --data "$K" --run "$R" --model "$TM" --out "$P/EVENTS_train500.json" > "$P/EVENTS_train500.log" 2>&1; echo "[$(date -Is)] events rc=$?"; tlog events $(( $(date +%s) - t )) "$N"
  fi
fi
# ---- targets: logit (top-32), mech (the teacher's trace-site sets), the no-event list
if has targets; then
  t=$(date +%s); python scripts/precompute_targets.py --task $T --model "$TM" --data "$K" --traces "$R" --out "$P/targets_train500" --split train --yarn-factor "$YF" ${LIM[@]+"${LIM[@]}"}; echo "[$(date -Is)] logit targets rc=$?"; tlog targets_logit $(( $(date +%s) - t )) "$NEED"
  t=$(date +%s); python scripts/precompute_targets.py --task $T --model "$TM" --data "$K" --traces "$R" --out "$P/targets_mech_train500" --split train --yarn-factor "$YF" \
    --mech --head-sets "$TS" --k 40 --site trace --event-mode char ${LIM[@]+"${LIM[@]}"}; echo "[$(date -Is)] mech targets rc=$?"; tlog targets_mech $(( $(date +%s) - t )) "$NEED"
  if [ -z "${PREP_LIMIT:-}" ]; then
    python scripts/dt005/mech_no_events_task.py --task $T --site trace --data "$K" --traces "$R" --mech-dir "$P/targets_mech_train500" --model "$TM"; echo "[$(date -Is)] no_events rc=$?"
  fi
fi
# ---- srank: the untrained student's own trace-site ranking on b0 (the pools' source; also the fifth §1 quantity's input)
if has srank; then
  NR=$(wc -l < "$RD/manifest.jsonl")
  if [ -n "${BASE_RANK_DIR:-}" ] && [ ! -e "$HS" ] && [ "$(ls "$BASE_RANK_DIR/"*/attr.npz 2>/dev/null | wc -l)" -ge "$NR" ]; then
    ln -s "$BASE_RANK_DIR" "$HS"; echo "[$(date -Is)] HD-S linked to $BASE_RANK_DIR"
  fi
  if [ "$(ls "$HS/"*/attr.npz 2>/dev/null | wc -l)" -lt "$NR" ]; then
    t=$(date +%s); PYTHONPATH="$HFPP" python scripts/attribute_heads.py --task $T --model "$SM" --data "$RD" --run-dir "$TRB0" --out "$HS" --mode full --yarn-factor "$YF" --split dev --event-mode char; echo "[$(date -Is)] student attribution rc=$?"; tlog student_rank_b0 $(( $(date +%s) - t )) "$NR"
  fi
  V="$P/HD-S-Qwen3-4B-b0.nullview"; python scripts/dt005/null_view.py "$HS" "$V"
  python scripts/read_attribution.py --contrast --run-dir "$V" --out "$SS" --site trace > "$HS/CONTRAST_trace.log" 2>&1; echo "[$(date -Is)] student contrast rc=$?"
fi
# ---- pools
if has pools && [ -z "${PREP_LIMIT:-}" ]; then
  [ -s "$P/pools/mistill_hd.json" ] || python scripts/dt005/pilot_pools.py --task $T --head-sets "$SS" --model "$SM" --out "$P/pools"; echo "[$(date -Is)] pools rc=$?"
fi
# ---- summary + the guarded marker
if has summary && [ -z "${PREP_LIMIT:-}" ]; then
python - "$P" "$K" "$SS" "$N" <<'PY' && echo "[$(date -Is)] DT006_PILOT_PREP_DONE" || echo "[$(date -Is)] prep INCOMPLETE (see above); no marker"
import json, sys
from pathlib import Path
P, K, SS, N = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
bad = []
ids = [json.loads(l)["example_id"] for l in (K / "manifest.jsonl").read_text().splitlines() if l.strip()]
gens = sum((P / "TR-train500" / "generations" / f"{x}.txt").exists() for x in ids); recs = sum((P / "TR-train500" / "examples" / x / "record.json").exists() for x in ids)
if gens < N or recs < N: bad.append(f"traces {gens}/{N} packed {recs}/{N}")
usable = [x for x in ids if (P / "TR-train500" / "examples" / x / "record.json").exists()
          and (lambda r: r.get("answer_valid") and r.get("think_closed") and not r.get("degenerate"))(json.loads((P / "TR-train500" / "examples" / x / "record.json").read_text()))]
ev = P / "EVENTS_train500.json"
if not ev.exists(): bad.append("EVENTS_train500.json missing"); rows = []
else: rows = json.loads(ev.read_text())["rows"]
lt = sum((P / "targets_train500" / f"{x}.pt").exists() for x in usable); mt = sum((P / "targets_mech_train500" / f"{x}.mech.pt").exists() for x in usable)
nef = P / "targets_mech_train500" / "no_events.json"; ne = json.loads(nef.read_text()) if nef.exists() else None
if lt < len(usable): bad.append(f"logit targets {lt}/{len(usable)} usable")
if ne is None: bad.append("no_events.json missing")
elif mt + len(ne["ids"]) < len(usable): bad.append(f"mech targets {mt} + no-event {len(ne['ids'])} < {len(usable)} usable")
if not SS.exists(): bad.append(f"student sets missing: {SS}")
for pf in ("mistill_hd.json", "randheads_pool0.json"):
    f = P / "pools" / pf
    if not f.exists(): bad.append(f"pool missing: {pf}"); continue
    pools = json.loads(f.read_text())["pools"]
    if any(len(pools.get(k, {})) == 0 for k in ("P2C", "P2")): bad.append(f"{pf}: an empty kind pool {dict((k, len(v)) for k, v in pools.items())}")
p2c = [r.get("P2C_trace", 0) for r in rows]; p2 = [r.get("P2_trace", 0) for r in rows]
print(f"train500: {len(ids)} items, {len(usable)} usable traces; first-mention P2C in {sum(1 for x in p2c if x > 0)} (events {sum(p2c)}); P2 in {sum(1 for x in p2 if x > 0)} "
      f"(events {sum(p2)}); logit targets {lt}; mech targets {mt}; no first-mention event: {len(ne['ids']) if ne else '?'} of {ne['n_usable'] if ne else '?'} usable ({ne['counts'] if ne else '?'})")
print("PREP CHECK:", "OK" if not bad else f"INCOMPLETE {bad}"); sys.exit(1 if bad else 0)
PY
fi
