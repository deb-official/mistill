#!/bin/bash
#SBATCH --job-name=dt005g2
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# DT-005 gate 2 (the author's gates, 2026-10-28; record §6.5): the characterization confirmation for ONE task on FRESH inputs (`conf`), under
# CHAR_LOCK.json (char_lock.py, written after gate 1 passed): refuses unless the frozen head sets, the ranking and fresh manifests and the
# code still match the lock. Then the teacher's traces on `conf` with the frozen Stage B decoding (and the r1 coverage), the knock-in /
# necessity at the first-mention site with the frozen r1 sets at k = 8 / 40 / 100 against count-matched random and bottom heads with the
# all-heads ceiling (--no-attr), the reader per kind, and the read-back with its paired contrasts (readback_paired.py). Native scores
# (EURLEX micro-F1 against the reference; programming pass@1 in the AICR sandbox) are computed afterwards on CPU.
#   TASK=eurlex sbatch -p multigpu --gres=gpu:h200:1 --export=ALL scripts/dt005/gate2_confirm.sbatch       (TASK = eurlex | bigcodebench)
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"
module load "${MISTILL_CUDA_MODULE:-cuda/13.1.1}" 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$DURABLE/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_CUDNN_SDPA_ENABLED=0
cd "$PROJ/repo"; D="$DURABLE"; A="$D/artifacts"; SM="$D/models/Qwen3-14B"; source "$D/envs/mistill/bin/activate"; HFPP="$PWD/scripts/dt005/hf_nocudnn${PYTHONPATH:+:$PYTHONPATH}"
TASK="${TASK:?eurlex|bigcodebench|codiesp}"
case "$TASK" in
  eurlex)       T=eurlex_to_r1; DS=eurlex57k; RB=b0; TD=eurlex ;;
  bigcodebench) T=bigcodebench_tci_r1; DS=bigcodebench; RB=b02; TD=bigcodebench ;;
  codiesp)      T=codiesp; DS=codiesp; RB=b0; TD=codiesp; LOCK_NAME=CHAR_LOCK_codiesp.json; export YARN=2.0 ;;   # DT-006 step 2: its own lock (char_lock.py --tasks codiesp); the frozen Stage B decoding is YaRN 2.0
  *) echo "TASK must be eurlex or bigcodebench"; exit 2 ;;
esac
O="$A/DT-005/$T"; CD="$D/data/$DS/screen/conf"; SETS="$O/HD-rank-$RB/head_sets_contrast_trace.json"; L="$A/DT-005/${LOCK_NAME:-CHAR_LOCK.json}"
python - "$L" "$A/DT-005" "$D/data" "$T" "$PWD" "$DS" <<'PY' || { echo "CHAR_LOCK.json missing or not matching; not running the confirmation"; exit 3; }
import hashlib, json, sys
from pathlib import Path
L, A, Dd, t, repo, ds = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), sys.argv[6]   # ds = the case block's DS
lk = json.loads(L.read_text()); x = lk["tasks"][t]; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [] if sha(A / x["head_sets"]) == x["head_sets_sha256"] else ["head_sets"]
bad += [] if sha(Dd / ds / "screen" / x["ranking_batch"] / "manifest.jsonl") == x["ranking_manifest_sha256"] else ["ranking manifest"]
bad += [] if sha(Dd / ds / "screen" / "conf" / "manifest.jsonl") == x["fresh_manifest_sha256"] else ["fresh manifest"]
bad += [f for f, h in lk["code_sha256"].items() if sha(repo / f) != h]
print("CHAR_LOCK check:", "OK" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PY
tlog () { echo "{\"task\": \"$T\", \"tag\": \"gate2\", \"step\": \"$1\", \"wall_s\": $2, \"host\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\", \"at\": \"$(date -Is)\"}" >> "$A/DT-005/TIMING.jsonl"; }
echo "[$(date -Is)] gate 2 $T on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit $(git rev-parse --short HEAD 2>/dev/null)"
ROLES=TR TASK=$TD TAG=conf DATA="$CD" EVENTS_TASK=$T bash scripts/dt005/dt005_stageb.sbatch   # YARN, when a task exports it above, is inherited (an expanded "YARN=x" word is a command, not an assignment)
TC="$A/DT-005/$TD/TR-conf"; HA="$O/HD-assess-conf"
if [ ! -s "$O/CAUSAL_conf_P2C.json" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/knockin_bins.py --task $T --model "$SM" --data "$CD" --run-dir "$TC" --out "$HA" --sets "$SETS" --yarn-factor 1.0 --split dev --bins 8,40,100 --no-attr --site trace --event-mode char; echo "knockin rc=$?"; tlog confirm_knockin $(( $(date +%s) - t ))
  for K in P2C P2; do python scripts/dt005/screen_causal_read.py --run-dir "$HA" --kind $K --out "$O/CAUSAL_conf_$K"; done
fi
if [ ! -s "$O/READBACK_conf/READBACK.json" ]; then
  t=$(date +%s); PYTHONPATH="$HFPP" python scripts/dt005/screen_readback.py --task $T --site trace --model "$SM" --data "$CD" --run-dir "$TC" --sets "$SETS" --out "$O/READBACK_conf"; echo "readback rc=$?"; tlog confirm_readback $(( $(date +%s) - t ))
fi
python scripts/dt005/readback_paired.py "$O/READBACK_conf" "$O/READBACK_conf_PAIRED"
echo "[$(date -Is)] DT005_GATE2_DONE $T"
