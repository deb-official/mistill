#!/bin/bash
#SBATCH --job-name=dt018b-teacher
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/dt018/logs/%x.%A_%a.out
#SBATCH --error=/scratch/%u/dt018/logs/%x.%A_%a.err
set -euo pipefail
R=${DT018_ROOT:-/scratch/$USER/dt018}
export MISTILL_ROOT="$R" MISTILL_DURABLE="$R/tree"
cd "$R/repo"
: "${DT018_LOCK:?set DT018_LOCK to the verified Stage B launch lock}"
PY="$R/tree/envs/mistill/bin/python"
"$PY" scripts/dt018/stage_b.py check-lock --repo "$R/repo" --lock "$DT018_LOCK" --quick
"$PY" - "$R/tree/data/mimic4/dt018b_candidates/cohort_inputs.sha256" <<'PY'
import sys
from scripts.dt018.build_stage_b_cohort import verify_hash_manifest
print("STAGE_B_TEACHER_INPUTS_OK", verify_hash_manifest(sys.argv[1]))
PY
source "$R/tree/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$R/tree/hf_home"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="/tmp/dt018b-teacher.${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
python scripts/pilot_teacher_mimic.py \
  --model "$R/tree/models/Qwen3-14B" \
  --data "$R/tree/data/mimic4/dt018b_candidates" \
  --out "$R/tree/artifacts/TR-018B" \
  --run-id TR-018B --yarn-factor 4.0 --max-new-tokens 16384 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --seed 0 \
  --stop-after "${STOP_AFTER:-25200}" --limit "${LIMIT:-0}"
if [ "${LIMIT:-0}" = "1" ]; then
  "$PY" - "$R/tree/artifacts/TR-018B" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
records = [p for p in (root / "examples").glob("*/record.json")]
if len(records) != 1:
    raise SystemExit(f"teacher smoke coverage failed: {len(records)} records")
record = json.loads(records[0].read_text())
required = {"run_id": "TR-018B", "max_new_tokens": 16384}
if any(record.get(key) != value for key, value in required.items()):
    raise SystemExit("teacher smoke configuration mismatch")
if record.get("n_gen_tokens", 0) <= 0 or not (records[0].parent / "trace.txt").is_file():
    raise SystemExit("teacher smoke output is incomplete")
print("STAGE_B_TEACHER_SMOKE_OK records=1")
PY
fi
