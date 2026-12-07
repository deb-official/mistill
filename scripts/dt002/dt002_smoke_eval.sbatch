#!/bin/bash
#SBATCH --job-name=dt002seval
#SBATCH --partition=rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/mistill/slurmlogs/%x.%A.out
#SBATCH --error=/scratch/%u/mistill/slurmlogs/%x.%A.err
# Stage 1a item 6 (PLAN/DT-002-QWQ.md §6.1): the base student evaluated on 2 validation notes of TR-009v (vLLM
# generation, LAS against QwQ's answers with DT-000's simulator for the smoke, M1 at QwQ's events, char mode), under
# artifacts/DT-002/smoke/eval/Qwen3-4B__base__val2. Waits for the 2 normalized traces (pulled from the box) first;
# then dt_eval_body.sh, run from a node-local copy (lesson 37). Afterwards prints what rationale_of returns on the
# teacher's trace and on the student's generations (the think block only, D8 / the las_simulator guard).
set -uo pipefail
DURABLE="${MISTILL_DURABLE:?set MISTILL_DURABLE}"; PROJ="${MISTILL_ROOT:-/scratch/$USER/mistill}"; D="$DURABLE"
t0=$(date +%s)
while :; do
  n=$(ls "$D/artifacts/TR-009v/examples/"*/record.json 2>/dev/null | wc -l)
  [ "$n" -ge 2 ] && [ -f "$D/artifacts/TR-009v/NORMALIZED.json" ] && break
  [ $(( $(date +%s) - t0 )) -gt "${WAIT_MAX:-7200}" ] && { echo "[$(date -Is)] gave up waiting for TR-009v traces ($n/2)"; exit 2; }
  sleep 60
done
echo "[$(date -Is)] TR-009v traces present: $n; evaluating on $(hostname)"
export OUT_ROOT=DT-002/smoke RUN_NAME="${RUN_NAME:-Qwen3-4B__base__val2}" MODEL_PATH="${MODEL_PATH:-Qwen3-4B}" SRC_DATA=tr006k SRC_RUN=TR-009v SPLIT=test \
       LIMIT="${LIMIT:-2}" YARN_FACTOR=2.0 THINKING=1 FORCE_M1=1 EVENT_MODE=char LAS_SIM="${LAS_SIM:-DT-000/las_sim/final}"
B="$PROJ/repo/slurm/dt_eval_body.sh"; C="${TMPDIR:-/tmp}/dt_eval_body.${SLURM_JOB_ID:-$$}.sh"; cp "$B" "$C" && bash "$C"; rc=$?
echo "[$(date -Is)] eval body rc=$rc"
source "$D/envs/mistill/bin/activate"; cd "$PROJ/repo"
python - <<PY
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts"); from las_simulator import rationale_of
D = Path("$D"); out = D / "artifacts/DT-002/smoke/eval/$RUN_NAME"
for ex in [p.name for p in sorted((D / "artifacts/TR-009v/examples").iterdir())][:2]:
    t = (D / "artifacts/TR-009v/examples" / ex / "trace.txt").read_text(); r = rationale_of(t)
    print(f"{ex}: teacher trace {len(t)} chars, rationale {len(r)} chars, ends before </think>: {'</think>' not in r}, starts {t[:9]!r}")
    g = out / "generations" / f"{ex}.txt"
    if g.exists():
        s = g.read_text(); rs = rationale_of(s); print(f"   student gen {len(s)} chars, rationale {len(rs)} chars, has opener {'<think>' in s}, no closer in rationale: {'</think>' not in rs}")
for f in ("metrics.json", "las.json", "mechanism.json"):
    p = out / f; print(f"{f}: {'present' if p.exists() else 'MISSING'}", (json.loads(p.read_text()).get("n") if p.exists() else ""))
PY
echo "[$(date -Is)] DT002_SMOKE_EVAL_DONE"
