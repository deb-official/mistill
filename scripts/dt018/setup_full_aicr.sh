#!/bin/bash
set -euo pipefail
R=${DT018_ROOT:-/scratch/$USER/dt018}
_site_local="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/slurm/site.local.sh"; [ -f "$_site_local" ] && source "$_site_local"
W=${MISTILL_DURABLE:-${AICR_DURABLE:?set AICR_DURABLE in slurm/site.local.sh}}
B=/scratch/$USER/dt012_pull/boxB/tree
D=$R/tree
A=$D/artifacts
bash "$R/repo/scripts/dt018/setup_aicr.sh"
mkdir -p "$A/DT-000/runs" "$A/DT-000/eval" "$A/DT-001/runs" "$A/DT-001/eval"
link_first() {
  local link=$1
  shift
  local source
  for source in "$@"; do
    if [ -e "$source" ]; then
      ln -sfn "$source" "$link"
      return 0
    fi
  done
  echo "FULL_REFERENCE_MISSING $link"
  return 1
}
for seed in 0 1 2; do
  name=SmolLM3-3B__vanilla__s$seed
  link_first "$A/DT-000/runs/$name" "$W/artifacts/DT-000/runs/$name" "$W/artifacts/DT-001/runs/$name" "$B/artifacts/DT-001/runs/$name"
  link_first "$A/DT-000/eval/$name" "$W/artifacts/DT-000/eval/$name" "$W/artifacts/DT-001/eval/$name" "$B/artifacts/DT-001/eval/$name"
  link_first "$A/M6-$name" "$W/artifacts/M6-$name" "$B/artifacts/M6-$name"
  link_first "$A/HD-S-$name" "$W/artifacts/HD-S-$name" "$B/artifacts/HD-S-$name"
done
"$W/envs/mistill/bin/python" - "$A" <<'PY'
import json
import sys
from pathlib import Path
A = Path(sys.argv[1])
for seed in range(3):
    name = f"SmolLM3-3B__vanilla__s{seed}"
    cfg = json.loads((A / "DT-000/runs" / name / "config.json").read_text())
    metrics = json.loads((A / "DT-000/eval" / name / "metrics.json").read_text())
    predictions = sum(1 for line in (A / "DT-000/eval" / name / "predictions.jsonl").open() if line.strip())
    done = len(list((A / f"M6-{name}").glob("*/pass2.done")))
    attr = len(list((A / f"HD-S-{name}").glob("*/attr.npz")))
    ok = (cfg["bf16_params"] is False and cfg["n_examples"] == 493 and cfg["epochs"] == 2
          and cfg["global_batch"] == 8 and cfg["kl_mode"] == "uld" and metrics["split"] == "test"
          and metrics["n"] == predictions == done == 150 and attr == 100)
    print("FULL_REFERENCE", {"seed": seed, "training_notes": cfg["n_examples"], "eval_notes": metrics["n"],
                             "intervention_notes": done, "ranking_notes": attr, "fp32": not cfg["bf16_params"], "PASS": ok})
    if not ok:
        raise SystemExit(1)
PY
