#!/bin/bash
# DT-006 §6b reads 1-3 (PLAN/DT-006-CODIESP.md §6b; the read order fixed 2026-10-31 16:50, before any output): run ONLY when the conf
# replication (10 arms) AND the fp32 mechanism half (6 arms) are both complete, so no output carries a partial fp32 seed set.
#   conf k40 / k8   -> TRANSFER_RESULT_conf_k40, _conf_k8   (items 1 + 2; all three groups incl. fp32 on conf)
#   b1 k40 / k8     -> TRANSFER_RESULT_b1_k40_fp32, _b1_k8_fp32  (item 3 on b1; bf16 / RandHeads rows equal the §6 file's)
# Guards: every one of the 16 arms has its CAUSAL-<tag>_P2C.json and 100 GEN-conf records; an existing output is never overwritten; the §6
# TRANSFER_RESULT is never a target. Run on the cpu partition:
#   sbatch -p cpu --gres= -c 4 --mem=16G -t 00:45:00 -J dt006txr_6b scripts/dt006/reads_6b_conf_fp32.sh
set -uo pipefail
source "${MISTILL_SITE:-slurm/site-aicr.sh}" 2>/dev/null || true
D="${MISTILL_DURABLE:?source slurm/site-<host>.sh}"; A="$D/artifacts"; T="$A/DT-006/codiesp/transfer"; O="$A/DT-006/codiesp"
cd "$D/repo" && source "$D/envs/mistill/bin/activate" || exit 3
ARMS=""; for s in 0 1 2; do ARMS="$ARMS Qwen3-4B__mech__s$s Qwen3-4B__vanilla_bf16__s$s Qwen3-4B__mech_randheads_pool0_l0.3__s$s Qwen3-4B__mech_fp32_l0.01__s$s Qwen3-4B__vanilla__s$s"; done
ARMS="$ARMS base-Qwen3-4B"; bad=0
for a in $ARMS; do
  for tag in conf b1; do [ -s "$T/$a/CAUSAL-${tag}_P2C.json" ] || { echo "missing $a/CAUSAL-${tag}_P2C.json"; bad=1; }; done
  n=$(ls "$T/$a/GEN-conf/examples/"*/record.json 2>/dev/null | wc -l); [ "$n" -ge 100 ] || { echo "short $a/GEN-conf records $n/100"; bad=1; }
done
[ $bad -eq 0 ] || { echo "inputs incomplete: not reading"; exit 2; }
# coverage, not outcomes: every arm's knock-in ran on the whole batch (summary.inputs_run = the batch manifest); no recovery value is opened
python - "$T" "$D/data/codiesp/screen" $ARMS <<'PY' || { echo "coverage short: not reading"; exit 2; }
import json, sys
from pathlib import Path
T, S, arms = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]; short = []
for tag in ("conf", "b1"):
    n = sum(1 for l in (S / tag / "manifest.jsonl").read_text().splitlines() if l.strip())
    for a in arms:
        r = json.loads((T / a / f"CAUSAL-{tag}_P2C.json").read_text()).get("summary", {}).get("inputs_run")
        if r != n:
            short.append(f"{a} {tag} inputs_run {r}/{n}")
print("\n".join(short) if short else "coverage: every arm ran the whole conf and b1 batches"); sys.exit(1 if short else 0)
PY
echo "[$(date -Is)] §6b reads on $(hostname), commit $(git rev-parse --short HEAD); 16 arms complete"
rc=0
for spec in "conf 40 TRANSFER_RESULT_conf_k40" "conf 8 TRANSFER_RESULT_conf_k8" "b1 40 TRANSFER_RESULT_b1_k40_fp32" "b1 8 TRANSFER_RESULT_b1_k8_fp32"; do
  set -- $spec; tag=$1; k=$2; out="$O/$3"
  [ "$3" = TRANSFER_RESULT ] && { echo "refusing the §6 file"; exit 4; }
  [ -e "$out.json" ] && { echo "exists, not overwritten: $out.json"; continue; }
  python scripts/dt006/codiesp_transfer_read.py --data "$D/data/codiesp/screen/conf" --root "$T" --native-conf "$A/DT-005/codiesp/NATIVE_conf.json" \
    --out "$out" --mech --causal-tag "$tag" --k "$k" > "$out.log" 2>&1; r=$?; [ $r -ne 0 ] && rc=$r
  echo "[$(date -Is)] $3 rc=$r $( [ -s "$out.json" ] && sha256sum "$out.json" | cut -c1-16)"
done
echo "[$(date -Is)] DT006_6B_READS_DONE rc=$rc"; exit $rc
