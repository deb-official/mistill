#!/bin/bash
# M2 (region lift) on the 100 VAL notes for one checkpoint, read on the SUPERVISED head set
# (HD-S-<student>/head_sets_contrast.json = the pools the Mech loss targets). This is the direct
# test of the objective used at the selection stage (PLAN/DT-001 §2.3); the paper's mechanism
# table (§6) ranks each arm's OWN heads via the HD pass and m2m3m5_chain.sh instead.
#
#   source slurm/site-<cluster>.sh
#   sbatch -p <part> --gres=<gres>:1 -c 8 --mem=64G -t 01:30:00 -J m2val_<arm> \
#     -o $MISTILL_ROOT/slurmlogs/m2val_<arm>.%j.out slurm/m2val.sh <arm> <checkpoint-dir>
#
# Output: $MISTILL_DURABLE/artifacts/DT-001/M2val-<arm>/{read.npz per note, readside.json,
# READSIDE.log}. Compare arms with: python scripts/pilot_compare.py m2 <dir>... --ref <dir>.
set -euo pipefail
D="${MISTILL_DURABLE:?source slurm/site-<cluster>.sh}"; ARM="${1:?arm name}"; CKPT="${2:?checkpoint dir}"
STUDENT="${STUDENT:-Qwen3-4B}"; SETS="${SETS:-$D/artifacts/HD-S-$STUDENT/head_sets_contrast.json}"
source "$D/envs/mistill/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$D/hf_home" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${MISTILL_ROOT:-/scratch/$USER/mistill}/repo"
OUT="$D/artifacts/DT-001/M2val-$ARM"; mkdir -p "$OUT"
echo "[$(date -Is)] M2val $ARM ckpt $CKPT sets $SETS commit $(git rev-parse --short HEAD)"
python scripts/read_side.py --model "$CKPT" --data "$D/data/mimic4/${SRC_DATA:-tr006k}" --run-dir "$D/artifacts/${SRC_RUN:-TR-007}" \
  --out "$OUT" --sets "$SETS" --split "${SPLIT:-val}" --no-attr --yarn-factor "${YARN_FACTOR:-2.0}" --event-mode "${EVENT_MODE:-char}"
n=$(ls "$OUT"/*/read.npz 2>/dev/null | wc -l); echo "[gate] read.npz for $n notes"; [ "$n" -gt 0 ] || { echo "FATAL: read side produced nothing"; exit 1; }
set -o pipefail
python scripts/read_readout.py --run-dir "$OUT" --out "$OUT/readside.json" --sets "$SETS" | tee "$OUT/READSIDE.log"
python - "$OUT/readside.json" <<'PY'
import json, sys
j = json.load(open(sys.argv[1]))
n = max((j[k].get("n_notes", 0) for k in ("P1", "P2", "P2C") if k in j), default=0)
print(f"[gate] readside.json covers {n} notes"); raise SystemExit(0 if n > 0 else 1)
PY
echo "M2VAL_DONE $ARM"
