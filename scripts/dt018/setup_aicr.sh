#!/bin/bash
set -euo pipefail
R=/scratch/saharoy_d_neu/dt018
W=/work/neu/p2026_0105_neu/mistill
D=$R/tree
A=$D/artifacts
mkdir -p "$D/data/mimic4" "$A/DT-000" "$A/DT-001" "$A/DT-018" "$R/logs"
for x in envs models hf_home; do ln -sfn "$W/$x" "$D/$x"; done
for x in dtk tr006k; do ln -sfn "$W/data/mimic4/$x" "$D/data/mimic4/$x"; done
for x in TR-007 TR-008 HD-S-SmolLM3-3B; do ln -sfn "$W/artifacts/$x" "$A/$x"; done
ln -sfn "$W/artifacts/DT-000/targets_dtk" "$A/DT-000/targets_dtk"
ln -sfn "$W/artifacts/DT-001/targets_mech_dtk" "$A/DT-001/targets_mech_dtk"
for p in "$D/models/SmolLM3-3B/config.json" "$D/models/Qwen3-14B/config.json" \
         "$D/data/mimic4/dtk/manifest.jsonl" "$D/data/mimic4/tr006k/manifest.jsonl" \
         "$A/DT-000/targets_dtk" "$A/DT-001/targets_mech_dtk" "$A/TR-007" "$A/TR-008"; do
  [ -e "$p" ] || { echo "DT018_MISSING_INPUT $p"; exit 1; }
done
echo "AICR_TREE_OK target_files=$(find -L "$A/DT-001/targets_mech_dtk" -name '*.mech.pt' -type f | wc -l)"
